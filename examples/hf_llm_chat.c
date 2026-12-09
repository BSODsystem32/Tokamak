// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 Tokamak Authors
// Standalone Pure-C HuggingFace & GGUF LLM Runner (v10.0.0: MoE, GGUF, SpecGraph + Byte-Trie Grammar)

#include "hf_common.h"
#include "tkm_grammar.h"

typedef struct {
    TkmRuntime *draft_rt;
    int         spec_k;
    int         spec_ngram;
    TkmGrammar *gram;
    uint32_t   *bitmask;
    int         vocab_size;
    int         max_seq;
    int32_t    *history;
    int         hist_len;
    int         hist_cap;
} HfGenOptions;

static void push_history_tok(HfGenOptions *opt, int32_t id) {
    if (!opt || !opt->history || opt->hist_cap <= 0) return;
    if (opt->hist_len >= opt->hist_cap) {
        memmove(opt->history, opt->history + 1, (size_t)(opt->hist_cap - 1) * sizeof(int32_t));
        opt->hist_len = opt->hist_cap - 1;
    }
    opt->history[opt->hist_len++] = id;
}

static int run_turn_generation(TkmRuntime *rt, const TkmTokenizer *tok, const HfModelConfig *cfg,
                               HfGenOptions *opt, const int32_t *prompt_ids, int prompt_len,
                               int max_new_tokens, TkmChatTemplate tmpl) {
    for (int i = 0; i < prompt_len; i++) push_history_tok(opt, prompt_ids[i]);

    if (opt->gram) {
        tkm_grammar_reset(opt->gram);
        tkm_grammar_compute_bitmask(opt->gram, opt->bitmask, opt->vocab_size);
        tkm_runtime_set_vocab_bitmask(rt, opt->bitmask, opt->vocab_size);
    }

    int32_t next_tok = 0;
    double t0 = hf_now_ms();
    if (!tkm_runtime_prefill_sample_tokens(rt, prompt_ids, prompt_len, &next_tok)) {
        fprintf(stderr, "\n[Error] Prefill failed (KV-Cache full or invalid token input).\n");
        if (opt->gram) tkm_runtime_set_vocab_bitmask(rt, NULL, 0);
        return 0;
    }
    double t_prefill = hf_now_ms() - t0;

    if (opt->draft_rt) {
        int32_t dummy_d = 0;
        tkm_runtime_prefill_sample_tokens(opt->draft_rt, prompt_ids, prompt_len, &dummy_d);
    }

    TkmUtf8Stream utf8;
    tkm_utf8_stream_init(&utf8);
    char piece[512];

    int gen_cnt = 0;
    int spec_proposed = 0, spec_accepted = 0, spec_steps = 0;
    double t_dec_start = hf_now_ms();

    if (max_new_tokens > 0 && !hf_is_stop_token(cfg, next_tok)) {
        if (tkm_tokenizer_decode_stream(tok, &utf8, next_tok, 1, piece, sizeof(piece)) > 0 && piece[0]) {
            fputs(piece, stdout);
            fflush(stdout);
        }
        push_history_tok(opt, next_tok);
        gen_cnt = 1;

        int gram_done = 0;
        if (opt->gram) {
            tkm_grammar_accept_token(opt->gram, next_tok);
            if (tkm_grammar_is_complete(opt->gram)) gram_done = 1;
        }

        while (!gram_done && gen_cnt < max_new_tokens) {
            if (opt->gram) {
                tkm_grammar_compute_bitmask(opt->gram, opt->bitmask, opt->vocab_size);
                tkm_runtime_set_vocab_bitmask(rt, opt->bitmask, opt->vocab_size);
                int32_t prev_tok = next_tok;
                if (!tkm_runtime_decode_sample_token(rt, &prev_tok, &next_tok)) break;
                if (hf_is_stop_token(cfg, next_tok)) break;
                if (tkm_tokenizer_decode_stream(tok, &utf8, next_tok, 1, piece, sizeof(piece)) > 0 && piece[0]) {
                    fputs(piece, stdout);
                    fflush(stdout);
                }
                push_history_tok(opt, next_tok);
                gen_cnt++;
                tkm_grammar_accept_token(opt->gram, next_tok);
                if (tkm_grammar_is_complete(opt->gram)) break;
            } else if (opt->draft_rt || opt->spec_ngram > 0) {
                int cur_kv = tkm_runtime_get_kv_cache_pos(rt);
                int avail  = opt->max_seq - cur_kv - 2;
                int k_req  = opt->draft_rt ? opt->spec_k : opt->spec_ngram;
                if (k_req > TKM_MAX_SPEC_DRAFT) k_req = TKM_MAX_SPEC_DRAFT;
                if (k_req > avail) k_req = avail;

                int32_t draft[TKM_MAX_SPEC_DRAFT];
                int k = 0;
                if (k_req > 0) {
                    if (opt->draft_rt) {
                        int32_t d_in = next_tok;
                        for (int s = 0; s < k_req; s++) {
                            int32_t d_out = 0;
                            if (!tkm_runtime_decode_sample_token(opt->draft_rt, &d_in, &d_out)) break;
                            draft[k++] = d_out;
                            if (hf_is_stop_token(cfg, d_out)) break;
                            d_in = d_out;
                        }
                    } else {
                        k = tkm_speculative_ngram_propose(opt->history, opt->hist_len, 2, 5, k_req, draft);
                    }
                }

                if (k <= 0) {
                    int32_t prev_tok = next_tok;
                    if (!tkm_runtime_decode_sample_token(rt, &prev_tok, &next_tok)) break;
                    spec_steps++;
                    if (hf_is_stop_token(cfg, next_tok)) {
                        if (opt->draft_rt) {
                            int tpos = tkm_runtime_get_kv_cache_pos(rt);
                            int dpos = tkm_runtime_get_kv_cache_pos(opt->draft_rt);
                            if (dpos < tpos) {
                                int32_t dummy_d = 0;
                                tkm_runtime_decode_sample_token(opt->draft_rt, &prev_tok, &dummy_d);
                            } else if (dpos > tpos) {
                                tkm_runtime_set_kv_cache_pos(opt->draft_rt, tpos);
                            }
                        }
                        break;
                    }
                    if (tkm_tokenizer_decode_stream(tok, &utf8, next_tok, 1, piece, sizeof(piece)) > 0 && piece[0]) {
                        fputs(piece, stdout);
                        fflush(stdout);
                    }
                    push_history_tok(opt, next_tok);
                    gen_cnt++;
                    if (opt->draft_rt) {
                        int tpos = tkm_runtime_get_kv_cache_pos(rt);
                        int dpos = tkm_runtime_get_kv_cache_pos(opt->draft_rt);
                        if (dpos < tpos) {
                            int32_t dummy_d = 0;
                            tkm_runtime_decode_sample_token(opt->draft_rt, &prev_tok, &dummy_d);
                        }
                    }
                } else {
                    int32_t verify_buf[TKM_MAX_SPEC_DRAFT + 1];
                    verify_buf[0] = next_tok;
                    for (int s = 0; s < k; s++) verify_buf[1 + s] = draft[s];

                    int32_t emitted[TKM_MAX_SPEC_DRAFT + 1];
                    int n_emit = 0;
                    if (!tkm_runtime_verify_speculative_tokens(rt, verify_buf, k, emitted, &n_emit) || n_emit <= 0) {
                        break;
                    }
                    int accepted = n_emit - 1;
                    spec_proposed += k;
                    spec_accepted += accepted;
                    spec_steps++;

                    int stopped = 0;
                    for (int e = 0; e < n_emit; e++) {
                        int32_t te = emitted[e];
                        if (hf_is_stop_token(cfg, te)) {
                            int want = cur_kv + 1 + e;
                            tkm_runtime_set_kv_cache_pos(rt, want);
                            if (opt->draft_rt) {
                                int dpos = tkm_runtime_get_kv_cache_pos(opt->draft_rt);
                                if (dpos > want) {
                                    tkm_runtime_set_kv_cache_pos(opt->draft_rt, want);
                                } else if (dpos < want) {
                                    int32_t dummy_d = 0;
                                    tkm_runtime_decode_sample_token(opt->draft_rt, &draft[k - 1], &dummy_d);
                                }
                            }
                            stopped = 1;
                            break;
                        }
                        if (tkm_tokenizer_decode_stream(tok, &utf8, te, 1, piece, sizeof(piece)) > 0 && piece[0]) {
                            fputs(piece, stdout);
                            fflush(stdout);
                        }
                        push_history_tok(opt, te);
                        gen_cnt++;
                        next_tok = te;
                        if (gen_cnt >= max_new_tokens) {
                            if (e + 1 < n_emit) {
                                int want = cur_kv + 1 + e;
                                tkm_runtime_set_kv_cache_pos(rt, want);
                                if (opt->draft_rt) {
                                    int dpos = tkm_runtime_get_kv_cache_pos(opt->draft_rt);
                                    if (dpos > want) tkm_runtime_set_kv_cache_pos(opt->draft_rt, want);
                                }
                            }
                            stopped = 1;
                            break;
                        }
                    }
                    if (stopped) break;

                    if (opt->draft_rt) {
                        int tpos = tkm_runtime_get_kv_cache_pos(rt);
                        int dpos = tkm_runtime_get_kv_cache_pos(opt->draft_rt);
                        if (dpos > tpos) {
                            tkm_runtime_set_kv_cache_pos(opt->draft_rt, tpos);
                        } else if (dpos < tpos) {
                            int32_t dummy_d = 0;
                            tkm_runtime_decode_sample_token(opt->draft_rt, &emitted[n_emit - 2], &dummy_d);
                        }
                    }
                }
            } else {
                int32_t prev_tok = next_tok;
                if (!tkm_runtime_decode_sample_token(rt, &prev_tok, &next_tok)) break;
                if (hf_is_stop_token(cfg, next_tok)) break;
                if (tkm_tokenizer_decode_stream(tok, &utf8, next_tok, 1, piece, sizeof(piece)) > 0 && piece[0]) {
                    fputs(piece, stdout);
                    fflush(stdout);
                }
                push_history_tok(opt, next_tok);
                gen_cnt++;
            }
        }
    }
    double t_decode = hf_now_ms() - t_dec_start;

    if (opt->gram) tkm_runtime_set_vocab_bitmask(rt, NULL, 0);

    if (tkm_utf8_stream_flush(&utf8, piece, sizeof(piece)) > 0 && piece[0]) {
        fputs(piece, stdout);
    }

    if (tmpl == TKM_CHAT_CHATML || tmpl == TKM_CHAT_LLAMA3) {
        const char *suffix = (tmpl == TKM_CHAT_CHATML) ? "<|im_end|>\n" : "<|eot_id|>";
        int32_t sids[16];
        size_t ns = tkm_tokenizer_encode(tok, suffix, 0, 1, sids, 16);
        if (ns > 0 && ns <= 16 && tkm_runtime_get_kv_cache_pos(rt) + (int)ns < opt->max_seq) {
            int32_t dummy = 0;
            tkm_runtime_prefill_sample_tokens(rt, sids, (int)ns, &dummy);
            if (opt->draft_rt) tkm_runtime_prefill_sample_tokens(opt->draft_rt, sids, (int)ns, &dummy);
            for (size_t i = 0; i < ns; i++) push_history_tok(opt, sids[i]);
        }
    }

    double prefill_tps = (t_prefill > 0.0) ? ((double)prompt_len * 1000.0 / t_prefill) : 0.0;
    int dec_steps = (gen_cnt > 1) ? (gen_cnt - 1) : 0;
    double decode_tps = (t_decode > 0.0 && dec_steps > 0) ? ((double)dec_steps * 1000.0 / t_decode) : 0.0;
    printf("\n[Stats] Prefill: %d tok in %.1f ms (%.1f tok/s) | Decode: %d tok in %.1f ms (%.1f tok/s) | KV Pos: %d",
           prompt_len, t_prefill, prefill_tps, dec_steps, t_decode, decode_tps,
           tkm_runtime_get_kv_cache_pos(rt));
    if (spec_steps > 0 && (opt->draft_rt || opt->spec_ngram > 0)) {
        double acc_pct = spec_proposed > 0 ? (100.0 * (double)spec_accepted / (double)spec_proposed) : 0.0;
        double tok_per_step = (double)(gen_cnt > 1 ? gen_cnt - 1 : 0) / (double)spec_steps;
        printf(" | Spec: %d/%d accepted (%.1f%%, %.2f tok/step)",
               spec_accepted, spec_proposed, acc_pct, tok_per_step);
    }
    printf("\n");
    return 1;
}

static void print_usage(const char *prog) {
    printf("Tokamak v10.0.0 Pure-C HuggingFace & GGUF Runner (No Python / No External Libs)\n"
           "Usage: %s --model-dir <dir_or_gguf> [options]\n"
           "Options:\n"
           "  --model-dir <path>      Path to HF folder or single-file .gguf (--model alias supported)\n"
           "  --prompt <text>         Single-shot prompt (omit for interactive multi-turn chat)\n"
           "  --system <text>         System prompt override\n"
           "  --max-tokens <N>        Maximum generated tokens per turn (default 512)\n"
           "  --max-seq <N>           KV-Cache capacity in tokens (default 2048)\n"
           "  --chunk-seq <N>         Prefill batch window size (default 64)\n"
           "  --temp <float>          Sampling temperature (<=0 greedy, default 0.7)\n"
           "  --top-k <N>             Top-K filter (default 40)\n"
           "  --top-p <float>         Nucleus Top-P cutoff (default 0.9)\n"
           "  --rep-penalty <f>       Repetition penalty (default 1.05)\n"
           "  --seed <N>              PRNG seed (default 0 = time-seeded)\n"
           "  --raw                   Disable ChatML/Llama3 template wrapping\n"
           "  --no-think              Qwen3 fast direct mode (suppress verbose thinking block)\n"
           "  --quant <mode>          Quantize weights: auto|w4a16|w8a16|fp16 (default auto)\n"
           "  --emb-quant <mode>      Quantize Embedding table: fp16|w8a16|w4a16 (default fp16)\n"
           "  --kv-quant <mode>       Quantize KV-Cache: fp16|int8|int4 (default fp16)\n"
           "  --group-size <N>        Quantization group size (default 128)\n"
           "  --lora <path>           Attach LoRA adapter directory or adapter_model.safetensors\n"
           "  --lora-r <N>            Override LoRA rank (default: read adapter_config.json or 16)\n"
           "  --lora-alpha <float>    Override LoRA alpha (default: read adapter_config.json or 32)\n"
           "  --moe-offload           Offload routed MoE experts to Pinned Host RAM (2-stream overlap)\n"
           "  --draft-model <dir>     Enable dual-model speculative decoding with smaller draft model\n"
           "  --draft-quant <mode>    Draft model quantization: auto|w4a16|w8a16|fp16 (default auto)\n"
           "  --spec-k <N>            Draft lookahead tokens per step (default 5, max %d)\n"
           "  --spec-ngram [N]        Enable training-free N-gram prompt-lookup speculation (default N=5)\n"
           "  --json                  Constrain output to valid JSON objects\n"
           "  --json-schema <arg>     Constrain output to JSON Schema (file path or inline JSON string)\n"
           "  --ebnf <arg>            Constrain output to GBNF/EBNF grammar (file path or inline rules)\n"
           "  --emit-tkm <path>       Export synthesized .tkm DSL file and continue\n",
           prog, TKM_MAX_SPEC_DRAFT);
}

int main(int argc, char **argv) {
    hf_setup_utf8_console(&argc, &argv);

    const char *model_dir       = NULL;
    const char *draft_dir       = NULL;
    const char *prompt          = NULL;
    const char *sys_msg         = "You are a helpful, concise assistant.";
    const char *emit_tkm        = NULL;
    const char *quant_cli       = "auto";
    const char *draft_quant_cli = "auto";
    const char *emb_quant_cli   = "fp16";
    const char *kv_quant_cli    = "fp16";
    const char *lora_path       = NULL;
    const char *json_schema_arg = NULL;
    const char *ebnf_arg        = NULL;
    int         json_mode       = 0;
    int         group_override  = 0;
    int         lora_r_override = 0;
    float       lora_a_override = 0.0f;
    int         max_tokens      = 512;
    int         max_seq         = 2048;
    int         chunk_seq       = 64;
    int         raw_mode        = 0;
    int         no_think        = 0;
    int         spec_k          = 5;
    int         spec_ngram      = 0;
    int         moe_offload     = 0;
    TkmSampleCfg scfg = tkm_sample_cfg_default();
    scfg.repetition_penalty = 1.05f;

    for (int i = 1; i < argc; i++) {
        if ((!strcmp(argv[i], "--model-dir") || !strcmp(argv[i], "--model")) && i + 1 < argc) model_dir = argv[++i];
        else if (!strcmp(argv[i], "--draft-model") && i + 1 < argc) draft_dir = argv[++i];
        else if (!strcmp(argv[i], "--draft-quant") && i + 1 < argc) draft_quant_cli = argv[++i];
        else if (!strcmp(argv[i], "--spec-k") && i + 1 < argc)      spec_k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--spec-ngram")) {
            spec_ngram = 5;
            if (i + 1 < argc && isdigit((unsigned char)argv[i + 1][0])) spec_ngram = atoi(argv[++i]);
        }
        else if (!strcmp(argv[i], "--json"))                        json_mode = 1;
        else if (!strcmp(argv[i], "--json-schema") && i + 1 < argc) json_schema_arg = argv[++i];
        else if (!strcmp(argv[i], "--ebnf") && i + 1 < argc)        ebnf_arg = argv[++i];
        else if (!strcmp(argv[i], "--prompt") && i + 1 < argc)      prompt = argv[++i];
        else if (!strcmp(argv[i], "--system") && i + 1 < argc)      sys_msg = argv[++i];
        else if (!strcmp(argv[i], "--max-tokens") && i + 1 < argc)  max_tokens = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-seq") && i + 1 < argc)     max_seq = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--chunk-seq") && i + 1 < argc)   chunk_seq = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--temp") && i + 1 < argc)        scfg.temperature = strtof(argv[++i], NULL);
        else if (!strcmp(argv[i], "--top-k") && i + 1 < argc)       scfg.top_k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--top-p") && i + 1 < argc)       scfg.top_p = strtof(argv[++i], NULL);
        else if (!strcmp(argv[i], "--rep-penalty") && i + 1 < argc) scfg.repetition_penalty = strtof(argv[++i], NULL);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc)        scfg.seed = (uint64_t)strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--raw"))                         raw_mode = 1;
        else if (!strcmp(argv[i], "--no-think") || !strcmp(argv[i], "--nothink")) no_think = 1;
        else if (!strcmp(argv[i], "--quant") && i + 1 < argc)       quant_cli = argv[++i];
        else if (!strcmp(argv[i], "--emb-quant") && i + 1 < argc)   emb_quant_cli = argv[++i];
        else if (!strcmp(argv[i], "--kv-quant") && i + 1 < argc)    kv_quant_cli = argv[++i];
        else if (!strcmp(argv[i], "--group-size") && i + 1 < argc)  group_override = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--lora") && i + 1 < argc)        lora_path = argv[++i];
        else if (!strcmp(argv[i], "--lora-r") && i + 1 < argc)      lora_r_override = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--lora-alpha") && i + 1 < argc)  lora_a_override = strtof(argv[++i], NULL);
        else if (!strcmp(argv[i], "--moe-offload"))                 moe_offload = 1;
        else if (!strcmp(argv[i], "--emit-tkm") && i + 1 < argc)    emit_tkm = argv[++i];
        else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            print_usage(argv[0]);
            return 0;
        }
    }

    if (!model_dir) {
        print_usage(argv[0]);
        return 1;
    }

    char cfg_path[512], tok_path[512];
    snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", model_dir);
    snprintf(tok_path, sizeof(tok_path), "%s/tokenizer.json", model_dir);

    HfModelConfig mcfg;
    int is_gguf = hf_is_gguf_path(model_dir);
    if (is_gguf) {
        if (!hf_parse_gguf_config(model_dir, &mcfg)) {
            fprintf(stderr, "[Error] Failed to parse GGUF model: %s\n", model_dir);
            return 1;
        }
    } else {
        if (!hf_parse_config_json(cfg_path, &mcfg)) {
            fprintf(stderr, "[Error] Failed to parse HuggingFace config: %s\n", cfg_path);
            return 1;
        }
        hf_inspect_safetensors_dir(model_dir, &mcfg);
    }
    hf_apply_quant_flags(&mcfg, quant_cli, emb_quant_cli, kv_quant_cli, group_override);

    char lora_weights_file[1024] = "";
    if (lora_path) hf_resolve_lora_paths(lora_path, &mcfg, lora_weights_file, sizeof(lora_weights_file));
    if (lora_r_override > 0)   mcfg.lora_r = lora_r_override;
    if (lora_a_override > 0.f) mcfg.lora_alpha = lora_a_override;
    if (moe_offload)           mcfg.moe_host_offload = 1;

    printf("=== [Tokamak v11.0.0 HuggingFace / GGUF Pure-C Runner] ===\n");
    printf("  Model Type : %s (%d layers, hidden=%d, ffn=%d, heads=%d/%d, hd=%d, vocab=%d)\n",
           mcfg.model_type, mcfg.num_hidden_layers, mcfg.hidden_size, mcfg.intermediate_size,
           mcfg.num_attention_heads, mcfg.num_key_value_heads, mcfg.head_dim, mcfg.vocab_size);
    const char *qstr = (mcfg.quant_mode == TKM_QUANT_W4A16) ? (mcfg.quant_method[0] ? mcfg.quant_method : "w4a16") :
                       (mcfg.quant_mode == TKM_QUANT_W8A16 ? "w8a16" : "fp16");
    const char *estr = (mcfg.emb_quant_mode == TKM_QUANT_W4A16) ? "w4a16" :
                       (mcfg.emb_quant_mode == TKM_QUANT_W8A16 ? "w8a16" : "fp16");
    const char *kstr = (mcfg.kv_quant_mode == TKM_KV_INT4) ? "int4" :
                       (mcfg.kv_quant_mode == TKM_KV_INT8 ? "int8" : "fp16");
    printf("  Traits     : eps=%.1e | qknorm=%d | rope=%.0f | tied=%d | w=%s(g=%d) | emb=%s | kv=%s | lora=%d\n",
           mcfg.rms_norm_eps, mcfg.has_qk_norm, mcfg.rope_theta, mcfg.tie_word_embeddings,
           qstr, mcfg.quant_group_size, estr, kstr, mcfg.lora_r);

    double t_tok0 = hf_now_ms();
    TkmTokenizer *tok = hf_load_tokenizer_auto(model_dir);
    if (!tok) {
        fprintf(stderr, "[Error] Failed to load tokenizer from %s\n", model_dir);
        return 1;
    }
    printf("  Tokenizer  : %d entries loaded in %.1f ms\n",
           tkm_tokenizer_vocab_size(tok), hf_now_ms() - t_tok0);
    fflush(stdout);

    hf_register_stop_tokens(tok, &mcfg);

    double t_st0 = hf_now_ms();
    TkmRuntime *rt = hf_compile_and_load_runtime(model_dir, &mcfg, chunk_seq, max_seq, lora_weights_file, emit_tkm);
    if (!rt) {
        fprintf(stderr, "[Error] Failed to compile or load model weights from %s\n", model_dir);
        tkm_tokenizer_free(tok);
        return 1;
    }
    tkm_runtime_set_sample_cfg(rt, &scfg);
    printf("  Weights    : mmap-loaded in %.1f ms (trainable=%zu B)\n",
           hf_now_ms() - t_st0, tkm_runtime_trainable_bytes(rt));
    fflush(stdout);

    TkmRuntime *draft_rt = NULL;
    if (draft_dir) {
        char dcfg_path[512];
        snprintf(dcfg_path, sizeof(dcfg_path), "%s/config.json", draft_dir);
        HfModelConfig dcfg;
        if (!hf_parse_config_json(dcfg_path, &dcfg)) {
            fprintf(stderr, "[Error] Failed to parse draft config: %s\n", dcfg_path);
            tkm_runtime_free(rt); tkm_tokenizer_free(tok);
            return 1;
        }
        hf_inspect_safetensors_dir(draft_dir, &dcfg);
        hf_apply_quant_flags(&dcfg, draft_quant_cli, "fp16", kv_quant_cli, group_override);
        double td0 = hf_now_ms();
        draft_rt = hf_compile_and_load_runtime(draft_dir, &dcfg, chunk_seq, max_seq, NULL, NULL);
        if (!draft_rt) {
            fprintf(stderr, "[Error] Failed to load draft model from %s\n", draft_dir);
            tkm_runtime_free(rt); tkm_tokenizer_free(tok);
            return 1;
        }
        tkm_runtime_set_sample_cfg(draft_rt, &scfg);
        printf("  Draft Model: %s (%dL, H=%d) loaded in %.1f ms | spec_k=%d\n",
               dcfg.model_type, dcfg.num_hidden_layers, dcfg.hidden_size, hf_now_ms() - td0, spec_k);
        fflush(stdout);
    } else if (spec_ngram > 0) {
        printf("  Speculative: N-gram prompt-lookup enabled (k=%d)\n", spec_ngram);
    }

    if (draft_rt || spec_ngram > 0) {
        double ts0 = hf_now_ms();
        int32_t warm_in[2] = {0, 0}, warm_out[2] = {0, 0};
        int warm_emit = 0;
        tkm_runtime_verify_speculative_tokens(rt, warm_in, 1, warm_out, &warm_emit);
        tkm_runtime_reset_kv_cache(rt);
        tkm_runtime_set_sample_cfg(rt, &scfg);
        printf("  SpecGraph  : static CUDA Graph captured in %.1f ms\n", hf_now_ms() - ts0);
        fflush(stdout);
    }

    TkmGrammar *gram = NULL;
    if (ebnf_arg) {
        size_t elen = 0;
        char *etext = hf_read_whole_text(ebnf_arg, &elen);
        gram = tkm_grammar_from_ebnf(tok, etext ? etext : ebnf_arg);
        free(etext);
    } else if (json_schema_arg) {
        size_t slen = 0;
        char *stext = hf_read_whole_text(json_schema_arg, &slen);
        const char *sptr = stext ? stext : json_schema_arg;
        size_t sl = stext ? slen : strlen(json_schema_arg);
        gram = tkm_grammar_from_json_schema(tok, sptr, sl);
        free(stext);
    } else if (json_mode) {
        gram = tkm_grammar_json_object(tok);
    }
    if ((ebnf_arg || json_schema_arg || json_mode) && !gram) {
        fprintf(stderr, "[Error] Failed to compile constrained grammar.\n");
        if (draft_rt) tkm_runtime_free(draft_rt);
        tkm_runtime_free(rt); tkm_tokenizer_free(tok);
        return 1;
    }

    HfGenOptions gopt;
    memset(&gopt, 0, sizeof(gopt));
    gopt.draft_rt   = draft_rt;
    gopt.spec_k     = spec_k;
    gopt.spec_ngram = spec_ngram;
    gopt.gram       = gram;
    gopt.vocab_size = mcfg.vocab_size;
    gopt.max_seq    = max_seq;
    gopt.hist_cap   = max_seq;
    gopt.history    = (int32_t*)malloc((size_t)max_seq * sizeof(int32_t));
    if (gram) {
        int words = (mcfg.vocab_size + 31) / 32;
        gopt.bitmask = (uint32_t*)calloc((size_t)words, sizeof(uint32_t));
        printf("  Grammar    : constrained decoding active (%d vocab words)\n", words);
    }

    TkmChatTemplate tmpl = raw_mode ? TKM_CHAT_RAW : tkm_tokenizer_detect_chat_template(tok);
    int is_qwen3 = (!strcmp(mcfg.model_type, "qwen3")) ? 1 : 0;
    int32_t *prompt_ids = (int32_t*)malloc((size_t)max_seq * sizeof(int32_t));
    char *fmt_buf = (char*)malloc(65536);

    if (prompt) {
        tkm_chat_format_turn(tok, tmpl, sys_msg, prompt, 1, fmt_buf, 65536);
        if (!raw_mode && is_qwen3 && no_think) {
            size_t fl = strlen(fmt_buf);
            snprintf(fmt_buf + fl, 65536 - fl, "<think>\n\n</think>\n\n");
        }
        int add_bos = (raw_mode && mcfg.bos_id >= 0 && tmpl == TKM_CHAT_RAW) ? 1 : 0;
        size_t n_ids = tkm_tokenizer_encode(tok, fmt_buf, add_bos, !raw_mode, prompt_ids, (size_t)max_seq);
        if (n_ids > (size_t)(max_seq - 4)) n_ids = (size_t)(max_seq - 4);
        printf("\n");
        run_turn_generation(rt, tok, &mcfg, &gopt, prompt_ids, (int)n_ids, max_tokens, TKM_CHAT_RAW);
    } else {
        printf("\nInteractive Chat Ready (template=%s). Commands: /reset, /think, /nothink, /quit\n",
               tmpl == TKM_CHAT_CHATML ? "ChatML" : (tmpl == TKM_CHAT_LLAMA3 ? "Llama3" : "Raw"));
        char line[8192];
        int is_first = 1;
        for (;;) {
            printf("\nUser> ");
            fflush(stdout);
            if (!hf_read_utf8_line(line, sizeof(line))) break;
            size_t llen = strlen(line);
            while (llen > 0 && (line[llen - 1] == '\n' || line[llen - 1] == '\r')) line[--llen] = '\0';
            if (llen == 0) continue;
            if (!strcmp(line, "/quit") || !strcmp(line, "/exit")) break;
            if (!strcmp(line, "/think"))   { no_think = 0; printf("[Qwen3 Thinking Enabled]\n"); continue; }
            if (!strcmp(line, "/nothink")) { no_think = 1; printf("[Qwen3 Fast Direct Mode]\n"); continue; }
            if (!strcmp(line, "/reset")) {
                tkm_runtime_reset_kv_cache(rt);
                if (draft_rt) tkm_runtime_reset_kv_cache(draft_rt);
                gopt.hist_len = 0;
                is_first = 1;
                printf("[KV-Cache cleared]\n");
                continue;
            }

            tkm_chat_format_turn(tok, tmpl, sys_msg, line, is_first, fmt_buf, 65536);
            if (!raw_mode && is_qwen3 && no_think) {
                size_t fl = strlen(fmt_buf);
                snprintf(fmt_buf + fl, 65536 - fl, "<think>\n\n</think>\n\n");
            }
            size_t n_ids = tkm_tokenizer_encode(tok, fmt_buf, 0, !raw_mode, prompt_ids, (size_t)max_seq);
            if (tkm_runtime_get_kv_cache_pos(rt) + (int)n_ids + 16 >= max_seq) {
                printf("[Notice] Context full (%d/%d); resetting KV-Cache.\n",
                       tkm_runtime_get_kv_cache_pos(rt), max_seq);
                tkm_runtime_reset_kv_cache(rt);
                if (draft_rt) tkm_runtime_reset_kv_cache(draft_rt);
                gopt.hist_len = 0;
                tkm_chat_format_turn(tok, tmpl, sys_msg, line, 1, fmt_buf, 65536);
                if (!raw_mode && is_qwen3 && no_think) {
                    size_t fl = strlen(fmt_buf);
                    snprintf(fmt_buf + fl, 65536 - fl, "<think>\n\n</think>\n\n");
                }
                n_ids = tkm_tokenizer_encode(tok, fmt_buf, 0, !raw_mode, prompt_ids, (size_t)max_seq);
            }
            is_first = 0;
            printf("Assistant> ");
            fflush(stdout);
            run_turn_generation(rt, tok, &mcfg, &gopt, prompt_ids, (int)n_ids, max_tokens, tmpl);
        }
    }

    free(fmt_buf);
    free(prompt_ids);
    free(gopt.history);
    free(gopt.bitmask);
    if (gram) tkm_grammar_free(gram);
    if (draft_rt) tkm_runtime_free(draft_rt);
    tkm_runtime_free(rt);
    tkm_tokenizer_free(tok);
    return 0;
}
