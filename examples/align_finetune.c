// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/*
 * examples/align_finetune.c -- Single-Base Zero-Extra-VRAM Post-Training Alignment & VLM Fine-Tuning CLI (v10.0.0)
 *   Supports:
 *     - DPO   (Direct Preference Optimization: single frozen W4A16 base toggled via lora_scale=0 vs 1)
 *     - SimPO (Reference-free length-normalized Simple Preference Optimization)
 *     - GRPO  (Online Group Relative Policy Optimization with live GPU rollouts & C Reward callback)
 *   Exports standard HuggingFace PEFT adapter_model.safetensors + adapter_config.json.
 */
#include "hf_vlm_common.h"

#ifdef _WIN32
#include <direct.h>
static void al_mkdir(const char *p) { _mkdir(p); }
#else
#include <sys/stat.h>
static void al_mkdir(const char *p) { mkdir(p, 0755); }
#endif

typedef struct {
    char *prompt;
    char *chosen;
    char *rejected;
} AlignSample;

static void free_align_dataset(AlignSample *arr, int n);

static int parse_json_field_str(const char *json, const char *key, char **out) {
    *out = NULL;
    const char *v = hf_find_json_key_val(json, key);
    if (!v || *v != '"') return 0;
    v++;
    size_t cap = 512, w = 0;
    char *buf = (char*)malloc(cap);
    if (!buf) return 0;
    while (*v && *v != '"') {
        char ch = *v++;
        if (ch == '\\' && *v) {
            char e = *v++;
            if (e == 'n') ch = '\n';
            else if (e == 'r') ch = '\r';
            else if (e == 't') ch = '\t';
            else ch = e;
        }
        if (w + 2 >= cap) {
            cap *= 2;
            char *nb = (char*)realloc(buf, cap);
            if (!nb) { free(buf); return 0; }
            buf = nb;
        }
        buf[w++] = ch;
    }
    buf[w] = '\0';
    *out = buf;
    return 1;
}

static char *tkm_strdup_compat(const char *s) {
    size_t l = strlen(s ? s : "") + 1;
    char *r = (char*)malloc(l);
    if (r) memcpy(r, s ? s : "", l);
    return r;
}

static AlignSample *load_align_dataset(const char *jsonl_path, int *out_count) {
    *out_count = 0;
    if (!jsonl_path || !jsonl_path[0]) {
        static const char *demo_prompts[4] = {
            "What is 7 + 8? Answer briefly.",
            "Name the planet closest to the Sun.",
            "Write a short greeting.",
            "What color is a clear daytime sky?"
        };
        static const char *demo_chosen[4] = {
            "The answer is 15.",
            "Mercury.",
            "Hello! How can I help you today?",
            "Blue."
        };
        static const char *demo_rejected[4] = {
            "I do not want to compute numbers right now.",
            "Jupiter or maybe Saturn.",
            "...",
            "Green."
        };
        AlignSample *arr = (AlignSample*)calloc(4, sizeof(AlignSample));
        for (int i = 0; i < 4; i++) {
            arr[i].prompt   = tkm_strdup_compat(demo_prompts[i]);
            arr[i].chosen   = tkm_strdup_compat(demo_chosen[i]);
            arr[i].rejected = tkm_strdup_compat(demo_rejected[i]);
        }
        *out_count = 4;
        return arr;
    }

    char *text = hf_read_whole_text(jsonl_path, NULL);
    if (!text) return NULL;
    size_t cap = 64, n = 0;
    AlignSample *arr = (AlignSample*)calloc(cap, sizeof(AlignSample));
    char *p = text;
    if ((unsigned char)p[0] == 0xEF && (unsigned char)p[1] == 0xBB && (unsigned char)p[2] == 0xBF) p += 3;
    while (*p) {
        char *eol = strchr(p, '\n');
        if (eol) *eol = '\0';
        while (*p == ' ' || *p == '\t' || *p == '\r') p++;
        if (*p == '{') {
            char *pr = NULL, *ch = NULL, *rj = NULL;
            parse_json_field_str(p, "prompt", &pr);
            parse_json_field_str(p, "chosen", &ch);
            parse_json_field_str(p, "rejected", &rj);
            if (pr && (ch || rj)) {
                if (n >= cap) {
                    size_t ncap = cap * 2;
                    AlignSample *narr = (AlignSample*)realloc(arr, ncap * sizeof(AlignSample));
                    if (!narr) { free(pr); free(ch); free(rj); free(text); free_align_dataset(arr, (int)n); *out_count = 0; return NULL; }
                    arr = narr; cap = ncap;
                }
                arr[n].prompt   = pr;
                arr[n].chosen   = ch ? ch : tkm_strdup_compat("");
                arr[n].rejected = rj ? rj : tkm_strdup_compat("");
                n++;
            } else {
                free(pr); free(ch); free(rj);
            }
        }
        if (!eol) break;
        p = eol + 1;
    }
    free(text);
    *out_count = (int)n;
    return arr;
}

static void free_align_dataset(AlignSample *arr, int n) {
    if (!arr) return;
    for (int i = 0; i < n; i++) {
        free(arr[i].prompt);
        free(arr[i].chosen);
        free(arr[i].rejected);
    }
    free(arr);
}

static void encode_pref_pair(
    const TkmTokenizer *tok, TkmChatTemplate tmpl, int is_qwen3, int seq_len,
    const char *prompt_txt, const char *resp_txt,
    int32_t *out_tokens, int32_t *out_labels) {
    size_t p_cap = strlen(prompt_txt) + 256u;
    char *p_fmt = (char*)malloc(p_cap);
    char *full_txt = (char*)malloc(p_cap + strlen(resp_txt) + 128u);
    if (!p_fmt || !full_txt) { fprintf(stderr, "[Error] Out of memory.\n"); exit(1); }
    tkm_chat_format_turn(tok, tmpl, NULL, prompt_txt, 1, p_fmt, p_cap);
    if (is_qwen3) {
        snprintf(full_txt, p_cap + strlen(resp_txt) + 128u, "%s<think>\n\n</think>\n\n%s", p_fmt, resp_txt);
        snprintf(p_fmt + strlen(p_fmt), p_cap - strlen(p_fmt), "<think>\n\n</think>\n\n");
    } else {
        snprintf(full_txt, p_cap + strlen(resp_txt) + 128u, "%s%s", p_fmt, resp_txt);
    }

    int32_t *p_ids = (int32_t*)malloc((size_t)seq_len * sizeof(int32_t));
    int32_t *f_ids = (int32_t*)malloc((size_t)seq_len * sizeof(int32_t));
    if (!p_ids || !f_ids) { fprintf(stderr, "[Error] Out of memory.\n"); exit(1); }
    size_t np = tkm_tokenizer_encode(tok, p_fmt, 0, 1, p_ids, (size_t)seq_len);
    size_t nf = tkm_tokenizer_encode(tok, full_txt, 0, 1, f_ids, (size_t)seq_len);
    if (nf < 2) nf = 2;
    if (np >= nf) np = nf - 1;

    memset(out_tokens, 0, (size_t)seq_len * sizeof(int32_t));
    for (int i = 0; i < seq_len; i++) out_labels[i] = -1;
    for (size_t i = 0; i < nf && (int)i < seq_len; i++) {
        out_tokens[i] = f_ids[i];
        if (i + 1 >= np && i + 1 < nf) {
            out_labels[i] = f_ids[i + 1];
        }
    }
    free(p_ids);
    free(f_ids);
    free(p_fmt);
    free(full_txt);
}

typedef struct {
    const TkmTokenizer *tok;
    int32_t             eos_id;
} GrpoDemoCtx;

static float grpo_verifiable_reward(
    void *user_ctx, const int32_t *prompt_tokens, int prompt_len,
    const int32_t *completion_tokens, int completion_len, int rollout_idx) {
    (void)prompt_tokens; (void)prompt_len; (void)rollout_idx;
    const GrpoDemoCtx *ctx = (const GrpoDemoCtx*)user_ctx;
    char text[1024] = "";
    tkm_tokenizer_decode(ctx->tok, completion_tokens, (size_t)completion_len, 1, text, sizeof(text));
    float reward = 0.0f;
    if (strstr(text, "<answer>") && strstr(text, "</answer>")) reward += 0.5f;
    if (strstr(text, "15")) reward += 1.0f;
    if (completion_len <= 24) reward += 0.25f;
    if (ctx->eos_id >= 0 && completion_len > 0 && completion_tokens[completion_len - 1] == ctx->eos_id) reward += 0.25f;
    return reward;
}

static int save_peft_adapter(TkmRuntime *rt, const HfModelConfig *mcfg, const char *out_dir) {
    al_mkdir(out_dir);
    char wpath[1024], cpath[1024];
    snprintf(wpath, sizeof(wpath), "%s/adapter_model.safetensors", out_dir);
    snprintf(cpath, sizeof(cpath), "%s/adapter_config.json", out_dir);

    HfWeightMap wmap = hf_build_weight_map(mcfg);
    int ok = tkm_save_lora_safetensors(rt, wpath, wmap.entries, wmap.count);
    hf_free_weight_map(&wmap);
    if (!ok) return 0;

    FILE *cf = fopen(cpath, "wb");
    if (!cf) return 0;
    fprintf(cf,
        "{\n"
        "  \"peft_type\": \"LORA\",\n"
        "  \"task_type\": \"CAUSAL_LM\",\n"
        "  \"r\": %d,\n"
        "  \"lora_alpha\": %.6g,\n"
        "  \"lora_dropout\": 0.0,\n"
        "  \"bias\": \"none\",\n"
        "  \"target_modules\": [\"q_proj\", \"k_proj\", \"v_proj\", \"o_proj\", \"gate_proj\", \"up_proj\", \"down_proj\"]\n"
        "}\n",
        mcfg->lora_r, mcfg->lora_alpha);
    fclose(cf);
    return 1;
}

static char *synthesize_train_tkm_dsl(const HfModelConfig *mcfg, int seq_len, int batch_size, float grad_clip) {
    char *inf_dsl = hf_synthesize_tkm_dsl(mcfg, seq_len);
    if (!inf_dsl) return NULL;
    size_t cap = strlen(inf_dsl) + 512u;
    char *dsl = (char*)malloc(cap);
    if (!dsl) { free(inf_dsl); return NULL; }
    (void)batch_size;
    const char *flow = strstr(inf_dsl, "flow:");
    const char *head_part = inf_dsl;
    size_t hdr_len = flow ? (size_t)(flow - head_part) : strlen(inf_dsl);
    snprintf(dsl, cap,
        "%.*s"
        "optimizer: adamw(beta1=0.9, beta2=0.999, wd=0.0, grad_clip=%.4g, loss_scale=1.0)\n"
        "%s"
        "  loss: SoftmaxCE(chunk=64)\n",
        (int)hdr_len, head_part, grad_clip,
        flow ? flow : "");
    free(inf_dsl);
    return dsl;
}

static void print_align_usage(const char *argv0) {
    printf("Tokamak Pure-C Post-Training Alignment & VLM Fine-Tuning CLI (v10.0.0)\n"
           "Usage: %s --model <hf_dir_or_gguf> --algo sft|dpo|simpo|grpo [options]\n\n"
           "Options:\n"
           "  --model <path>     HuggingFace directory or single-file .gguf\n"
           "  --algo <name>      dpo (default) | simpo | grpo | sft\n"
           "  --image <path>     Optional image (PNG/JPEG/BMP/PPM) for multimodal VLM SFT/DPO\n"
           "  --data <jsonl>     JSONL dataset ({prompt, chosen, rejected}) or omit for built-in demo\n"
           "  --out <dir>        Output PEFT adapter directory (default: align_out)\n"
           "  --quant <mode>     Base weight precision: w4a16 (default) | w8a16 | fp16\n"
           "  --emb-quant <mode> Embedding precision: w8a16 (default) | w4a16 | fp16\n"
           "  --kv-quant <mode>  Rollout KV-Cache precision: int8 (default) | int4 | fp16\n"
           "  --rank <int>       LoRA rank (default: 8)\n"
           "  --alpha <float>    LoRA alpha (default: 16.0)\n"
           "  --seq <int>        Training sequence length (default: 128)\n"
           "  --steps <int>      Training steps (default: 8)\n"
           "  --lr <float>       Learning rate (default: 2e-4)\n"
           "  --beta <float>     DPO/SimPO inverse-temp beta (default: 0.1 for dpo, 2.0 for simpo)\n"
           "  --gamma <float>    SimPO reward margin gamma (default: 0.5)\n"
           "  --group <int>      GRPO rollout group size G (default: 4)\n"
           "  --max-new <int>    GRPO rollout max new tokens (default: 24)\n"
           "  --kl-beta <float>  GRPO per-token KL penalty (default: 0.04)\n"
           "  --clip-eps <float> GRPO PPO ratio clip epsilon (default: 0.2)\n",
           argv0);
}

int main(int argc, char **argv) {
    hf_setup_utf8_console(&argc, &argv);
    const char *model_dir = NULL, *algo = "dpo", *data_path = NULL, *out_dir = "align_out", *image_path = NULL;
    const char *quant_cli = "w4a16", *emb_quant_cli = "w8a16", *kv_quant_cli = "int8";
    int rank = 8, seq_len = 128, steps = 8, group_size = 4, max_new = 24;
    float alpha = 16.0f, lr = 2e-4f, beta = -1.0f, gamma = 0.5f, kl_beta = 0.04f, clip_eps = 0.2f;

    for (int i = 1; i < argc; i++) {
        if ((!strcmp(argv[i], "--model") || !strcmp(argv[i], "--model-dir")) && i + 1 < argc) model_dir = argv[++i];
        else if (!strcmp(argv[i], "--algo") && i + 1 < argc) algo = argv[++i];
        else if (!strcmp(argv[i], "--image") && i + 1 < argc) image_path = argv[++i];
        else if (!strcmp(argv[i], "--data") && i + 1 < argc) data_path = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out_dir = argv[++i];
        else if (!strcmp(argv[i], "--quant") && i + 1 < argc) quant_cli = argv[++i];
        else if (!strcmp(argv[i], "--emb-quant") && i + 1 < argc) emb_quant_cli = argv[++i];
        else if (!strcmp(argv[i], "--kv-quant") && i + 1 < argc) kv_quant_cli = argv[++i];
        else if (!strcmp(argv[i], "--rank") && i + 1 < argc) rank = (int)strtol(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--alpha") && i + 1 < argc) alpha = strtof(argv[++i], NULL);
        else if (!strcmp(argv[i], "--seq") && i + 1 < argc) seq_len = (int)strtol(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--steps") && i + 1 < argc) steps = (int)strtol(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--lr") && i + 1 < argc) lr = strtof(argv[++i], NULL);
        else if (!strcmp(argv[i], "--beta") && i + 1 < argc) beta = strtof(argv[++i], NULL);
        else if (!strcmp(argv[i], "--gamma") && i + 1 < argc) gamma = strtof(argv[++i], NULL);
        else if (!strcmp(argv[i], "--group") && i + 1 < argc) group_size = (int)strtol(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--max-new") && i + 1 < argc) max_new = (int)strtol(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--kl-beta") && i + 1 < argc) kl_beta = strtof(argv[++i], NULL);
        else if (!strcmp(argv[i], "--clip-eps") && i + 1 < argc) clip_eps = strtof(argv[++i], NULL);
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { print_align_usage(argv[0]); return 0; }
    }
    if (!model_dir) { print_align_usage(argv[0]); return 1; }

    char cfg_path[1024], tok_path[1024];
    snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", model_dir);
    snprintf(tok_path, sizeof(tok_path), "%s/tokenizer.json", model_dir);

    HfModelConfig mcfg;
    int is_gguf = hf_is_gguf_path(model_dir);
    if (is_gguf) {
        if (!hf_parse_gguf_config(model_dir, &mcfg)) {
            fprintf(stderr, "[Error] Failed to parse GGUF %s\n", model_dir);
            return 1;
        }
    } else {
        if (!hf_parse_config_json(cfg_path, &mcfg)) {
            fprintf(stderr, "[Error] Failed to parse %s\n", cfg_path);
            return 1;
        }
        hf_inspect_safetensors_dir(model_dir, &mcfg);
    }
    hf_apply_quant_flags(&mcfg, quant_cli, emb_quant_cli, kv_quant_cli, 0);
    mcfg.lora_r = rank;
    mcfg.lora_alpha = alpha;

    TkmTokenizer *tok = hf_load_tokenizer_auto(model_dir);
    if (!tok) { fprintf(stderr, "[Error] Cannot load tokenizer from %s\n", model_dir); return 1; }
    hf_register_stop_tokens(tok, &mcfg);
    TkmChatTemplate tmpl = tkm_tokenizer_detect_chat_template(tok);
    int is_qwen3 = (!strcmp(mcfg.model_type, "qwen3")) ? 1 : 0;

    HfVisionConfig vcfg;
    memset(&vcfg, 0, sizeof(vcfg));
    float *vis_embeds = NULL;
    int num_vis = 0, img_rows = 0, img_cols = 0;
    char img_tag[8192] = "";
    if (image_path && !is_gguf && hf_parse_vision_config(cfg_path, &mcfg, &vcfg)) {
        TkmImage img;
        if (tkm_image_load_file(image_path, &img)) {
            TkmRuntime *vrt = hf_compile_and_load_vision_runtime(model_dir, &vcfg, NULL);
            if (vrt) {
                hf_vlm_encode_image(vrt, &vcfg, &img, 0, &vis_embeds, &num_vis, &img_rows, &img_cols);
                if (num_vis > 0) {
                    hf_vlm_format_image_tag(&vcfg, img_rows, img_cols, img_tag, sizeof(img_tag));
                    if (seq_len < num_vis + 64) seq_len = num_vis + 64;
                }
                tkm_runtime_free(vrt);
            }
            tkm_image_free(&img);
        }
    }

    char *dsl = synthesize_train_tkm_dsl(&mcfg, seq_len, 1, 1.0f);
    if (!dsl) { free(vis_embeds); tkm_tokenizer_free(tok); return 1; }
    TkmRuntime *rt = tkm_load_string(dsl, 1);
    free(dsl);
    if (!rt) { free(vis_embeds); tkm_tokenizer_free(tok); return 1; }

    HfWeightMap wmap = is_gguf ? hf_build_gguf_weight_map(&mcfg) : hf_build_weight_map(&mcfg);
    int loaded = is_gguf
        ? tkm_load_gguf(rt, model_dir, wmap.entries, wmap.count)
        : tkm_load_safetensors(rt, model_dir, wmap.entries, wmap.count);
    hf_free_weight_map(&wmap);
    if (!loaded) {
        fprintf(stderr, "[Error] Failed to load model weights from %s\n", model_dir);
        free(vis_embeds); tkm_runtime_free(rt); tkm_tokenizer_free(tok);
        return 1;
    }

    int num_samples = 0;
    AlignSample *ds = load_align_dataset(data_path, &num_samples);
    if (!ds || num_samples <= 0) {
        fprintf(stderr, "[Error] Empty alignment dataset.\n");
        tkm_runtime_free(rt); tkm_tokenizer_free(tok);
        return 1;
    }

    printf("[Tokamak Align v10.0.0] algo=%s | model=%s | base_vram=%.1f MB | trainable_lora=%.2f MB | seq=%d | steps=%d\n",
           algo, mcfg.model_type,
           (double)tkm_runtime_weight_bytes(rt) / (1024.0 * 1024.0),
           (double)tkm_runtime_trainable_bytes(rt) / (1024.0 * 1024.0),
           seq_len, steps);

    double t0 = hf_now_ms();
    if (!strcmp(algo, "grpo")) {
        TkmGrpoCfg gcfg = tkm_grpo_cfg_default();
        gcfg.group_size     = group_size;
        gcfg.max_new_tokens = max_new;
        gcfg.clip_eps       = clip_eps;
        gcfg.kl_beta        = kl_beta;
        gcfg.eos_token_id   = tkm_tokenizer_token_to_id(tok, "<|im_end|>");
        if (gcfg.eos_token_id < 0) gcfg.eos_token_id = tkm_tokenizer_eos_id(tok);

        GrpoDemoCtx rctx = { tok, gcfg.eos_token_id };
        int32_t *p_ids = (int32_t*)malloc((size_t)seq_len * sizeof(int32_t));
        if (!p_ids) { fprintf(stderr, "[Error] Out of memory.\n"); exit(1); }
        const char *grpo_prompt = "Compute 7 + 8 and enclose your final number in <answer>...</answer>.";
        size_t p_cap = 512;
        char *p_fmt = (char*)malloc(p_cap);
        if (!p_fmt) { fprintf(stderr, "[Error] Out of memory.\n"); exit(1); }
        tkm_chat_format_turn(tok, tmpl, NULL, grpo_prompt, 1, p_fmt, p_cap);
        if (is_qwen3) {
            snprintf(p_fmt + strlen(p_fmt), p_cap - strlen(p_fmt), "<think>\n\n</think>\n\n<answer>");
        }
        size_t np = tkm_tokenizer_encode(tok, p_fmt, 0, 1, p_ids, (size_t)seq_len);
        free(p_fmt);
        if (np >= (size_t)seq_len - 4) np = (size_t)(seq_len / 2);

        for (int s = 0; s < steps; s++) {
            float mean_r = 0.0f;
            float obj = tkm_runtime_step_grpo_tokens(rt, p_ids, (int)np, &gcfg, grpo_verifiable_reward, &rctx, lr, &mean_r);
            printf("  [GRPO Step %2d/%d] MeanReward=%.4f | SurrObj=%+.5f\n", s + 1, steps, mean_r, obj);
        }
        free(p_ids);
    } else if (!strcmp(algo, "sft")) {
        int32_t *c_tok = (int32_t*)malloc((size_t)seq_len * sizeof(int32_t));
        int32_t *c_lbl = (int32_t*)malloc((size_t)seq_len * sizeof(int32_t));
        if (!c_tok || !c_lbl) { fprintf(stderr, "[Error] Out of memory.\n"); exit(1); }
        for (int s = 0; s < steps; s++) {
            const AlignSample *ex = &ds[s % num_samples];
            size_t plen = strlen(ex->prompt) + strlen(img_tag) + 8u;
            char *mp = (char*)malloc(plen);
            if (!mp) { fprintf(stderr, "[Error] Out of memory.\n"); exit(1); }
            snprintf(mp, plen, "%s%s", img_tag, ex->prompt);
            encode_pref_pair(tok, tmpl, is_qwen3, seq_len, mp, ex->chosen, c_tok, c_lbl);
            free(mp);
            if (num_vis > 0 && vcfg.is_qwen2vl) {
                int32_t *pos_thw = (int32_t*)malloc((size_t)seq_len * 3u * sizeof(int32_t));
                if (pos_thw) {
                    tkm_build_qwen2vl_mrope_positions(c_tok, seq_len, vcfg.image_token_id, img_rows, img_cols, pos_thw);
                    tkm_runtime_set_mrope_positions(rt, pos_thw, seq_len);
                    free(pos_thw);
                }
            }
            float loss = (num_vis > 0 && vis_embeds)
                ? tkm_runtime_step_multimodal_tokens(rt, c_tok, c_lbl, vcfg.image_token_id, vis_embeds, num_vis, lr)
                : tkm_runtime_step_tokens(rt, c_tok, c_lbl, lr);
            printf("  [SFT Step %2d/%d] Loss=%.5f\n", s + 1, steps, loss);
        }
        free(c_tok); free(c_lbl);
    } else {
        TkmDpoCfg dcfg = tkm_dpo_cfg_default();
        if (!strcmp(algo, "simpo")) {
            dcfg.reference_free = 1;
            dcfg.beta = (beta > 0.0f) ? beta : 2.0f;
            dcfg.simpo_gamma = gamma;
        } else {
            dcfg.reference_free = 0;
            dcfg.beta = (beta > 0.0f) ? beta : 0.1f;
        }

        int32_t *c_tok = (int32_t*)malloc((size_t)seq_len * sizeof(int32_t));
        int32_t *c_lbl = (int32_t*)malloc((size_t)seq_len * sizeof(int32_t));
        int32_t *r_tok = (int32_t*)malloc((size_t)seq_len * sizeof(int32_t));
        int32_t *r_lbl = (int32_t*)malloc((size_t)seq_len * sizeof(int32_t));
        if (!c_tok || !c_lbl || !r_tok || !r_lbl) { fprintf(stderr, "[Error] Out of memory.\n"); exit(1); }

        for (int s = 0; s < steps; s++) {
            const AlignSample *ex = &ds[s % num_samples];
            size_t plen = strlen(ex->prompt) + strlen(img_tag) + 8u;
            char *mp = (char*)malloc(plen);
            if (!mp) { fprintf(stderr, "[Error] Out of memory.\n"); exit(1); }
            snprintf(mp, plen, "%s%s", img_tag, ex->prompt);
            encode_pref_pair(tok, tmpl, is_qwen3, seq_len, mp, ex->chosen,   c_tok, c_lbl);
            encode_pref_pair(tok, tmpl, is_qwen3, seq_len, mp, ex->rejected, r_tok, r_lbl);
            free(mp);
            if (num_vis > 0 && vcfg.is_qwen2vl) {
                int32_t *pos_thw = (int32_t*)malloc((size_t)seq_len * 3u * sizeof(int32_t));
                if (pos_thw) {
                    tkm_build_qwen2vl_mrope_positions(c_tok, seq_len, vcfg.image_token_id, img_rows, img_cols, pos_thw);
                    tkm_runtime_set_mrope_positions(rt, pos_thw, seq_len);
                    free(pos_thw);
                }
            }
            float margin = 0.0f;
            float loss = (num_vis > 0 && vis_embeds)
                ? tkm_runtime_step_dpo_multimodal_tokens(rt, c_tok, c_lbl, r_tok, r_lbl,
                                                         vcfg.image_token_id, vis_embeds, num_vis, &dcfg, lr, &margin)
                : tkm_runtime_step_dpo_tokens(rt, c_tok, c_lbl, r_tok, r_lbl, &dcfg, lr, &margin);
            printf("  [%s Step %2d/%d] Loss=%.5f | RewardMargin=%+.5f\n",
                   dcfg.reference_free ? "SimPO" : "DPO", s + 1, steps, loss, margin);
        }
        free(c_tok); free(c_lbl); free(r_tok); free(r_lbl);
    }
    free(vis_embeds);

    double elapsed_ms = hf_now_ms() - t0;
    printf("[Tokamak Align] Finished %d steps in %.1f ms (%.1f ms/step). Saving adapter -> %s\n",
           steps, elapsed_ms, (steps > 0) ? (elapsed_ms / (double)steps) : 0.0, out_dir);
    if (!save_peft_adapter(rt, &mcfg, out_dir)) {
        fprintf(stderr, "[Error] Failed to save PEFT adapter to %s\n", out_dir);
        free_align_dataset(ds, num_samples);
        tkm_runtime_free(rt);
        tkm_tokenizer_free(tok);
        return 1;
    }

    free_align_dataset(ds, num_samples);
    tkm_runtime_free(rt);
    tkm_tokenizer_free(tok);
    return 0;
}
