// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/*
 * examples/hf_llm_chat.c -- Generic Zero-Python HuggingFace LLM Chat & Benchmark Runner (v7.1.0)
 *   Directly loads <model-dir>/{config.json, tokenizer.json, model.safetensors|model.safetensors.index.json}:
 *     - Auto-synthesizes exact Tokamak .tkm DSL (Qwen3, Qwen2.5, Gemma-2, Phi-3, Llama-3.2, SmolLM2, Mistral)
 *     - Supports native FP16, AutoAWQ/AutoGPTQ INT4, W8A16, Quantized Embedding & KV-Cache (FP16/INT8/INT4), & PEFT LoRA
 *     - Runs chunked prefill + static Seq=1 CUDA Graph decode with In-Graph GPU Sampling
 *     - Supports streaming UTF-8 multi-turn REPL (/reset, /think, /nothink, /quit) & single-shot --prompt
 */
#include "tkm.h"
#include "tkm_tokenizer.h"
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shellapi.h>
#include <io.h>
#pragma comment(lib, "shell32.lib")
static double hf_now_ms(void) {
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart * 1000.0 / (double)freq.QuadPart;
}
static void hf_setup_utf8_console(int *io_argc, char ***io_argv) {
    SetConsoleOutputCP(65001);
    SetConsoleCP(65001);
    int wargc = 0;
    LPWSTR *wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
    if (wargv && wargc > 0) {
        char **u8_argv = (char**)malloc((size_t)(wargc + 1) * sizeof(char*));
        if (u8_argv) {
            for (int i = 0; i < wargc; i++) {
                int n = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, NULL, 0, NULL, NULL);
                u8_argv[i] = (char*)malloc((size_t)(n > 0 ? n : 1));
                if (n > 0) WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, u8_argv[i], n, NULL, NULL);
                else u8_argv[i][0] = '\0';
            }
            u8_argv[wargc] = NULL;
            *io_argc = wargc;
            *io_argv = u8_argv;
        }
        LocalFree(wargv);
    }
}
static int hf_read_utf8_line(char *buf, size_t cap) {
    HANDLE hin = GetStdHandle(STD_INPUT_HANDLE);
    DWORD mode = 0;
    if (hin != INVALID_HANDLE_VALUE && GetConsoleMode(hin, &mode)) {
        wchar_t wbuf[4096];
        DWORD nread = 0;
        if (!ReadConsoleW(hin, wbuf, 4095, &nread, NULL) || nread == 0) return 0;
        wbuf[nread] = L'\0';
        int n = WideCharToMultiByte(CP_UTF8, 0, wbuf, -1, buf, (int)cap, NULL, NULL);
        return n > 0 ? 1 : 0;
    }
    return fgets(buf, (int)cap, stdin) != NULL;
}
#else
#include <time.h>
static double hf_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}
static void hf_setup_utf8_console(int *io_argc, char ***io_argv) {
    (void)io_argc; (void)io_argv;
}
static int hf_read_utf8_line(char *buf, size_t cap) {
    return fgets(buf, (int)cap, stdin) != NULL;
}
#endif

/* =========================================================================
   HuggingFace config.json + .safetensors Header Ground-Truth Inspector
   ========================================================================= */
typedef struct {
    char           model_type[32];
    int            hidden_size;
    int            intermediate_size;
    int            num_hidden_layers;
    int            num_attention_heads;
    int            num_key_value_heads;
    int            head_dim;
    int            vocab_size;
    float          rms_norm_eps;
    float          rope_theta;
    float          rope_scale;
    float          rope_low_freq_factor;
    float          rope_high_freq_factor;
    float          rope_orig_ctx;
    int            tie_word_embeddings;
    int            qkv_bias;
    int            o_bias;
    int            mlp_bias;
    TkmQuantType   quant_mode;
    TkmQuantType   emb_quant_mode;
    TkmKvQuantType kv_quant_mode;
    char           quant_method[32];
    int            quant_bits;
    int            quant_group_size;
    int            has_qk_norm;
    int            has_qkv_proj;
    int            has_gate_up_proj;
    int            has_pre_ffn_norm;
    int            is_gemma2;
    float          attn_softcap;
    float          final_softcap;
    int            sliding_window;
    int            lora_r;
    float          lora_alpha;
    int32_t        bos_id;
    int32_t eos_ids[16];
    int     num_eos_ids;
} HfModelConfig;

static char *read_whole_text(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    char *buf = (char*)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return NULL; }
    buf[sz] = '\0';
    fclose(f);
    if (out_len) *out_len = (size_t)sz;
    return buf;
}

static const char *find_json_key_val(const char *json, const char *key) {
    char pat[96];
    int plen = snprintf(pat, sizeof(pat), "\"%s\"", key);
    if (plen <= 0) return NULL;
    const char *p = json;
    while ((p = strstr(p, pat)) != NULL) {
        const char *q = p + plen;
        while (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r') q++;
        if (*q == ':') {
            q++;
            while (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r') q++;
            return q;
        }
        p += plen;
    }
    return NULL;
}

static int json_get_int(const char *json, const char *key, int def_val) {
    const char *v = find_json_key_val(json, key);
    if (!v || (!isdigit((unsigned char)*v) && *v != '-')) return def_val;
    return (int)strtol(v, NULL, 10);
}

static float json_get_float(const char *json, const char *key, float def_val) {
    const char *v = find_json_key_val(json, key);
    if (!v || (!isdigit((unsigned char)*v) && *v != '-' && *v != '.')) return def_val;
    return strtof(v, NULL);
}

static int json_get_bool(const char *json, const char *key, int def_val) {
    const char *v = find_json_key_val(json, key);
    if (!v) return def_val;
    if (!strncmp(v, "true", 4))  return 1;
    if (!strncmp(v, "false", 5)) return 0;
    return def_val;
}

static void json_get_str(const char *json, const char *key, char *dst, size_t cap, const char *def_val) {
    snprintf(dst, cap, "%s", def_val ? def_val : "");
    const char *v = find_json_key_val(json, key);
    if (!v || *v != '"') return;
    v++;
    size_t w = 0;
    while (*v && *v != '"' && w + 1 < cap) {
        if (*v == '\\' && v[1]) v++;
        dst[w++] = *v++;
    }
    dst[w] = '\0';
}

static void add_eos_id(HfModelConfig *cfg, int32_t id) {
    if (id < 0 || cfg->num_eos_ids >= (int)(sizeof(cfg->eos_ids) / sizeof(cfg->eos_ids[0]))) return;
    for (int i = 0; i < cfg->num_eos_ids; i++) {
        if (cfg->eos_ids[i] == id) return;
    }
    cfg->eos_ids[cfg->num_eos_ids++] = id;
}

static void json_collect_eos_ids(const char *json, HfModelConfig *cfg) {
    const char *v = find_json_key_val(json, "eos_token_id");
    if (!v) return;
    if (*v == '[') {
        v++;
        while (*v && *v != ']') {
            while (*v == ' ' || *v == '\t' || *v == '\n' || *v == '\r' || *v == ',') v++;
            if (*v == ']') break;
            if (isdigit((unsigned char)*v) || *v == '-') {
                char *endp = NULL;
                long val = strtol(v, &endp, 10);
                add_eos_id(cfg, (int32_t)val);
                v = endp;
            } else {
                v++;
            }
        }
    } else if (isdigit((unsigned char)*v) || *v == '-') {
        add_eos_id(cfg, (int32_t)strtol(v, NULL, 10));
    }
}

static const char *find_json_obj_end(const char *obj_start) {
    if (!obj_start || *obj_start != '{') return NULL;
    int depth = 0, in_str = 0, esc = 0;
    for (const char *p = obj_start; *p; p++) {
        char ch = *p;
        if (esc) { esc = 0; continue; }
        if (in_str) {
            if (ch == '\\') esc = 1;
            else if (ch == '"') in_str = 0;
            continue;
        }
        if (ch == '"') in_str = 1;
        else if (ch == '{') depth++;
        else if (ch == '}') {
            depth--;
            if (depth == 0) return p;
        }
    }
    return NULL;
}

static int parse_hf_config_json(const char *config_path, HfModelConfig *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->rms_norm_eps          = 1e-5f;
    cfg->rope_theta            = 10000.0f;
    cfg->rope_scale            = 1.0f;
    cfg->rope_low_freq_factor  = 1.0f;
    cfg->rope_high_freq_factor = 4.0f;
    cfg->rope_orig_ctx         = 8192.0f;
    cfg->quant_group_size      = 128;
    cfg->lora_alpha            = 32.0f;
    cfg->bos_id                = -1;

    char *json = read_whole_text(config_path, NULL);
    if (!json) return 0;

    json_get_str(json, "model_type", cfg->model_type, sizeof(cfg->model_type), "llama");
    cfg->hidden_size         = json_get_int(json, "hidden_size", 0);
    cfg->intermediate_size   = json_get_int(json, "intermediate_size", 0);
    cfg->num_hidden_layers   = json_get_int(json, "num_hidden_layers", 0);
    cfg->num_attention_heads = json_get_int(json, "num_attention_heads", 0);
    cfg->num_key_value_heads = json_get_int(json, "num_key_value_heads", cfg->num_attention_heads);
    cfg->head_dim            = json_get_int(json, "head_dim",
                                            cfg->num_attention_heads > 0 ? (cfg->hidden_size / cfg->num_attention_heads) : 64);
    cfg->vocab_size          = json_get_int(json, "vocab_size", 0);
    cfg->rms_norm_eps        = json_get_float(json, "rms_norm_eps", 1e-5f);
    cfg->rope_theta          = json_get_float(json, "rope_theta", 10000.0f);
    cfg->tie_word_embeddings = json_get_bool(json, "tie_word_embeddings", 0);
    cfg->bos_id              = (int32_t)json_get_int(json, "bos_token_id", -1);
    json_collect_eos_ids(json, cfg);

    cfg->is_gemma2      = (!strcmp(cfg->model_type, "gemma2")) ? 1 : 0;
    cfg->attn_softcap   = json_get_float(json, "attn_logit_softcapping", 0.0f);
    cfg->final_softcap  = json_get_float(json, "final_logit_softcapping", 0.0f);
    cfg->sliding_window = json_get_int(json, "sliding_window", 0);
    if (!strcmp(cfg->model_type, "qwen3")) cfg->has_qk_norm = 1;

    int attn_bias = json_get_bool(json, "attention_bias", -1);
    if (!strcmp(cfg->model_type, "qwen2")) {
        cfg->qkv_bias = 1;
        cfg->o_bias   = 0;
        cfg->mlp_bias = 0;
    } else {
        cfg->qkv_bias = (attn_bias > 0) ? 1 : 0;
        cfg->o_bias   = (attn_bias > 0) ? 1 : 0;
        cfg->mlp_bias = json_get_bool(json, "mlp_bias", 0);
    }

    const char *rs = find_json_key_val(json, "rope_scaling");
    if (rs && *rs == '{') {
        const char *rs_end = find_json_obj_end(rs);
        if (rs_end) {
            size_t rlen = (size_t)(rs_end - rs + 1);
            char *sub = (char*)malloc(rlen + 1);
            if (sub) {
                memcpy(sub, rs, rlen);
                sub[rlen] = '\0';
                char rtype[32];
                json_get_str(sub, "rope_type", rtype, sizeof(rtype), "");
                if (!rtype[0]) json_get_str(sub, "type", rtype, sizeof(rtype), "");
                float factor = json_get_float(sub, "factor", 1.0f);
                if (!strcmp(rtype, "llama3") && factor > 1.0f) {
                    cfg->rope_scale            = factor;
                    cfg->rope_low_freq_factor  = json_get_float(sub, "low_freq_factor", 1.0f);
                    cfg->rope_high_freq_factor = json_get_float(sub, "high_freq_factor", 4.0f);
                    cfg->rope_orig_ctx         = json_get_float(sub, "original_max_position_embeddings", 8192.0f);
                }
                free(sub);
            }
        }
    }

    const char *qc = find_json_key_val(json, "quantization_config");
    if (qc && *qc == '{') {
        const char *qc_end = find_json_obj_end(qc);
        if (qc_end) {
            size_t qlen = (size_t)(qc_end - qc + 1);
            char *qsub = (char*)malloc(qlen + 1);
            if (qsub) {
                memcpy(qsub, qc, qlen);
                qsub[qlen] = '\0';
                json_get_str(qsub, "quant_method", cfg->quant_method, sizeof(cfg->quant_method), "");
                cfg->quant_bits       = json_get_int(qsub, "bits", 0);
                cfg->quant_group_size = json_get_int(qsub, "group_size", 128);
                if (cfg->quant_bits == 4 &&
                    (!strcmp(cfg->quant_method, "awq") || !strcmp(cfg->quant_method, "gptq"))) {
                    cfg->quant_mode = TKM_QUANT_W4A16;
                } else if (cfg->quant_bits == 8) {
                    cfg->quant_mode = TKM_QUANT_W8A16;
                }
                free(qsub);
            }
        }
    }

    free(json);
    return (cfg->hidden_size > 0 && cfg->intermediate_size > 0 &&
            cfg->num_hidden_layers > 0 && cfg->num_attention_heads > 0 &&
            cfg->num_key_value_heads > 0 && cfg->vocab_size > 0);
}

static int hdr_has_tensor(const char *hdr, const char *tensor_name) {
    char pat[160];
    int n = snprintf(pat, sizeof(pat), "\"%s\"", tensor_name);
    if (n <= 0) return 0;
    return strstr(hdr, pat) != NULL;
}

static int hdr_get_tensor_begin(const char *hdr, uint64_t hdr_len, const char *tensor_name, uint64_t *out_abs_off) {
    char pat[160];
    snprintf(pat, sizeof(pat), "\"%s\"", tensor_name);
    const char *p = strstr(hdr, pat);
    if (!p) return 0;
    const char *doff = strstr(p, "\"data_offsets\"");
    if (!doff) return 0;
    const char *lb = strchr(doff, '[');
    if (!lb) return 0;
    uint64_t rel = (uint64_t)strtoull(lb + 1, NULL, 10);
    *out_abs_off = 8ULL + hdr_len + rel;
    return 1;
}

static void inspect_single_st_hdr(const char *st_path, HfModelConfig *cfg,
                                  int *saw_lm_head, uint64_t *emb_off, char *emb_shard,
                                  uint64_t *head_off, char *head_shard,
                                  int *saw_layer0, int *saw_qbias) {
    FILE *f = fopen(st_path, "rb");
    if (!f) return;
    uint8_t sz_le[8];
    if (fread(sz_le, 1, 8, f) != 8) { fclose(f); return; }
    uint64_t hlen = 0;
    for (int i = 0; i < 8; i++) hlen |= ((uint64_t)sz_le[i]) << (i * 8);
    if (hlen == 0 || hlen > 64ULL * 1024ULL * 1024ULL) { fclose(f); return; }
    char *hdr = (char*)malloc((size_t)hlen + 1);
    if (!hdr) { fclose(f); return; }
    if (fread(hdr, 1, (size_t)hlen, f) == (size_t)hlen) {
        hdr[hlen] = '\0';
        if (hdr_has_tensor(hdr, "model.layers.0.self_attn.q_proj.weight") ||
            hdr_has_tensor(hdr, "model.layers.0.self_attn.q_proj.qweight") ||
            hdr_has_tensor(hdr, "model.layers.0.self_attn.qkv_proj.weight")) {
            *saw_layer0 = 1;
            if (hdr_has_tensor(hdr, "model.layers.0.self_attn.qkv_proj.weight")) cfg->has_qkv_proj = 1;
            if (hdr_has_tensor(hdr, "model.layers.0.self_attn.q_norm.weight"))   cfg->has_qk_norm  = 1;
            if (hdr_has_tensor(hdr, "model.layers.0.self_attn.q_proj.bias") ||
                hdr_has_tensor(hdr, "model.layers.0.self_attn.qkv_proj.bias")) *saw_qbias = 1;
            if (hdr_has_tensor(hdr, "model.layers.0.self_attn.o_proj.bias")) cfg->o_bias = 1;
            if (hdr_has_tensor(hdr, "model.layers.0.self_attn.q_proj.qweight")) {
                cfg->quant_mode = TKM_QUANT_W4A16;
                if (!cfg->quant_method[0]) snprintf(cfg->quant_method, sizeof(cfg->quant_method), "awq/gptq");
                if (cfg->quant_group_size <= 0) cfg->quant_group_size = 128;
            }
        }
        if (hdr_has_tensor(hdr, "model.layers.0.mlp.gate_up_proj.weight")) cfg->has_gate_up_proj = 1;
        if (hdr_has_tensor(hdr, "model.layers.0.mlp.gate_proj.bias"))    cfg->mlp_bias = 1;
        if (hdr_has_tensor(hdr, "model.layers.0.pre_feedforward_layernorm.weight")) cfg->has_pre_ffn_norm = 1;

        uint64_t off = 0;
        if (hdr_get_tensor_begin(hdr, hlen, "model.embed_tokens.weight", &off)) {
            *emb_off = off;
            snprintf(emb_shard, 1024, "%s", st_path);
        }
        if (hdr_get_tensor_begin(hdr, hlen, "lm_head.weight", &off)) {
            *saw_lm_head = 1;
            *head_off = off;
            snprintf(head_shard, 1024, "%s", st_path);
        }
    }
    free(hdr);
    fclose(f);
}

static void inspect_safetensors_dir(const char *model_dir, HfModelConfig *cfg) {
    char single_path[1024], idx_path[1024];
    snprintf(single_path, sizeof(single_path), "%s/model.safetensors", model_dir);
    snprintf(idx_path, sizeof(idx_path), "%s/model.safetensors.index.json", model_dir);

    int saw_lm_head = 0, saw_layer0 = 0, saw_qbias = 0;
    uint64_t emb_off = 0, head_off = 0;
    char emb_shard[1024] = "", head_shard[1024] = "";

    FILE *fs = fopen(single_path, "rb");
    if (fs) {
        fclose(fs);
        inspect_single_st_hdr(single_path, cfg, &saw_lm_head, &emb_off, emb_shard,
                              &head_off, head_shard, &saw_layer0, &saw_qbias);
    } else {
        char *idx_json = read_whole_text(idx_path, NULL);
        if (idx_json) {
            const char *keys[7] = {
                "model.layers.0.self_attn.q_proj.weight",
                "model.layers.0.self_attn.q_proj.qweight",
                "model.layers.0.self_attn.qkv_proj.weight",
                "model.layers.0.mlp.gate_up_proj.weight",
                "model.layers.0.mlp.gate_proj.weight",
                "model.embed_tokens.weight",
                "lm_head.weight"
            };
            char visited[8][512];
            int n_vis = 0;
            for (int k = 0; k < 7; k++) {
                char shard_rel[512] = "";
                json_get_str(idx_json, keys[k], shard_rel, sizeof(shard_rel), "");
                if (!shard_rel[0]) continue;
                int dup = 0;
                for (int v = 0; v < n_vis; v++) if (!strcmp(visited[v], shard_rel)) { dup = 1; break; }
                if (dup) continue;
                if (n_vis < 8) snprintf(visited[n_vis++], 512, "%s", shard_rel);
                char shard_full[1024];
                snprintf(shard_full, sizeof(shard_full), "%s/%s", model_dir, shard_rel);
                inspect_single_st_hdr(shard_full, cfg, &saw_lm_head, &emb_off, emb_shard,
                                      &head_off, head_shard, &saw_layer0, &saw_qbias);
            }
            free(idx_json);
        }
    }

    if (saw_layer0) cfg->qkv_bias = saw_qbias ? 1 : 0;
    if (!saw_lm_head) {
        cfg->tie_word_embeddings = 1;
    } else if (emb_shard[0] && head_shard[0]) {
        FILE *fe = fopen(emb_shard, "rb");
        FILE *fh = fopen(head_shard, "rb");
        if (fe && fh) {
            uint8_t be[256], bh[256];
            memset(be, 0, sizeof(be)); memset(bh, 0, sizeof(bh));
            int ok_read = 0;
            if (fseek(fe, (long)emb_off, SEEK_SET) == 0 && fseek(fh, (long)head_off, SEEK_SET) == 0) {
                if (fread(be, 1, 256, fe) == 256 && fread(bh, 1, 256, fh) == 256) ok_read = 1;
            }
            if (ok_read && memcmp(be, bh, 256) != 0) cfg->tie_word_embeddings = 0;
        }
        if (fe) fclose(fe);
        if (fh) fclose(fh);
    }
}

/* =========================================================================
   Dynamic .tkm DSL Synthesis & HuggingFace Safetensors Key Mapping
   ========================================================================= */
static char *synthesize_hf_tkm_dsl(const HfModelConfig *cfg, int prefill_chunk_seq) {
    size_t cap = (size_t)cfg->num_hidden_layers * 768 + 8192;
    char *dsl = (char*)malloc(cap);
    if (!dsl) return NULL;

    int q_dim  = cfg->num_attention_heads * cfg->head_dim;
    int kv_dim = cfg->num_key_value_heads * cfg->head_dim;

    char rope_args[256];
    if (cfg->rope_scale > 1.0f) {
        snprintf(rope_args, sizeof(rope_args),
                 "theta=%.1f, scale=%.4f, low_freq_factor=%.4f, high_freq_factor=%.4f, original_context_length=%.1f",
                 cfg->rope_theta, cfg->rope_scale, cfg->rope_low_freq_factor,
                 cfg->rope_high_freq_factor, cfg->rope_orig_ctx);
    } else {
        snprintf(rope_args, sizeof(rope_args), "theta=%.1f", cfg->rope_theta);
    }

    const char *qkv_b = cfg->qkv_bias ? "true" : "false";
    const char *o_b   = cfg->o_bias   ? "true" : "false";
    const char *mlp_b = cfg->mlp_bias ? "true" : "false";

    char quant_line[64] = "";
    char kv_line[32]    = "";
    char lora_line[64]  = "";
    int gs = cfg->quant_group_size > 0 ? cfg->quant_group_size : 128;
    if (cfg->quant_mode == TKM_QUANT_W4A16) {
        snprintf(quant_line, sizeof(quant_line), "quant: w4a16(group=%d)\n", gs);
    } else if (cfg->quant_mode == TKM_QUANT_W8A16) {
        snprintf(quant_line, sizeof(quant_line), "quant: w8a16(group=%d)\n", gs);
    }
    if (cfg->kv_quant_mode == TKM_KV_INT8) snprintf(kv_line, sizeof(kv_line), "kv_quant: int8\n");
    else if (cfg->kv_quant_mode == TKM_KV_INT4) snprintf(kv_line, sizeof(kv_line), "kv_quant: int4\n");
    if (cfg->lora_r > 0) {
        snprintf(lora_line, sizeof(lora_line), "lora: r=%d, alpha=%.4g\n",
                 cfg->lora_r, cfg->lora_alpha > 0.0f ? cfg->lora_alpha : 32.0f);
    }

    char emb_spec[128];
    if (cfg->emb_quant_mode == TKM_QUANT_W4A16) {
        snprintf(emb_spec, sizeof(emb_spec), "Embedding(vocab=%d, dim=%d, quant=w4a16, group=%d)",
                 cfg->vocab_size, cfg->hidden_size, gs);
    } else if (cfg->emb_quant_mode == TKM_QUANT_W8A16) {
        snprintf(emb_spec, sizeof(emb_spec), "Embedding(vocab=%d, dim=%d, quant=w8a16, group=%d)",
                 cfg->vocab_size, cfg->hidden_size, gs);
    } else {
        snprintf(emb_spec, sizeof(emb_spec), "Embedding(vocab=%d, dim=%d)",
                 cfg->vocab_size, cfg->hidden_size);
    }

    char emb_scale_str[64] = "";
    if (cfg->is_gemma2) {
        snprintf(emb_scale_str, sizeof(emb_scale_str), " -> Scale(%.8g)", sqrt((double)cfg->hidden_size));
    }

    char q_norm_str[64] = "", k_norm_str[64] = "";
    if (cfg->has_qk_norm) {
        snprintf(q_norm_str, sizeof(q_norm_str), " -> QKNorm(%.8g, d=%d)", cfg->rms_norm_eps, cfg->head_dim);
        snprintf(k_norm_str, sizeof(k_norm_str), " -> QKNorm(%.8g, d=%d)", cfg->rms_norm_eps, cfg->head_dim);
    }

    const char *act_name = cfg->is_gemma2 ? "GELU" : "SiLU";
    int heterogeneous_layers = (cfg->is_gemma2 && cfg->sliding_window > 0);
    size_t pos = (size_t)snprintf(dsl, cap,
        "# Auto-synthesized by Tokamak v7.1.0 hf_llm_chat (%s: %dL, H=%d, V=%d)\n"
        "input: tokens %d\n"
        "prng: pcg32\n"
        "%s%s%s\n"
        "flow:\n"
        "  embed: %s%s\n\n",
        cfg->model_type, cfg->num_hidden_layers, cfg->hidden_size, cfg->vocab_size,
        prefill_chunk_seq, quant_line, kv_line, lora_line, emb_spec, emb_scale_str);

    int loop_n = heterogeneous_layers ? cfg->num_hidden_layers : 1;
    for (int l = 0; l < loop_n; l++) {
        char gqa_extra[96] = "";
        size_t gx = 0;
        if (cfg->attn_softcap > 0.0f) {
            gx += (size_t)snprintf(gqa_extra + gx, sizeof(gqa_extra) - gx, ", softcap=%.6g", cfg->attn_softcap);
        }
        int layer_win = cfg->sliding_window;
        if (cfg->is_gemma2 && (l % 2) != 0) layer_win = 0;
        if (layer_win > 0) {
            snprintf(gqa_extra + gx, sizeof(gqa_extra) - gx, ", window=%d", layer_win);
        }
        char hdr_line[64];
        if (heterogeneous_layers) snprintf(hdr_line, sizeof(hdr_line), "  layer_%d: {\n", l);
        else                      snprintf(hdr_line, sizeof(hdr_line), "  layer x %d: {\n", cfg->num_hidden_layers);
        pos += (size_t)snprintf(dsl + pos, cap - pos,
            "%s"
            "    attn: {\n"
            "      branch: RMSNorm(%.8g) -> {\n"
            "        q: FC(%d, bias=%s)%s -> RoPE(%s)\n"
            "        k: FC(%d, bias=%s)%s -> RoPE(%s)\n"
            "        v: FC(%d, bias=%s)\n"
            "      } -> GQA(q=%d, kv=%d, d=%d, causal=true%s) -> FC(%d, bias=%s)\n"
            "      skip: Identity\n"
            "    } -> Add\n\n"
            "    ffn: {\n"
            "      branch: RMSNorm(%.8g) -> {\n"
            "        gate: FC(%d, bias=%s) -> %s\n"
            "        up: FC(%d, bias=%s)\n"
            "      } -> Mul -> FC(%d, bias=%s)\n"
            "      skip: Identity\n"
            "    } -> Add\n"
            "  }\n\n",
            hdr_line,
            cfg->rms_norm_eps,
            q_dim, qkv_b, q_norm_str, rope_args,
            kv_dim, qkv_b, k_norm_str, rope_args,
            kv_dim, qkv_b,
            cfg->num_attention_heads, cfg->num_key_value_heads, cfg->head_dim, gqa_extra,
            cfg->hidden_size, o_b,
            cfg->rms_norm_eps,
            cfg->intermediate_size, mlp_b, act_name,
            cfg->intermediate_size, mlp_b,
            cfg->hidden_size, mlp_b);
    }

    char head_cap_str[48] = "";
    if (cfg->final_softcap > 0.0f) {
        snprintf(head_cap_str, sizeof(head_cap_str), " -> SoftCap(%.6g)", cfg->final_softcap);
    }
    snprintf(dsl + pos, cap - pos,
        "  norm: RMSNorm(%.8g)\n"
        "  head: FC(%d%s, bias=false)%s\n",
        cfg->rms_norm_eps,
        cfg->vocab_size, cfg->tie_word_embeddings ? ", tie=embed" : "", head_cap_str);

    return dsl;
}

typedef struct {
    TkmSafetensorMapEntry *entries;
    char                  *str_arena;
    size_t                 count;
} HfWeightMap;

static void add_map_pair(HfWeightMap *m, size_t *arena_off, size_t arena_cap,
                         const char *hf_name, const char *tkm_name, uint32_t flags) {
    size_t l1 = strlen(hf_name) + 1;
    size_t l2 = strlen(tkm_name) + 1;
    if (*arena_off + l1 + l2 > arena_cap) return;
    char *s1 = m->str_arena + *arena_off;
    memcpy(s1, hf_name, l1);
    *arena_off += l1;
    char *s2 = m->str_arena + *arena_off;
    memcpy(s2, tkm_name, l2);
    *arena_off += l2;

    m->entries[m->count].file_tensor_name  = s1;
    m->entries[m->count].target_param_name = s2;
    m->entries[m->count].flags             = flags;
    m->count++;
}

static HfWeightMap build_hf_weight_map(const HfModelConfig *cfg) {
    HfWeightMap m;
    memset(&m, 0, sizeof(m));
    size_t max_entries = (size_t)cfg->num_hidden_layers * 20 + 8;
    size_t arena_cap   = max_entries * 180;
    m.entries   = (TkmSafetensorMapEntry*)calloc(max_entries, sizeof(TkmSafetensorMapEntry));
    m.str_arena = (char*)malloc(arena_cap);
    size_t off  = 0;

    uint32_t norm_flag = cfg->is_gemma2 ? TKM_ST_ADD_ONE : TKM_ST_NONE;
    int q_dim  = cfg->num_attention_heads * cfg->head_dim;
    int kv_dim = cfg->num_key_value_heads * cfg->head_dim;
    int heterogeneous = (cfg->is_gemma2 && cfg->sliding_window > 0);

    add_map_pair(&m, &off, arena_cap, "model.embed_tokens.weight", "embed.weight", TKM_ST_NONE);
    add_map_pair(&m, &off, arena_cap, "model.norm.weight",         "norm.weight",  norm_flag);
    if (!cfg->tie_word_embeddings) {
        add_map_pair(&m, &off, arena_cap, "lm_head.weight", "head.weight", TKM_ST_TRANSPOSE_2D);
    }

    char hf[160], tk[160], lpfx[32];
    for (int i = 0; i < cfg->num_hidden_layers; i++) {
        if (heterogeneous) snprintf(lpfx, sizeof(lpfx), "layer_%d", i);
        else               snprintf(lpfx, sizeof(lpfx), "layer.%d", i);

        snprintf(hf, sizeof(hf), "model.layers.%d.input_layernorm.weight", i);
        snprintf(tk, sizeof(tk), "%s.attn.branch.weight", lpfx);
        add_map_pair(&m, &off, arena_cap, hf, tk, norm_flag);

        if (cfg->has_qkv_proj) {
            snprintf(hf, sizeof(hf), "model.layers.%d.self_attn.qkv_proj.weight[0:%d]", i, q_dim);
            snprintf(tk, sizeof(tk), "%s.attn.branch.q.weight", lpfx);
            add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D | TKM_ST_PERMUTE_ROPE_SPLIT_HALF);

            snprintf(hf, sizeof(hf), "model.layers.%d.self_attn.qkv_proj.weight[%d:%d]", i, q_dim, q_dim + kv_dim);
            snprintf(tk, sizeof(tk), "%s.attn.branch.k.weight", lpfx);
            add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D | TKM_ST_PERMUTE_ROPE_SPLIT_HALF);

            snprintf(hf, sizeof(hf), "model.layers.%d.self_attn.qkv_proj.weight[%d:%d]", i, q_dim + kv_dim, q_dim + 2 * kv_dim);
            snprintf(tk, sizeof(tk), "%s.attn.branch.v.weight", lpfx);
            add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        } else {
            snprintf(hf, sizeof(hf), "model.layers.%d.self_attn.q_proj.weight", i);
            snprintf(tk, sizeof(tk), "%s.attn.branch.q.weight", lpfx);
            add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D | TKM_ST_PERMUTE_ROPE_SPLIT_HALF);

            snprintf(hf, sizeof(hf), "model.layers.%d.self_attn.k_proj.weight", i);
            snprintf(tk, sizeof(tk), "%s.attn.branch.k.weight", lpfx);
            add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D | TKM_ST_PERMUTE_ROPE_SPLIT_HALF);

            snprintf(hf, sizeof(hf), "model.layers.%d.self_attn.v_proj.weight", i);
            snprintf(tk, sizeof(tk), "%s.attn.branch.v.weight", lpfx);
            add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        }

        if (cfg->has_qk_norm) {
            snprintf(hf, sizeof(hf), "model.layers.%d.self_attn.q_norm.weight", i);
            snprintf(tk, sizeof(tk), "%s.attn.branch.q.qknorm.weight", lpfx);
            add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_PERMUTE_ROPE_SPLIT_HALF | TKM_ST_TILE_HEADS);

            snprintf(hf, sizeof(hf), "model.layers.%d.self_attn.k_norm.weight", i);
            snprintf(tk, sizeof(tk), "%s.attn.branch.k.qknorm.weight", lpfx);
            add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_PERMUTE_ROPE_SPLIT_HALF | TKM_ST_TILE_HEADS);
        }

        if (cfg->qkv_bias) {
            snprintf(hf, sizeof(hf), "model.layers.%d.self_attn.q_proj.bias", i);
            snprintf(tk, sizeof(tk), "%s.attn.branch.q.bias", lpfx);
            add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_PERMUTE_ROPE_SPLIT_HALF);

            snprintf(hf, sizeof(hf), "model.layers.%d.self_attn.k_proj.bias", i);
            snprintf(tk, sizeof(tk), "%s.attn.branch.k.bias", lpfx);
            add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_PERMUTE_ROPE_SPLIT_HALF);

            snprintf(hf, sizeof(hf), "model.layers.%d.self_attn.v_proj.bias", i);
            snprintf(tk, sizeof(tk), "%s.attn.branch.v.bias", lpfx);
            add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);
        }

        snprintf(hf, sizeof(hf), "model.layers.%d.self_attn.o_proj.weight", i);
        snprintf(tk, sizeof(tk), "%s.attn.branch.fc.weight", lpfx);
        add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);

        if (cfg->o_bias) {
            snprintf(hf, sizeof(hf), "model.layers.%d.self_attn.o_proj.bias", i);
            snprintf(tk, sizeof(tk), "%s.attn.branch.fc.bias", lpfx);
            add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);
        }

        snprintf(hf, sizeof(hf), cfg->has_pre_ffn_norm
                 ? "model.layers.%d.pre_feedforward_layernorm.weight"
                 : "model.layers.%d.post_attention_layernorm.weight", i);
        snprintf(tk, sizeof(tk), "%s.ffn.branch.weight", lpfx);
        add_map_pair(&m, &off, arena_cap, hf, tk, norm_flag);

        if (cfg->has_gate_up_proj) {
            snprintf(hf, sizeof(hf), "model.layers.%d.mlp.gate_up_proj.weight[0:%d]", i, cfg->intermediate_size);
            snprintf(tk, sizeof(tk), "%s.ffn.branch.gate.weight", lpfx);
            add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);

            snprintf(hf, sizeof(hf), "model.layers.%d.mlp.gate_up_proj.weight[%d:%d]", i, cfg->intermediate_size, 2 * cfg->intermediate_size);
            snprintf(tk, sizeof(tk), "%s.ffn.branch.up.weight", lpfx);
            add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        } else {
            snprintf(hf, sizeof(hf), "model.layers.%d.mlp.gate_proj.weight", i);
            snprintf(tk, sizeof(tk), "%s.ffn.branch.gate.weight", lpfx);
            add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);

            snprintf(hf, sizeof(hf), "model.layers.%d.mlp.up_proj.weight", i);
            snprintf(tk, sizeof(tk), "%s.ffn.branch.up.weight", lpfx);
            add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        }

        snprintf(hf, sizeof(hf), "model.layers.%d.mlp.down_proj.weight", i);
        snprintf(tk, sizeof(tk), "%s.ffn.branch.fc.weight", lpfx);
        add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);

        if (cfg->mlp_bias) {
            snprintf(hf, sizeof(hf), "model.layers.%d.mlp.gate_proj.bias", i);
            snprintf(tk, sizeof(tk), "%s.ffn.branch.gate.bias", lpfx);
            add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

            snprintf(hf, sizeof(hf), "model.layers.%d.mlp.up_proj.bias", i);
            snprintf(tk, sizeof(tk), "%s.ffn.branch.up.bias", lpfx);
            add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

            snprintf(hf, sizeof(hf), "model.layers.%d.mlp.down_proj.bias", i);
            snprintf(tk, sizeof(tk), "%s.ffn.branch.fc.bias", lpfx);
            add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);
        }
    }
    return m;
}

static void free_hf_weight_map(HfWeightMap *m) {
    free(m->entries);
    free(m->str_arena);
    memset(m, 0, sizeof(*m));
}

static int is_stop_token(const HfModelConfig *cfg, int32_t tok_id) {
    for (int i = 0; i < cfg->num_eos_ids; i++) {
        if (cfg->eos_ids[i] == tok_id) return 1;
    }
    return 0;
}

/* =========================================================================
   Streaming Generation Step & CLI Entrypoint
   ========================================================================= */
static int run_turn_generation(TkmRuntime *rt, const TkmTokenizer *tok, const HfModelConfig *cfg,
                               const int32_t *prompt_ids, int prompt_len, int max_new_tokens,
                               TkmChatTemplate tmpl) {
    int32_t next_tok = 0;
    double t0 = hf_now_ms();
    if (!tkm_runtime_prefill_sample_tokens(rt, prompt_ids, prompt_len, &next_tok)) {
        fprintf(stderr, "\n[Error] Prefill failed (KV-Cache full or invalid token input).\n");
        return 0;
    }
    double t_prefill = hf_now_ms() - t0;

    TkmUtf8Stream utf8;
    tkm_utf8_stream_init(&utf8);
    char piece[512];

    int gen_cnt = 0;
    double t_dec_start = hf_now_ms();
    for (int step = 0; step < max_new_tokens; step++) {
        if (is_stop_token(cfg, next_tok)) break;
        if (tkm_tokenizer_decode_stream(tok, &utf8, next_tok, 1, piece, sizeof(piece)) > 0 && piece[0]) {
            fputs(piece, stdout);
            fflush(stdout);
        }
        gen_cnt++;
        if (step + 1 >= max_new_tokens) break;
        if (tkm_runtime_get_kv_cache_pos(rt) >= 4096 && step > 0) {
            /* Guard checked inside decode_sample_token as well */
        }
        int32_t prev_tok = next_tok;
        if (!tkm_runtime_decode_sample_token(rt, &prev_tok, &next_tok)) break;
    }
    double t_decode = hf_now_ms() - t_dec_start;

    if (tkm_utf8_stream_flush(&utf8, piece, sizeof(piece)) > 0 && piece[0]) {
        fputs(piece, stdout);
    }

    /* Append trailing turn separator into KV-Cache context for multi-turn continuity */
    if (tmpl == TKM_CHAT_CHATML || tmpl == TKM_CHAT_LLAMA3) {
        const char *suffix = (tmpl == TKM_CHAT_CHATML) ? "<|im_end|>\n" : "<|eot_id|>";
        int32_t sids[16];
        size_t ns = tkm_tokenizer_encode(tok, suffix, 0, 1, sids, 16);
        if (ns > 0 && ns <= 16 && tkm_runtime_get_kv_cache_pos(rt) + (int)ns < 65536) {
            int32_t dummy = 0;
            tkm_runtime_prefill_sample_tokens(rt, sids, (int)ns, &dummy);
        }
    }

    double prefill_tps = (t_prefill > 0.0) ? ((double)prompt_len * 1000.0 / t_prefill) : 0.0;
    int dec_steps = (gen_cnt > 1) ? (gen_cnt - 1) : 0;
    double decode_tps  = (t_decode > 0.0 && dec_steps > 0) ? ((double)dec_steps * 1000.0 / t_decode) : 0.0;
    printf("\n[Stats] Prefill: %d tok in %.1f ms (%.1f tok/s) | Decode: %d tok in %.1f ms (%.1f tok/s) | KV Pos: %d\n",
           prompt_len, t_prefill, prefill_tps, dec_steps, t_decode, decode_tps,
           tkm_runtime_get_kv_cache_pos(rt));
    return 1;
}

static void print_usage(const char *prog) {
    printf("Usage: %s --model-dir <hf_dir> [options]\n"
           "Options:\n"
           "  --model-dir <dir>     Directory with config.json, tokenizer.json, model.safetensors\n"
           "  --prompt <text>       Single-shot prompt (omit for interactive multi-turn chat)\n"
           "  --system <text>       System prompt (default: helpful assistant)\n"
           "  --max-tokens <N>      Max generated tokens per turn (default: 256)\n"
           "  --max-seq <N>         KV-Cache max context length (default: 2048)\n"
           "  --chunk-seq <N>       Prefill chunk sequence length (default: 64)\n"
           "  --temp <float>        Sampling temperature; <= 0 for greedy (default: 0.7)\n"
           "  --top-k <int>         Top-k truncation (default: 40)\n"
           "  --top-p <float>       Top-p nucleus cutoff (default: 0.9)\n"
           "  --rep-penalty <float> Repetition penalty (default: 1.05)\n"
           "  --seed <uint64>       RNG seed (default: 42)\n"
           "  --raw                 Disable chat template formatting (raw completion mode)\n"
           "  --no-think            Append empty <think> block for Qwen3 direct answers\n"
           "  --quant <mode>        Weight mode: auto|fp16|w8a16|w4a16 (default: auto)\n"
           "  --emb-quant <mode>    Embedding/Tied-Head mode: fp16|w8a16|w4a16 (default: fp16)\n"
           "  --kv-quant <mode>     KV-Cache precision: fp16|int8|int4 (default: fp16)\n"
           "  --group-size <N>      Quantization group size (default: 128)\n"
           "  --lora <path>         Load PEFT LoRA adapter dir or adapter_model.safetensors\n"
           "  --lora-r <N>          Override LoRA rank (default: read adapter_config.json or 16)\n"
           "  --lora-alpha <float>  Override LoRA alpha (default: read adapter_config.json or 32)\n"
           "  --emit-tkm <path>     Export synthesized .tkm DSL file and continue\n", prog);
}

int main(int argc, char **argv) {
    hf_setup_utf8_console(&argc, &argv);

    const char *model_dir = NULL;
    const char *prompt    = NULL;
    const char *sys_msg   = "You are a helpful, concise assistant.";
    const char *emit_tkm  = NULL;
    const char *quant_cli     = "auto";
    const char *emb_quant_cli = "fp16";
    const char *kv_quant_cli  = "fp16";
    const char *lora_path     = NULL;
    int group_override    = 0;
    int lora_r_override   = 0;
    float lora_a_override = 0.0f;
    int max_tokens        = 256;
    int max_seq           = 2048;
    int chunk_seq         = 64;
    int raw_mode          = 0;
    int no_think          = 0;

    TkmSampleCfg scfg = tkm_sample_cfg_default();
    scfg.repetition_penalty = 1.05f;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--model-dir") && i + 1 < argc)        model_dir = argv[++i];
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
    if (!parse_hf_config_json(cfg_path, &mcfg)) {
        fprintf(stderr, "[Error] Failed to parse HuggingFace config: %s\n", cfg_path);
        return 1;
    }
    inspect_safetensors_dir(model_dir, &mcfg);
    if (!strcmp(quant_cli, "w4a16") || !strcmp(quant_cli, "int4")) {
        mcfg.quant_mode = TKM_QUANT_W4A16;
        if (!mcfg.quant_method[0]) snprintf(mcfg.quant_method, sizeof(mcfg.quant_method), "w4a16");
    } else if (!strcmp(quant_cli, "w8a16") || !strcmp(quant_cli, "int8")) {
        mcfg.quant_mode = TKM_QUANT_W8A16;
        snprintf(mcfg.quant_method, sizeof(mcfg.quant_method), "w8a16");
    } else if (!strcmp(quant_cli, "fp16") || !strcmp(quant_cli, "none")) {
        mcfg.quant_mode = TKM_QUANT_NONE;
    }
    if (!strcmp(emb_quant_cli, "w4a16") || !strcmp(emb_quant_cli, "int4")) mcfg.emb_quant_mode = TKM_QUANT_W4A16;
    else if (!strcmp(emb_quant_cli, "w8a16") || !strcmp(emb_quant_cli, "int8")) mcfg.emb_quant_mode = TKM_QUANT_W8A16;
    else mcfg.emb_quant_mode = TKM_QUANT_NONE;

    if (!strcmp(kv_quant_cli, "int8") || !strcmp(kv_quant_cli, "q8")) mcfg.kv_quant_mode = TKM_KV_INT8;
    else if (!strcmp(kv_quant_cli, "int4") || !strcmp(kv_quant_cli, "q4")) mcfg.kv_quant_mode = TKM_KV_INT4;
    else mcfg.kv_quant_mode = TKM_KV_FP16;
    if (group_override > 0) mcfg.quant_group_size = group_override;

    char lora_weights_file[512] = "";
    char lora_cfg_file[512]     = "";
    if (lora_path) {
        size_t lp_len = strlen(lora_path);
        if (lp_len >= 12 && !strcmp(lora_path + lp_len - 12, ".safetensors")) {
            snprintf(lora_weights_file, sizeof(lora_weights_file), "%s", lora_path);
            const char *slash = strrchr(lora_path, '/');
            const char *bslash = strrchr(lora_path, '\\');
            const char *sep = (!slash || (bslash && bslash > slash)) ? bslash : slash;
            if (sep) {
                size_t dlen = (size_t)(sep - lora_path);
                if (dlen > 0 && dlen + 24 < sizeof(lora_cfg_file)) {
                    memcpy(lora_cfg_file, lora_path, dlen);
                    lora_cfg_file[dlen] = '\0';
                    strcat(lora_cfg_file, "/adapter_config.json");
                }
            } else {
                snprintf(lora_cfg_file, sizeof(lora_cfg_file), "adapter_config.json");
            }
        } else {
            snprintf(lora_weights_file, sizeof(lora_weights_file), "%s/adapter_model.safetensors", lora_path);
            snprintf(lora_cfg_file, sizeof(lora_cfg_file), "%s/adapter_config.json", lora_path);
        }
        char *ac_json = read_whole_text(lora_cfg_file, NULL);
        if (ac_json) {
            mcfg.lora_r     = json_get_int(ac_json, "r", 16);
            mcfg.lora_alpha = json_get_float(ac_json, "lora_alpha", 32.0f);
            free(ac_json);
        }
        if (mcfg.lora_r <= 0) mcfg.lora_r = 16;
    }
    if (lora_r_override > 0)   mcfg.lora_r = lora_r_override;
    if (lora_a_override > 0.f) mcfg.lora_alpha = lora_a_override;

    printf("=== [Tokamak v7.1.0 HuggingFace Pure-C Runner] ===\n");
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
    TkmTokenizer *tok = tkm_tokenizer_load(tok_path);
    if (!tok) {
        fprintf(stderr, "[Error] Failed to load tokenizer: %s\n", tok_path);
        return 1;
    }
    printf("  Tokenizer  : %d entries loaded in %.1f ms\n",
           tkm_tokenizer_vocab_size(tok), hf_now_ms() - t_tok0);
    fflush(stdout);

    /* Register all model/template stop tokens */
    static const char *extra_stops[] = {
        "<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<|endoftext|>", "</s>", NULL
    };
    for (int i = 0; extra_stops[i]; i++) {
        add_eos_id(&mcfg, tkm_tokenizer_token_to_id(tok, extra_stops[i]));
    }
    add_eos_id(&mcfg, tkm_tokenizer_eos_id(tok));

    char *dsl = synthesize_hf_tkm_dsl(&mcfg, chunk_seq);
    if (!dsl) {
        tkm_tokenizer_free(tok);
        return 1;
    }
    if (emit_tkm) {
        FILE *ef = fopen(emit_tkm, "wb");
        if (ef) {
            fwrite(dsl, 1, strlen(dsl), ef);
            fclose(ef);
            printf("  Emitted DSL: %s\n", emit_tkm);
        }
    }

    /* Compile inference-only runtime (2-phase arena reuse, zero backward/optimizer overhead) */
    TkmGraph *g = (TkmGraph*)calloc(1, sizeof(TkmGraph));
    tkm_parse_dsl(g, dsl, 1);
    tkm_optimize_and_bind(g);
    tkm_plan_memory_ex(g, 0);
    char *cuda_src = tkm_codegen_cuda_string(g);
    TkmRuntime *rt = tkm_runtime_ignite_inference(g, cuda_src);
    free(cuda_src);
    free(g);
    free(dsl);
    if (!rt) {
        fprintf(stderr, "[Error] Failed to ignite Tokamak inference runtime.\n");
        tkm_tokenizer_free(tok);
        return 1;
    }

    HfWeightMap wmap = build_hf_weight_map(&mcfg);
    double t_st0 = hf_now_ms();
    int st_ok = tkm_load_safetensors(rt, model_dir, wmap.entries, wmap.count);
    if (st_ok && lora_weights_file[0]) {
        st_ok = tkm_load_lora_safetensors(rt, lora_weights_file, wmap.entries, wmap.count);
    }
    free_hf_weight_map(&wmap);
    if (!st_ok) {
        fprintf(stderr, "[Error] Failed to load weights from %s\n", model_dir);
        tkm_runtime_free(rt);
        tkm_tokenizer_free(tok);
        return 1;
    }
    printf("  Weights    : mmap-loaded in %.1f ms (trainable=%zu B)\n",
           hf_now_ms() - t_st0, tkm_runtime_trainable_bytes(rt));
    fflush(stdout);

    if (!tkm_runtime_enable_kv_cache_ex(rt, max_seq, mcfg.kv_quant_mode)) {
        fprintf(stderr, "[Error] Failed to enable KV-Cache (max_seq=%d, kv=%s).\n", max_seq, kstr);
        tkm_runtime_free(rt);
        tkm_tokenizer_free(tok);
        return 1;
    }
    tkm_runtime_set_sample_cfg(rt, &scfg);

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
        run_turn_generation(rt, tok, &mcfg, prompt_ids, (int)n_ids, max_tokens, TKM_CHAT_RAW);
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
            run_turn_generation(rt, tok, &mcfg, prompt_ids, (int)n_ids, max_tokens, tmpl);
        }
    }

    free(fmt_buf);
    free(prompt_ids);
    tkm_runtime_free(rt);
    tkm_tokenizer_free(tok);
    return 0;
}
