// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 Tokamak Authors
// Shared HuggingFace config/safetensors/DSL helpers for Pure-C inference tools.

#ifndef TKM_HF_COMMON_H
#define TKM_HF_COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <ctype.h>
#include "tkm.h"
#include "tkm_tokenizer.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <shellapi.h>
#ifdef _MSC_VER
#pragma comment(lib, "shell32.lib")
#endif
static double hf_now_ms(void) {
    static LARGE_INTEGER freq;
    LARGE_INTEGER now;
    if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&now);
    return (double)now.QuadPart * 1000.0 / (double)freq.QuadPart;
}
static void hf_setup_utf8_console(int *io_argc, char ***io_argv) {
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    int wargc = 0;
    LPWSTR *wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
    if (wargv && wargc > 0) {
        char **u8_argv = (char**)calloc((size_t)wargc + 1, sizeof(char*));
        if (u8_argv) {
            for (int i = 0; i < wargc; i++) {
                int bytes = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, NULL, 0, NULL, NULL);
                u8_argv[i] = (char*)malloc((size_t)(bytes > 0 ? bytes : 1));
                if (u8_argv[i] && bytes > 0) {
                    WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, u8_argv[i], bytes, NULL, NULL);
                } else if (u8_argv[i]) {
                    u8_argv[i][0] = '\0';
                }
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
static int hf_fseek64(FILE *f, uint64_t off) {
    return _fseeki64(f, (long long)off, SEEK_SET);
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
static int hf_fseek64(FILE *f, uint64_t off) {
    return fseek(f, (long)off, SEEK_SET);
}
#endif

typedef struct {
    char           model_type[32];
    char           text_prefix[32];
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
    int32_t        eos_ids[16];
    int            num_eos_ids;
    int            num_experts;
    int            num_experts_per_tok;
    int            moe_intermediate_size;
    int            norm_topk_prob;
    int            shared_expert_intermediate_size;
    int            has_shared_expert_gate;
    int            is_mixtral_moe;
    int            moe_host_offload;
} HfModelConfig;

static char *hf_read_whole_text(const char *path, size_t *out_len) {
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

static const char *hf_find_json_key_val(const char *json, const char *key) {
    char pat[128];
    int plen = snprintf(pat, sizeof(pat), "\"%s\"", key);
    if (plen <= 0 || (size_t)plen >= sizeof(pat)) return NULL;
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

static int hf_json_get_int(const char *json, const char *key, int def_val) {
    const char *v = hf_find_json_key_val(json, key);
    if (!v || (!isdigit((unsigned char)*v) && *v != '-')) return def_val;
    return (int)strtol(v, NULL, 10);
}

static float hf_json_get_float(const char *json, const char *key, float def_val) {
    const char *v = hf_find_json_key_val(json, key);
    if (!v || (!isdigit((unsigned char)*v) && *v != '-' && *v != '.')) return def_val;
    return strtof(v, NULL);
}

static int hf_json_get_bool(const char *json, const char *key, int def_val) {
    const char *v = hf_find_json_key_val(json, key);
    if (!v) return def_val;
    if (!strncmp(v, "true", 4))  return 1;
    if (!strncmp(v, "false", 5)) return 0;
    return def_val;
}

static void hf_json_get_str(const char *json, const char *key, char *dst, size_t cap, const char *def_val) {
    snprintf(dst, cap, "%s", def_val ? def_val : "");
    const char *v = hf_find_json_key_val(json, key);
    if (!v || *v != '"') return;
    v++;
    size_t w = 0;
    while (*v && *v != '"' && w + 1 < cap) {
        if (*v == '\\' && v[1]) v++;
        dst[w++] = *v++;
    }
    dst[w] = '\0';
}

static void hf_add_eos_id(HfModelConfig *cfg, int32_t id) {
    if (id < 0 || cfg->num_eos_ids >= (int)(sizeof(cfg->eos_ids) / sizeof(cfg->eos_ids[0]))) return;
    for (int i = 0; i < cfg->num_eos_ids; i++) {
        if (cfg->eos_ids[i] == id) return;
    }
    cfg->eos_ids[cfg->num_eos_ids++] = id;
}

static void hf_json_collect_eos_ids(const char *json, HfModelConfig *cfg) {
    const char *v = hf_find_json_key_val(json, "eos_token_id");
    if (!v) return;
    if (*v == '[') {
        v++;
        while (*v && *v != ']') {
            while (*v == ' ' || *v == '\t' || *v == '\n' || *v == '\r' || *v == ',') v++;
            if (*v == ']') break;
            if (isdigit((unsigned char)*v) || *v == '-') {
                char *endp = NULL;
                long val = strtol(v, &endp, 10);
                hf_add_eos_id(cfg, (int32_t)val);
                v = endp;
            } else {
                v++;
            }
        }
    } else if (isdigit((unsigned char)*v) || *v == '-') {
        hf_add_eos_id(cfg, (int32_t)strtol(v, NULL, 10));
    }
}

static const char *hf_find_json_obj_end(const char *obj_start) {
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

static int hf_parse_config_json(const char *config_path, HfModelConfig *cfg) {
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

    char *json = hf_read_whole_text(config_path, NULL);
    if (!json) return 0;

    hf_json_get_str(json, "model_type", cfg->model_type, sizeof(cfg->model_type), "llama");
    snprintf(cfg->text_prefix, sizeof(cfg->text_prefix), "model");

    char *text_sub = NULL;
    const char *tcfg_src = json;
    const char *tc = hf_find_json_key_val(json, "text_config");
    if (tc && *tc == '{') {
        const char *tc_end = hf_find_json_obj_end(tc);
        if (tc_end) {
            size_t tlen = (size_t)(tc_end - tc + 1);
            text_sub = (char*)malloc(tlen + 1);
            if (text_sub) {
                memcpy(text_sub, tc, tlen);
                text_sub[tlen] = '\0';
                tcfg_src = text_sub;
                snprintf(cfg->text_prefix, sizeof(cfg->text_prefix), "model.text_model");
                char sub_type[32] = "";
                hf_json_get_str(text_sub, "model_type", sub_type, sizeof(sub_type), "");
                if (sub_type[0]) snprintf(cfg->model_type, sizeof(cfg->model_type), "%s", sub_type);
            }
        }
    }

    cfg->hidden_size         = hf_json_get_int(tcfg_src, "hidden_size", 0);
    cfg->intermediate_size   = hf_json_get_int(tcfg_src, "intermediate_size", 0);
    cfg->num_hidden_layers   = hf_json_get_int(tcfg_src, "num_hidden_layers", 0);
    cfg->num_attention_heads = hf_json_get_int(tcfg_src, "num_attention_heads", 0);
    cfg->num_key_value_heads = hf_json_get_int(tcfg_src, "num_key_value_heads", cfg->num_attention_heads);
    cfg->head_dim            = hf_json_get_int(tcfg_src, "head_dim",
                                               cfg->num_attention_heads > 0 ? (cfg->hidden_size / cfg->num_attention_heads) : 64);
    cfg->vocab_size          = hf_json_get_int(json, "vocab_size", 0);
    if (cfg->vocab_size <= 0 && text_sub) cfg->vocab_size = hf_json_get_int(text_sub, "vocab_size", 0);
    cfg->rms_norm_eps        = hf_json_get_float(tcfg_src, "rms_norm_eps", 1e-5f);
    cfg->rope_theta          = hf_json_get_float(tcfg_src, "rope_theta", 10000.0f);
    cfg->tie_word_embeddings = hf_json_get_bool(json, "tie_word_embeddings", 0);
    if (text_sub && !hf_find_json_key_val(json, "tie_word_embeddings")) {
        cfg->tie_word_embeddings = hf_json_get_bool(text_sub, "tie_word_embeddings", 0);
    }
    cfg->bos_id              = (int32_t)hf_json_get_int(tcfg_src, "bos_token_id", -1);
    if (cfg->bos_id < 0) cfg->bos_id = (int32_t)hf_json_get_int(json, "bos_token_id", -1);
    hf_json_collect_eos_ids(tcfg_src, cfg);
    if (text_sub) hf_json_collect_eos_ids(json, cfg);

    cfg->is_gemma2      = (!strcmp(cfg->model_type, "gemma2")) ? 1 : 0;
    cfg->attn_softcap   = hf_json_get_float(tcfg_src, "attn_logit_softcapping", 0.0f);
    cfg->final_softcap  = hf_json_get_float(tcfg_src, "final_logit_softcapping", 0.0f);
    cfg->sliding_window = hf_json_get_int(tcfg_src, "sliding_window", 0);
    if (!strcmp(cfg->model_type, "qwen3")) cfg->has_qk_norm = 1;

    int attn_bias = hf_json_get_bool(tcfg_src, "attention_bias", -1);
    if (!strcmp(cfg->model_type, "qwen2")) {
        cfg->qkv_bias = 1;
        cfg->o_bias   = 0;
        cfg->mlp_bias = 0;
    } else {
        cfg->qkv_bias = (attn_bias > 0) ? 1 : 0;
        cfg->o_bias   = (attn_bias > 0) ? 1 : 0;
        cfg->mlp_bias = hf_json_get_bool(tcfg_src, "mlp_bias", 0);
    }

    const char *rs = hf_find_json_key_val(tcfg_src, "rope_scaling");
    if (rs && *rs == '{') {
        const char *rs_end = hf_find_json_obj_end(rs);
        if (rs_end) {
            size_t rlen = (size_t)(rs_end - rs + 1);
            char *sub = (char*)malloc(rlen + 1);
            if (sub) {
                memcpy(sub, rs, rlen);
                sub[rlen] = '\0';
                char rtype[32];
                hf_json_get_str(sub, "rope_type", rtype, sizeof(rtype), "");
                if (!rtype[0]) hf_json_get_str(sub, "type", rtype, sizeof(rtype), "");
                float factor = hf_json_get_float(sub, "factor", 1.0f);
                if (!strcmp(rtype, "llama3") && factor > 1.0f) {
                    cfg->rope_scale            = factor;
                    cfg->rope_low_freq_factor  = hf_json_get_float(sub, "low_freq_factor", 1.0f);
                    cfg->rope_high_freq_factor = hf_json_get_float(sub, "high_freq_factor", 4.0f);
                    cfg->rope_orig_ctx         = hf_json_get_float(sub, "original_max_position_embeddings", 8192.0f);
                }
                free(sub);
            }
        }
    }

    const char *qc = hf_find_json_key_val(json, "quantization_config");
    if (qc && *qc == '{') {
        const char *qc_end = hf_find_json_obj_end(qc);
        if (qc_end) {
            size_t qlen = (size_t)(qc_end - qc + 1);
            char *qsub = (char*)malloc(qlen + 1);
            if (qsub) {
                memcpy(qsub, qc, qlen);
                qsub[qlen] = '\0';
                hf_json_get_str(qsub, "quant_method", cfg->quant_method, sizeof(cfg->quant_method), "");
                cfg->quant_bits       = hf_json_get_int(qsub, "bits", 0);
                cfg->quant_group_size = hf_json_get_int(qsub, "group_size", 128);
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

    cfg->num_experts           = hf_json_get_int(tcfg_src, "num_experts",
                                 hf_json_get_int(tcfg_src, "num_local_experts",
                                 hf_json_get_int(tcfg_src, "n_routed_experts", 0)));
    cfg->num_experts_per_tok   = hf_json_get_int(tcfg_src, "num_experts_per_tok", 2);
    cfg->moe_intermediate_size = hf_json_get_int(tcfg_src, "moe_intermediate_size", cfg->intermediate_size);
    cfg->norm_topk_prob        = hf_json_get_bool(tcfg_src, "norm_topk_prob", 1);
    cfg->shared_expert_intermediate_size = hf_json_get_int(tcfg_src, "shared_expert_intermediate_size", 0);
    if (cfg->shared_expert_intermediate_size <= 0) {
        int n_sh = hf_json_get_int(tcfg_src, "n_shared_experts", 0);
        if (n_sh > 0) cfg->shared_expert_intermediate_size = n_sh * cfg->moe_intermediate_size;
    }
    if (strstr(cfg->model_type, "qwen2_moe") != NULL || strstr(cfg->model_type, "qwen3_moe") != NULL) {
        if (cfg->shared_expert_intermediate_size > 0) cfg->has_shared_expert_gate = 1;
    }
    if (strstr(cfg->model_type, "mixtral") != NULL) cfg->is_mixtral_moe = 1;

    free(text_sub);
    free(json);
    return (cfg->hidden_size > 0 && cfg->intermediate_size > 0 &&
            cfg->num_hidden_layers > 0 && cfg->num_attention_heads > 0 &&
            cfg->num_key_value_heads > 0 && cfg->vocab_size > 0);
}

static int hf_hdr_has_tensor(const char *hdr, const char *tensor_name) {
    char pat[160];
    int n = snprintf(pat, sizeof(pat), "\"%s\"", tensor_name);
    if (n <= 0) return 0;
    return strstr(hdr, pat) != NULL;
}

static int hf_hdr_get_tensor_begin(const char *hdr, uint64_t hdr_len, const char *tensor_name, uint64_t *out_abs_off) {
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

static void hf_inspect_single_st_hdr(const char *st_path, HfModelConfig *cfg,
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
        const char *tp = cfg->text_prefix[0] ? cfg->text_prefix : "model";
        char kq[160], kqw[160], kqkv[160], kqn[160], kqb[160], kqkvb[160], kob[160], kgu[160], kgb[160], kpfn[160], kemb[160];
        snprintf(kq,    sizeof(kq),    "%s.layers.0.self_attn.q_proj.weight", tp);
        snprintf(kqw,   sizeof(kqw),   "%s.layers.0.self_attn.q_proj.qweight", tp);
        snprintf(kqkv,  sizeof(kqkv),  "%s.layers.0.self_attn.qkv_proj.weight", tp);
        snprintf(kqn,   sizeof(kqn),   "%s.layers.0.self_attn.q_norm.weight", tp);
        snprintf(kqb,   sizeof(kqb),   "%s.layers.0.self_attn.q_proj.bias", tp);
        snprintf(kqkvb, sizeof(kqkvb), "%s.layers.0.self_attn.qkv_proj.bias", tp);
        snprintf(kob,   sizeof(kob),   "%s.layers.0.self_attn.o_proj.bias", tp);
        snprintf(kgu,   sizeof(kgu),   "%s.layers.0.mlp.gate_up_proj.weight", tp);
        snprintf(kgb,   sizeof(kgb),   "%s.layers.0.mlp.gate_proj.bias", tp);
        snprintf(kpfn,  sizeof(kpfn),  "%s.layers.0.pre_feedforward_layernorm.weight", tp);
        snprintf(kemb,  sizeof(kemb),  "%s.embed_tokens.weight", tp);
        if (hf_hdr_has_tensor(hdr, kq) ||
            hf_hdr_has_tensor(hdr, kqw) ||
            hf_hdr_has_tensor(hdr, kqkv)) {
            *saw_layer0 = 1;
            if (hf_hdr_has_tensor(hdr, kqkv)) cfg->has_qkv_proj = 1;
            if (hf_hdr_has_tensor(hdr, kqn))  cfg->has_qk_norm  = 1;
            if (hf_hdr_has_tensor(hdr, kqb) || hf_hdr_has_tensor(hdr, kqkvb)) *saw_qbias = 1;
            if (hf_hdr_has_tensor(hdr, kob))  cfg->o_bias = 1;
            if (hf_hdr_has_tensor(hdr, kqw)) {
                cfg->quant_mode = TKM_QUANT_W4A16;
                if (!cfg->quant_method[0]) snprintf(cfg->quant_method, sizeof(cfg->quant_method), "awq/gptq");
                if (cfg->quant_group_size <= 0) cfg->quant_group_size = 128;
            }
        }
        if (hf_hdr_has_tensor(hdr, kgu))  cfg->has_gate_up_proj = 1;
        if (hf_hdr_has_tensor(hdr, kgb))  cfg->mlp_bias = 1;
        if (hf_hdr_has_tensor(hdr, kpfn)) cfg->has_pre_ffn_norm = 1;
        {
            char ksgt[160], kmix[160];
            snprintf(ksgt, sizeof(ksgt), "%s.layers.0.mlp.shared_expert_gate.weight", tp);
            snprintf(kmix, sizeof(kmix), "%s.layers.0.block_sparse_moe.gate.weight", tp);
            if (hf_hdr_has_tensor(hdr, ksgt)) cfg->has_shared_expert_gate = 1;
            if (hf_hdr_has_tensor(hdr, kmix)) cfg->is_mixtral_moe = 1;
        }

        uint64_t off = 0;
        if (hf_hdr_get_tensor_begin(hdr, hlen, kemb, &off)) {
            *emb_off = off;
            snprintf(emb_shard, 1024, "%s", st_path);
        }
        if (hf_hdr_get_tensor_begin(hdr, hlen, "lm_head.weight", &off)) {
            *saw_lm_head = 1;
            *head_off = off;
            snprintf(head_shard, 1024, "%s", st_path);
        }
    }
    free(hdr);
    fclose(f);
}

static void hf_inspect_safetensors_dir(const char *model_dir, HfModelConfig *cfg) {
    char single_path[1024], idx_path[1024];
    snprintf(single_path, sizeof(single_path), "%s/model.safetensors", model_dir);
    snprintf(idx_path, sizeof(idx_path), "%s/model.safetensors.index.json", model_dir);

    int saw_lm_head = 0, saw_layer0 = 0, saw_qbias = 0;
    uint64_t emb_off = 0, head_off = 0;
    char emb_shard[1024] = "", head_shard[1024] = "";

    FILE *fs = fopen(single_path, "rb");
    if (fs) {
        fclose(fs);
        hf_inspect_single_st_hdr(single_path, cfg, &saw_lm_head, &emb_off, emb_shard,
                                 &head_off, head_shard, &saw_layer0, &saw_qbias);
    } else {
        char *idx_json = hf_read_whole_text(idx_path, NULL);
        if (idx_json) {
            const char *tp = cfg->text_prefix[0] ? cfg->text_prefix : "model";
            char idx_k[7][160];
            snprintf(idx_k[0], sizeof(idx_k[0]), "%s.layers.0.self_attn.q_proj.weight", tp);
            snprintf(idx_k[1], sizeof(idx_k[1]), "%s.layers.0.self_attn.q_proj.qweight", tp);
            snprintf(idx_k[2], sizeof(idx_k[2]), "%s.layers.0.self_attn.qkv_proj.weight", tp);
            snprintf(idx_k[3], sizeof(idx_k[3]), "%s.layers.0.mlp.gate_up_proj.weight", tp);
            snprintf(idx_k[4], sizeof(idx_k[4]), "%s.layers.0.mlp.gate_proj.weight", tp);
            snprintf(idx_k[5], sizeof(idx_k[5]), "%s.embed_tokens.weight", tp);
            snprintf(idx_k[6], sizeof(idx_k[6]), "lm_head.weight");
            char visited[8][512];
            int n_vis = 0;
            for (int k = 0; k < 7; k++) {
                char shard_rel[512] = "";
                hf_json_get_str(idx_json, idx_k[k], shard_rel, sizeof(shard_rel), "");
                if (!shard_rel[0] || strstr(shard_rel, "..") != NULL ||
                    strchr(shard_rel, '/') != NULL || strchr(shard_rel, '\\') != NULL || strchr(shard_rel, ':') != NULL) continue;
                int dup = 0;
                for (int v = 0; v < n_vis; v++) if (!strcmp(visited[v], shard_rel)) { dup = 1; break; }
                if (dup) continue;
                if (n_vis < 8) snprintf(visited[n_vis++], 512, "%s", shard_rel);
                char shard_full[1024];
                snprintf(shard_full, sizeof(shard_full), "%s/%s", model_dir, shard_rel);
#ifndef _WIN32
                char *base_real = realpath(model_dir, NULL);
                char *shard_real = realpath(shard_full, NULL);
                if (base_real && shard_real) {
                    size_t base_len = strlen(base_real);
                    if (strncmp(shard_real, base_real, base_len) == 0 && shard_real[base_len] == '/') {
                        hf_inspect_single_st_hdr(shard_real, cfg, &saw_lm_head, &emb_off, emb_shard,
                                                 &head_off, head_shard, &saw_layer0, &saw_qbias);
                    }
                }
                free(base_real);
                free(shard_real);
#else
                hf_inspect_single_st_hdr(shard_full, cfg, &saw_lm_head, &emb_off, emb_shard,
                                         &head_off, head_shard, &saw_layer0, &saw_qbias);
#endif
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
            if (hf_fseek64(fe, emb_off) == 0 && hf_fseek64(fh, head_off) == 0) {
                if (fread(be, 1, 256, fe) == 256 && fread(bh, 1, 256, fh) == 256) ok_read = 1;
            }
            if (ok_read && memcmp(be, bh, 256) != 0) cfg->tie_word_embeddings = 0;
        }
        if (fe) fclose(fe);
        if (fh) fclose(fh);
    }
}

static size_t hf_sn_adv(size_t pos, size_t cap, int n) {
    if (n <= 0 || cap == 0 || pos >= cap) return (cap > 0) ? (cap - 1) : 0;
    size_t rem = cap - 1 - pos;
    return pos + (((size_t)n < rem) ? (size_t)n : rem);
}

static char *hf_synthesize_tkm_dsl(const HfModelConfig *cfg, int prefill_chunk_seq) {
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
    size_t pos = hf_sn_adv(0, cap, snprintf(dsl, cap,
        "# Auto-synthesized by Tokamak v7.2.0 (%s: %dL, H=%d, V=%d)\n"
        "input: tokens %d\n"
        "prng: pcg32\n"
        "%s%s%s\n"
        "flow:\n"
        "  embed: %s%s\n\n",
        cfg->model_type, cfg->num_hidden_layers, cfg->hidden_size, cfg->vocab_size,
        prefill_chunk_seq, quant_line, kv_line, lora_line, emb_spec, emb_scale_str));

    int loop_n = heterogeneous_layers ? cfg->num_hidden_layers : 1;
    for (int l = 0; l < loop_n; l++) {
        char gqa_extra[96] = "";
        size_t gx = 0;
        if (cfg->attn_softcap > 0.0f) {
            gx = hf_sn_adv(gx, sizeof(gqa_extra), snprintf(gqa_extra + gx, sizeof(gqa_extra) - gx, ", softcap=%.6g", cfg->attn_softcap));
        }
        int layer_win = cfg->sliding_window;
        if (cfg->is_gemma2 && (l % 2) != 0) layer_win = 0;
        if (layer_win > 0) {
            snprintf(gqa_extra + gx, sizeof(gqa_extra) - gx, ", window=%d", layer_win);
        }
        char hdr_line[64];
        if (heterogeneous_layers) snprintf(hdr_line, sizeof(hdr_line), "  layer_%d: {\n", l);
        else                      snprintf(hdr_line, sizeof(hdr_line), "  layer x %d: {\n", cfg->num_hidden_layers);
        if (cfg->num_experts > 1) {
            int moe_d = cfg->moe_intermediate_size > 0 ? cfg->moe_intermediate_size : cfg->intermediate_size;
            char moe_extra[128] = "";
            size_t mx = 0;
            if (cfg->shared_expert_intermediate_size > 0) {
                mx = hf_sn_adv(mx, sizeof(moe_extra), snprintf(moe_extra + mx, sizeof(moe_extra) - mx,
                               ", shared_interm=%d, shared_gate=%s",
                               cfg->shared_expert_intermediate_size,
                               cfg->has_shared_expert_gate ? "true" : "false"));
            }
            if (cfg->moe_host_offload) {
                snprintf(moe_extra + mx, sizeof(moe_extra) - mx, ", offload=host");
            }
            pos = hf_sn_adv(pos, cap, snprintf(dsl + pos, cap - pos,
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
                "      branch: RMSNorm(%.8g) -> MoE(experts=%d, top_k=%d, interm=%d, norm_topk=%s%s)\n"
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
                cfg->num_experts, cfg->num_experts_per_tok > 0 ? cfg->num_experts_per_tok : 2,
                moe_d, cfg->norm_topk_prob ? "true" : "false", moe_extra));
        } else {
            pos = hf_sn_adv(pos, cap, snprintf(dsl + pos, cap - pos,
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
                cfg->hidden_size, mlp_b));
        }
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

static void hf_add_map_pair(HfWeightMap *m, size_t *arena_off, size_t arena_cap,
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

static HfWeightMap hf_build_weight_map(const HfModelConfig *cfg) {
    HfWeightMap m;
    memset(&m, 0, sizeof(m));
    size_t per_layer = 28 + (size_t)(cfg->num_experts > 1 ? cfg->num_experts * 3 : 0);
    size_t max_entries = (size_t)cfg->num_hidden_layers * per_layer + 8;
    size_t arena_cap   = max_entries * 180;
    m.entries   = (TkmSafetensorMapEntry*)calloc(max_entries, sizeof(TkmSafetensorMapEntry));
    m.str_arena = (char*)malloc(arena_cap);
    size_t off  = 0;

    uint32_t norm_flag = cfg->is_gemma2 ? TKM_ST_ADD_ONE : TKM_ST_NONE;
    int q_dim  = cfg->num_attention_heads * cfg->head_dim;
    int kv_dim = cfg->num_key_value_heads * cfg->head_dim;
    int heterogeneous = (cfg->is_gemma2 && cfg->sliding_window > 0);

    const char *tp = cfg->text_prefix[0] ? cfg->text_prefix : "model";
    char hf[256], tk[160], lpfx[32];
    snprintf(hf, sizeof(hf), "%s.embed_tokens.weight", tp);
    hf_add_map_pair(&m, &off, arena_cap, hf, "embed.weight", TKM_ST_NONE);
    snprintf(hf, sizeof(hf), "%s.norm.weight", tp);
    hf_add_map_pair(&m, &off, arena_cap, hf, "norm.weight", norm_flag);
    if (!cfg->tie_word_embeddings) {
        hf_add_map_pair(&m, &off, arena_cap, "lm_head.weight", "head.weight", TKM_ST_TRANSPOSE_2D);
    }

    for (int i = 0; i < cfg->num_hidden_layers; i++) {
        if (heterogeneous) snprintf(lpfx, sizeof(lpfx), "layer_%d", i);
        else               snprintf(lpfx, sizeof(lpfx), "layer.%d", i);

        snprintf(hf, sizeof(hf), "%s.layers.%d.input_layernorm.weight", tp, i);
        snprintf(tk, sizeof(tk), "%s.attn.branch.weight", lpfx);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, norm_flag);

        if (cfg->has_qkv_proj) {
            snprintf(hf, sizeof(hf), "%s.layers.%d.self_attn.qkv_proj.weight[0:%d]", tp, i, q_dim);
            snprintf(tk, sizeof(tk), "%s.attn.branch.q.weight", lpfx);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D | TKM_ST_PERMUTE_ROPE_SPLIT_HALF);

            snprintf(hf, sizeof(hf), "%s.layers.%d.self_attn.qkv_proj.weight[%d:%d]", tp, i, q_dim, q_dim + kv_dim);
            snprintf(tk, sizeof(tk), "%s.attn.branch.k.weight", lpfx);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D | TKM_ST_PERMUTE_ROPE_SPLIT_HALF);

            snprintf(hf, sizeof(hf), "%s.layers.%d.self_attn.qkv_proj.weight[%d:%d]", tp, i, q_dim + kv_dim, q_dim + 2 * kv_dim);
            snprintf(tk, sizeof(tk), "%s.attn.branch.v.weight", lpfx);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        } else {
            snprintf(hf, sizeof(hf), "%s.layers.%d.self_attn.q_proj.weight", tp, i);
            snprintf(tk, sizeof(tk), "%s.attn.branch.q.weight", lpfx);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D | TKM_ST_PERMUTE_ROPE_SPLIT_HALF);

            snprintf(hf, sizeof(hf), "%s.layers.%d.self_attn.k_proj.weight", tp, i);
            snprintf(tk, sizeof(tk), "%s.attn.branch.k.weight", lpfx);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D | TKM_ST_PERMUTE_ROPE_SPLIT_HALF);

            snprintf(hf, sizeof(hf), "%s.layers.%d.self_attn.v_proj.weight", tp, i);
            snprintf(tk, sizeof(tk), "%s.attn.branch.v.weight", lpfx);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        }

        if (cfg->has_qk_norm) {
            snprintf(hf, sizeof(hf), "%s.layers.%d.self_attn.q_norm.weight", tp, i);
            snprintf(tk, sizeof(tk), "%s.attn.branch.q.qknorm.weight", lpfx);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_PERMUTE_ROPE_SPLIT_HALF | TKM_ST_TILE_HEADS);

            snprintf(hf, sizeof(hf), "%s.layers.%d.self_attn.k_norm.weight", tp, i);
            snprintf(tk, sizeof(tk), "%s.attn.branch.k.qknorm.weight", lpfx);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_PERMUTE_ROPE_SPLIT_HALF | TKM_ST_TILE_HEADS);
        }

        if (cfg->qkv_bias) {
            snprintf(hf, sizeof(hf), "%s.layers.%d.self_attn.q_proj.bias", tp, i);
            snprintf(tk, sizeof(tk), "%s.attn.branch.q.bias", lpfx);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_PERMUTE_ROPE_SPLIT_HALF);

            snprintf(hf, sizeof(hf), "%s.layers.%d.self_attn.k_proj.bias", tp, i);
            snprintf(tk, sizeof(tk), "%s.attn.branch.k.bias", lpfx);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_PERMUTE_ROPE_SPLIT_HALF);

            snprintf(hf, sizeof(hf), "%s.layers.%d.self_attn.v_proj.bias", tp, i);
            snprintf(tk, sizeof(tk), "%s.attn.branch.v.bias", lpfx);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);
        }

        snprintf(hf, sizeof(hf), "%s.layers.%d.self_attn.o_proj.weight", tp, i);
        snprintf(tk, sizeof(tk), "%s.attn.branch.fc.weight", lpfx);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);

        if (cfg->o_bias) {
            snprintf(hf, sizeof(hf), "%s.layers.%d.self_attn.o_proj.bias", tp, i);
            snprintf(tk, sizeof(tk), "%s.attn.branch.fc.bias", lpfx);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);
        }

        snprintf(hf, sizeof(hf), cfg->has_pre_ffn_norm
                 ? "%s.layers.%d.pre_feedforward_layernorm.weight"
                 : "%s.layers.%d.post_attention_layernorm.weight", tp, i);
        snprintf(tk, sizeof(tk), "%s.ffn.branch.weight", lpfx);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, norm_flag);

        if (cfg->num_experts > 1) {
            const char *mpfx = cfg->is_mixtral_moe ? "block_sparse_moe" : "mlp";
            snprintf(hf, sizeof(hf), "%s.layers.%d.%s.gate.weight", tp, i, mpfx);
            snprintf(tk, sizeof(tk), "%s.ffn.branch.router.weight", lpfx);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);

            for (int e = 0; e < cfg->num_experts; e++) {
                snprintf(hf, sizeof(hf), cfg->is_mixtral_moe
                         ? "%s.layers.%d.block_sparse_moe.experts.%d.w1.weight"
                         : "%s.layers.%d.mlp.experts.%d.gate_proj.weight", tp, i, e);
                snprintf(tk, sizeof(tk), "%s.ffn.branch.experts.%d.gate.weight", lpfx, e);
                hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);

                snprintf(hf, sizeof(hf), cfg->is_mixtral_moe
                         ? "%s.layers.%d.block_sparse_moe.experts.%d.w3.weight"
                         : "%s.layers.%d.mlp.experts.%d.up_proj.weight", tp, i, e);
                snprintf(tk, sizeof(tk), "%s.ffn.branch.experts.%d.up.weight", lpfx, e);
                hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);

                snprintf(hf, sizeof(hf), cfg->is_mixtral_moe
                         ? "%s.layers.%d.block_sparse_moe.experts.%d.w2.weight"
                         : "%s.layers.%d.mlp.experts.%d.down_proj.weight", tp, i, e);
                snprintf(tk, sizeof(tk), "%s.ffn.branch.experts.%d.down.weight", lpfx, e);
                hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
            }
            if (cfg->shared_expert_intermediate_size > 0) {
                const char *spfx = cfg->has_shared_expert_gate ? "shared_expert" : "shared_experts";
                snprintf(hf, sizeof(hf), "%s.layers.%d.mlp.%s.gate_proj.weight", tp, i, spfx);
                snprintf(tk, sizeof(tk), "%s.ffn.branch.shared_expert.gate.weight", lpfx);
                hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);

                snprintf(hf, sizeof(hf), "%s.layers.%d.mlp.%s.up_proj.weight", tp, i, spfx);
                snprintf(tk, sizeof(tk), "%s.ffn.branch.shared_expert.up.weight", lpfx);
                hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);

                snprintf(hf, sizeof(hf), "%s.layers.%d.mlp.%s.down_proj.weight", tp, i, spfx);
                snprintf(tk, sizeof(tk), "%s.ffn.branch.shared_expert.down.weight", lpfx);
                hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);

                if (cfg->has_shared_expert_gate) {
                    snprintf(hf, sizeof(hf), "%s.layers.%d.mlp.shared_expert_gate.weight", tp, i);
                    snprintf(tk, sizeof(tk), "%s.ffn.branch.shared_expert_gate.weight", lpfx);
                    hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);
                }
            }
        } else {
            if (cfg->has_gate_up_proj) {
                snprintf(hf, sizeof(hf), "%s.layers.%d.mlp.gate_up_proj.weight[0:%d]", tp, i, cfg->intermediate_size);
                snprintf(tk, sizeof(tk), "%s.ffn.branch.gate.weight", lpfx);
                hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);

                snprintf(hf, sizeof(hf), "%s.layers.%d.mlp.gate_up_proj.weight[%d:%d]", tp, i, cfg->intermediate_size, 2 * cfg->intermediate_size);
                snprintf(tk, sizeof(tk), "%s.ffn.branch.up.weight", lpfx);
                hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
            } else {
                snprintf(hf, sizeof(hf), "%s.layers.%d.mlp.gate_proj.weight", tp, i);
                snprintf(tk, sizeof(tk), "%s.ffn.branch.gate.weight", lpfx);
                hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);

                snprintf(hf, sizeof(hf), "%s.layers.%d.mlp.up_proj.weight", tp, i);
                snprintf(tk, sizeof(tk), "%s.ffn.branch.up.weight", lpfx);
                hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
            }

            snprintf(hf, sizeof(hf), "%s.layers.%d.mlp.down_proj.weight", tp, i);
            snprintf(tk, sizeof(tk), "%s.ffn.branch.fc.weight", lpfx);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);

            if (cfg->mlp_bias) {
                snprintf(hf, sizeof(hf), "%s.layers.%d.mlp.gate_proj.bias", tp, i);
                snprintf(tk, sizeof(tk), "%s.ffn.branch.gate.bias", lpfx);
                hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

                snprintf(hf, sizeof(hf), "%s.layers.%d.mlp.up_proj.bias", tp, i);
                snprintf(tk, sizeof(tk), "%s.ffn.branch.up.bias", lpfx);
                hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

                snprintf(hf, sizeof(hf), "%s.layers.%d.mlp.down_proj.bias", tp, i);
                snprintf(tk, sizeof(tk), "%s.ffn.branch.fc.bias", lpfx);
                hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);
            }
        }
    }
    return m;
}

static void hf_free_weight_map(HfWeightMap *m) {
    free(m->entries);
    free(m->str_arena);
    memset(m, 0, sizeof(*m));
}

static int hf_is_stop_token(const HfModelConfig *cfg, int32_t tok_id) {
    for (int i = 0; i < cfg->num_eos_ids; i++) {
        if (cfg->eos_ids[i] == tok_id) return 1;
    }
    return 0;
}

static void hf_apply_quant_flags(HfModelConfig *mcfg, const char *quant_cli,
                                 const char *emb_quant_cli, const char *kv_quant_cli,
                                 int group_override) {
    if (quant_cli) {
        if (!strcmp(quant_cli, "w4a16") || !strcmp(quant_cli, "int4")) {
            mcfg->quant_mode = TKM_QUANT_W4A16;
            if (!mcfg->quant_method[0]) snprintf(mcfg->quant_method, sizeof(mcfg->quant_method), "w4a16");
        } else if (!strcmp(quant_cli, "w8a16") || !strcmp(quant_cli, "int8")) {
            mcfg->quant_mode = TKM_QUANT_W8A16;
            snprintf(mcfg->quant_method, sizeof(mcfg->quant_method), "w8a16");
        } else if (!strcmp(quant_cli, "fp16") || !strcmp(quant_cli, "none")) {
            mcfg->quant_mode = TKM_QUANT_NONE;
        }
    }
    if (emb_quant_cli) {
        if (!strcmp(emb_quant_cli, "w4a16") || !strcmp(emb_quant_cli, "int4")) mcfg->emb_quant_mode = TKM_QUANT_W4A16;
        else if (!strcmp(emb_quant_cli, "w8a16") || !strcmp(emb_quant_cli, "int8")) mcfg->emb_quant_mode = TKM_QUANT_W8A16;
        else mcfg->emb_quant_mode = TKM_QUANT_NONE;
    }
    if (kv_quant_cli) {
        if (!strcmp(kv_quant_cli, "int8") || !strcmp(kv_quant_cli, "q8")) mcfg->kv_quant_mode = TKM_KV_INT8;
        else if (!strcmp(kv_quant_cli, "int4") || !strcmp(kv_quant_cli, "q4")) mcfg->kv_quant_mode = TKM_KV_INT4;
        else mcfg->kv_quant_mode = TKM_KV_FP16;
    }
    if (group_override > 0) {
        mcfg->quant_group_size = group_override;
    } else if (mcfg->quant_mode == TKM_QUANT_W4A16 || mcfg->quant_mode == TKM_QUANT_W8A16 ||
               mcfg->emb_quant_mode == TKM_QUANT_W4A16 || mcfg->emb_quant_mode == TKM_QUANT_W8A16) {
        int gs = (mcfg->quant_group_size > 0) ? mcfg->quant_group_size : 128;
        while (gs > 8 && ((mcfg->hidden_size % gs) != 0 || (mcfg->intermediate_size % gs) != 0 ||
                          (mcfg->num_attention_heads * mcfg->head_dim) % gs != 0)) {
            gs /= 2;
        }
        mcfg->quant_group_size = gs;
    }
}

static void hf_resolve_lora_paths(const char *lora_path, HfModelConfig *mcfg,
                                  char *lora_weights_file, size_t wf_cap) {
    char lora_cfg_file[1024] = "";
    lora_weights_file[0] = '\0';
    if (!lora_path || !lora_path[0]) return;
    size_t lp_len = strlen(lora_path);
    if (lp_len >= 12 && !strcmp(lora_path + lp_len - 12, ".safetensors")) {
        snprintf(lora_weights_file, wf_cap, "%s", lora_path);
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
        snprintf(lora_weights_file, wf_cap, "%s/adapter_model.safetensors", lora_path);
        snprintf(lora_cfg_file, sizeof(lora_cfg_file), "%s/adapter_config.json", lora_path);
    }
    char *ac_json = hf_read_whole_text(lora_cfg_file, NULL);
    if (ac_json) {
        mcfg->lora_r     = hf_json_get_int(ac_json, "r", 16);
        mcfg->lora_alpha = hf_json_get_float(ac_json, "lora_alpha", 32.0f);
        free(ac_json);
    }
    if (mcfg->lora_r <= 0) mcfg->lora_r = 16;
}

static void hf_register_stop_tokens(const TkmTokenizer *tok, HfModelConfig *mcfg) {
    static const char *extra_stops[] = {
        "<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<|endoftext|>", "<end_of_utterance>", "</s>", NULL
    };
    for (int i = 0; extra_stops[i]; i++) {
        hf_add_eos_id(mcfg, tkm_tokenizer_token_to_id(tok, extra_stops[i]));
    }
    hf_add_eos_id(mcfg, tkm_tokenizer_eos_id(tok));
}

static int hf_is_gguf_path(const char *path) {
    if (!path || !path[0]) return 0;
    size_t len = strlen(path);
    if (len >= 5) {
        const char *ext = path + len - 5;
        if ((ext[0] == '.') &&
            (ext[1] == 'g' || ext[1] == 'G') &&
            (ext[2] == 'g' || ext[2] == 'G') &&
            (ext[3] == 'u' || ext[3] == 'U') &&
            (ext[4] == 'f' || ext[4] == 'F')) {
            return 1;
        }
    }
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    char hdr[4] = {0};
    int ok = (fread(hdr, 1, 4, f) == 4 && memcmp(hdr, "GGUF", 4) == 0);
    fclose(f);
    return ok;
}

static TkmTokenizer *hf_load_tokenizer_auto(const char *model_path) {
    if (!model_path) return NULL;
    if (hf_is_gguf_path(model_path)) return tkm_tokenizer_load_gguf(model_path);
    char tok_path[512];
    snprintf(tok_path, sizeof(tok_path), "%s/tokenizer.json", model_path);
    return tkm_tokenizer_load(tok_path);
}

static int hf_parse_gguf_config(const char *gguf_path, HfModelConfig *cfg) {
    if (!gguf_path || !cfg) return 0;
    TkmGgufFile *gf = tkm_gguf_open(gguf_path);
    if (!gf) return 0;
    memset(cfg, 0, sizeof(*cfg));
    cfg->bos_id = -1;
    cfg->rms_norm_eps = 1e-6f;
    cfg->rope_theta = 10000.0f;
    cfg->rope_scale = 1.0f;

    char arch[64] = "llama";
    tkm_gguf_get_str(gf, "general.architecture", arch, sizeof(arch));
    snprintf(cfg->model_type, sizeof(cfg->model_type), "%s", arch);

    char k[128];
    int64_t iv = 0;
    float fv = 0.0f;

    snprintf(k, sizeof(k), "%s.embedding_length", arch);
    if (tkm_gguf_get_i64(gf, k, &iv)) cfg->hidden_size = (int)iv;
    snprintf(k, sizeof(k), "%s.feed_forward_length", arch);
    if (tkm_gguf_get_i64(gf, k, &iv)) cfg->intermediate_size = (int)iv;
    snprintf(k, sizeof(k), "%s.block_count", arch);
    if (tkm_gguf_get_i64(gf, k, &iv)) cfg->num_hidden_layers = (int)iv;
    snprintf(k, sizeof(k), "%s.attention.head_count", arch);
    if (tkm_gguf_get_i64(gf, k, &iv)) cfg->num_attention_heads = (int)iv;
    snprintf(k, sizeof(k), "%s.attention.head_count_kv", arch);
    if (tkm_gguf_get_i64(gf, k, &iv)) cfg->num_key_value_heads = (int)iv;
    else cfg->num_key_value_heads = cfg->num_attention_heads;

    snprintf(k, sizeof(k), "%s.attention.key_length", arch);
    if (tkm_gguf_get_i64(gf, k, &iv) && iv > 0) cfg->head_dim = (int)iv;
    else if (cfg->num_attention_heads > 0) cfg->head_dim = cfg->hidden_size / cfg->num_attention_heads;

    snprintf(k, sizeof(k), "%s.attention.layer_norm_rms_epsilon", arch);
    if (tkm_gguf_get_f32(gf, k, &fv) && fv > 0.0f) cfg->rms_norm_eps = fv;
    snprintf(k, sizeof(k), "%s.rope.freq_base", arch);
    if (tkm_gguf_get_f32(gf, k, &fv) && fv > 0.0f) cfg->rope_theta = fv;
    snprintf(k, sizeof(k), "%s.rope.scaling.factor", arch);
    if (tkm_gguf_get_f32(gf, k, &fv) && fv > 1.0f) {
        cfg->rope_scale = fv;
        cfg->rope_low_freq_factor = 1.0f;
        cfg->rope_high_freq_factor = 4.0f;
        cfg->rope_orig_ctx = 8192.0f;
    }

    snprintf(k, sizeof(k), "%s.expert_count", arch);
    if (tkm_gguf_get_i64(gf, k, &iv) && iv > 1) cfg->num_experts = (int)iv;
    snprintf(k, sizeof(k), "%s.expert_used_count", arch);
    if (tkm_gguf_get_i64(gf, k, &iv) && iv > 0) cfg->num_experts_per_tok = (int)iv;
    snprintf(k, sizeof(k), "%s.expert_feed_forward_length", arch);
    if (tkm_gguf_get_i64(gf, k, &iv) && iv > 0) cfg->moe_intermediate_size = (int)iv;
    snprintf(k, sizeof(k), "%s.expert_shared_feed_forward_length", arch);
    if (tkm_gguf_get_i64(gf, k, &iv) && iv > 0) cfg->shared_expert_intermediate_size = (int)iv;
    if (cfg->shared_expert_intermediate_size <= 0) {
        snprintf(k, sizeof(k), "%s.expert_shared_count", arch);
        if (tkm_gguf_get_i64(gf, k, &iv) && iv > 0 && cfg->moe_intermediate_size > 0) {
            cfg->shared_expert_intermediate_size = (int)iv * cfg->moe_intermediate_size;
        }
    }
    if (tkm_gguf_has_tensor(gf, "blk.0.ffn_gate_inp_shexp.weight")) cfg->has_shared_expert_gate = 1;
    cfg->norm_topk_prob = 1;

    size_t tok_n = tkm_gguf_get_arr_len(gf, "tokenizer.ggml.tokens");
    if (tok_n > 0) cfg->vocab_size = (int)tok_n;
    int64_t tne[4] = {0}; int tnd = 0, tgt = 0;
    if (tkm_gguf_tensor_info(gf, "token_embd.weight", tne, &tnd, &tgt) && tne[1] > 0) {
        if ((int)tne[1] > cfg->vocab_size || cfg->vocab_size <= 0) cfg->vocab_size = (int)tne[1];
    }
    if (tkm_gguf_get_i64(gf, "tokenizer.ggml.bos_token_id", &iv)) cfg->bos_id = (int32_t)iv;
    if (tkm_gguf_get_i64(gf, "tokenizer.ggml.eos_token_id", &iv)) {
        cfg->eos_ids[0] = (int32_t)iv;
        cfg->num_eos_ids = 1;
    }

    cfg->tie_word_embeddings = tkm_gguf_has_tensor(gf, "output.weight") ? 0 : 1;
    cfg->qkv_bias = tkm_gguf_has_tensor(gf, "blk.0.attn_q.bias") ? 1 : 0;
    cfg->o_bias   = tkm_gguf_has_tensor(gf, "blk.0.attn_output.bias") ? 1 : 0;
    cfg->has_qk_norm = tkm_gguf_has_tensor(gf, "blk.0.attn_q_norm.weight") ? 1 : 0;

    if (tkm_gguf_tensor_info(gf, "blk.0.attn_q.weight", tne, &tnd, &tgt)) {
        if (tgt == 2) { cfg->quant_mode = TKM_QUANT_W4A16; cfg->quant_group_size = 32; }
        else if (tgt == 8) { cfg->quant_mode = TKM_QUANT_W8A16; cfg->quant_group_size = 32; }
        else if (tgt == 12 || tgt == 13 || tgt == 14) { cfg->quant_mode = TKM_QUANT_W4A16; cfg->quant_group_size = 128; }
    }

    tkm_gguf_close(gf);
    return (cfg->hidden_size > 0 && cfg->num_hidden_layers > 0 && cfg->vocab_size > 0);
}

static HfWeightMap hf_build_gguf_weight_map(const HfModelConfig *cfg) {
    HfWeightMap m;
    memset(&m, 0, sizeof(m));
    size_t per_layer = 28 + (size_t)cfg->num_experts * 3u;
    size_t max_entries = 8 + (size_t)cfg->num_hidden_layers * per_layer;
    size_t arena_cap = max_entries * 144u;
    m.entries   = (TkmSafetensorMapEntry*)calloc(max_entries, sizeof(TkmSafetensorMapEntry));
    m.str_arena = (char*)malloc(arena_cap);
    if (!m.entries || !m.str_arena) { free(m.entries); free(m.str_arena); memset(&m, 0, sizeof(m)); return m; }
    size_t aoff = 0;
    char hf[160], tk[160];

    /* In GGUF, llama/mistral use interleaved RoPE; NeoX-style (qwen2/qwen3/gemma2/phi3/etc.) use split-half RoPE */
    int is_interleaved_gguf = (!strcmp(cfg->model_type, "llama") || !strcmp(cfg->model_type, "mistral"));
    uint32_t rope_flag = is_interleaved_gguf ? TKM_ST_NONE : TKM_ST_PERMUTE_ROPE_SPLIT_HALF;
    uint32_t norm_flag = cfg->is_gemma2 ? TKM_ST_ADD_ONE : TKM_ST_NONE;

    hf_add_map_pair(&m, &aoff, arena_cap, "token_embd.weight", "embed.weight", TKM_ST_NONE);
    hf_add_map_pair(&m, &aoff, arena_cap, "output_norm.weight", "norm.weight", norm_flag);
    if (!cfg->tie_word_embeddings) {
        hf_add_map_pair(&m, &aoff, arena_cap, "output.weight", "head.weight", TKM_ST_TRANSPOSE_2D);
    }

    for (int l = 0; l < cfg->num_hidden_layers; l++) {
        char lp[48];
        if (cfg->is_gemma2 && cfg->sliding_window > 0) snprintf(lp, sizeof(lp), "layer_%d", l);
        else snprintf(lp, sizeof(lp), "layer.%d", l);

        snprintf(hf, sizeof(hf), "blk.%d.attn_norm.weight", l);
        snprintf(tk, sizeof(tk), "%s.attn.branch.weight", lp);
        hf_add_map_pair(&m, &aoff, arena_cap, hf, tk, norm_flag);

        snprintf(hf, sizeof(hf), "blk.%d.attn_q.weight", l);
        snprintf(tk, sizeof(tk), "%s.attn.branch.q.weight", lp);
        hf_add_map_pair(&m, &aoff, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D | rope_flag);

        snprintf(hf, sizeof(hf), "blk.%d.attn_k.weight", l);
        snprintf(tk, sizeof(tk), "%s.attn.branch.k.weight", lp);
        hf_add_map_pair(&m, &aoff, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D | rope_flag);

        snprintf(hf, sizeof(hf), "blk.%d.attn_v.weight", l);
        snprintf(tk, sizeof(tk), "%s.attn.branch.v.weight", lp);
        hf_add_map_pair(&m, &aoff, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);

        if (cfg->qkv_bias) {
            snprintf(hf, sizeof(hf), "blk.%d.attn_q.bias", l);
            snprintf(tk, sizeof(tk), "%s.attn.branch.q.bias", lp);
            hf_add_map_pair(&m, &aoff, arena_cap, hf, tk, rope_flag);
            snprintf(hf, sizeof(hf), "blk.%d.attn_k.bias", l);
            snprintf(tk, sizeof(tk), "%s.attn.branch.k.bias", lp);
            hf_add_map_pair(&m, &aoff, arena_cap, hf, tk, rope_flag);
            snprintf(hf, sizeof(hf), "blk.%d.attn_v.bias", l);
            snprintf(tk, sizeof(tk), "%s.attn.branch.v.bias", lp);
            hf_add_map_pair(&m, &aoff, arena_cap, hf, tk, TKM_ST_NONE);
        }
        if (cfg->has_qk_norm) {
            snprintf(hf, sizeof(hf), "blk.%d.attn_q_norm.weight", l);
            snprintf(tk, sizeof(tk), "%s.attn.branch.q.qknorm.weight", lp);
            hf_add_map_pair(&m, &aoff, arena_cap, hf, tk, TKM_ST_TILE_HEADS | rope_flag);
            snprintf(hf, sizeof(hf), "blk.%d.attn_k_norm.weight", l);
            snprintf(tk, sizeof(tk), "%s.attn.branch.k.qknorm.weight", lp);
            hf_add_map_pair(&m, &aoff, arena_cap, hf, tk, TKM_ST_TILE_HEADS | rope_flag);
        }
        snprintf(hf, sizeof(hf), "blk.%d.attn_output.weight", l);
        snprintf(tk, sizeof(tk), "%s.attn.branch.fc.weight", lp);
        hf_add_map_pair(&m, &aoff, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        if (cfg->o_bias) {
            snprintf(hf, sizeof(hf), "blk.%d.attn_output.bias", l);
            snprintf(tk, sizeof(tk), "%s.attn.branch.fc.bias", lp);
            hf_add_map_pair(&m, &aoff, arena_cap, hf, tk, TKM_ST_NONE);
        }

        snprintf(hf, sizeof(hf), "blk.%d.ffn_norm.weight", l);
        snprintf(tk, sizeof(tk), "%s.ffn.branch.weight", lp);
        hf_add_map_pair(&m, &aoff, arena_cap, hf, tk, norm_flag);

        if (cfg->num_experts > 1) {
            snprintf(hf, sizeof(hf), "blk.%d.ffn_gate_inp.weight", l);
            snprintf(tk, sizeof(tk), "%s.ffn.branch.router.weight", lp);
            hf_add_map_pair(&m, &aoff, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);

            snprintf(hf, sizeof(hf), "blk.%d.ffn_gate_exps.weight", l);
            snprintf(tk, sizeof(tk), "%s.ffn.branch.gate_exps.weight", lp);
            hf_add_map_pair(&m, &aoff, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);

            snprintf(hf, sizeof(hf), "blk.%d.ffn_up_exps.weight", l);
            snprintf(tk, sizeof(tk), "%s.ffn.branch.up_exps.weight", lp);
            hf_add_map_pair(&m, &aoff, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);

            snprintf(hf, sizeof(hf), "blk.%d.ffn_down_exps.weight", l);
            snprintf(tk, sizeof(tk), "%s.ffn.branch.down_exps.weight", lp);
            hf_add_map_pair(&m, &aoff, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);

            for (int e = 0; e < cfg->num_experts; e++) {
                snprintf(hf, sizeof(hf), "blk.%d.ffn_gate.%d.weight", l, e);
                snprintf(tk, sizeof(tk), "%s.ffn.branch.experts.%d.gate.weight", lp, e);
                hf_add_map_pair(&m, &aoff, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
                snprintf(hf, sizeof(hf), "blk.%d.ffn_up.%d.weight", l, e);
                snprintf(tk, sizeof(tk), "%s.ffn.branch.experts.%d.up.weight", lp, e);
                hf_add_map_pair(&m, &aoff, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
                snprintf(hf, sizeof(hf), "blk.%d.ffn_down.%d.weight", l, e);
                snprintf(tk, sizeof(tk), "%s.ffn.branch.experts.%d.down.weight", lp, e);
                hf_add_map_pair(&m, &aoff, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
            }
            if (cfg->shared_expert_intermediate_size > 0) {
                snprintf(hf, sizeof(hf), "blk.%d.ffn_gate_shexp.weight", l);
                snprintf(tk, sizeof(tk), "%s.ffn.branch.gate_shexp.weight", lp);
                hf_add_map_pair(&m, &aoff, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
                snprintf(hf, sizeof(hf), "blk.%d.ffn_up_shexp.weight", l);
                snprintf(tk, sizeof(tk), "%s.ffn.branch.up_shexp.weight", lp);
                hf_add_map_pair(&m, &aoff, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
                snprintf(hf, sizeof(hf), "blk.%d.ffn_down_shexp.weight", l);
                snprintf(tk, sizeof(tk), "%s.ffn.branch.down_shexp.weight", lp);
                hf_add_map_pair(&m, &aoff, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
                if (cfg->has_shared_expert_gate) {
                    snprintf(hf, sizeof(hf), "blk.%d.ffn_gate_inp_shexp.weight", l);
                    snprintf(tk, sizeof(tk), "%s.ffn.branch.gate_inp_shexp.weight", lp);
                    hf_add_map_pair(&m, &aoff, arena_cap, hf, tk, TKM_ST_NONE);
                }
            }
        } else {
            snprintf(hf, sizeof(hf), "blk.%d.ffn_gate.weight", l);
            snprintf(tk, sizeof(tk), "%s.ffn.branch.gate.weight", lp);
            hf_add_map_pair(&m, &aoff, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
            snprintf(hf, sizeof(hf), "blk.%d.ffn_up.weight", l);
            snprintf(tk, sizeof(tk), "%s.ffn.branch.up.weight", lp);
            hf_add_map_pair(&m, &aoff, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
            snprintf(hf, sizeof(hf), "blk.%d.ffn_down.weight", l);
            snprintf(tk, sizeof(tk), "%s.ffn.branch.fc.weight", lp);
            hf_add_map_pair(&m, &aoff, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        }
    }
    return m;
}

static TkmRuntime *hf_compile_and_load_runtime(
    const char *model_dir, const HfModelConfig *mcfg, int chunk_seq, int max_seq,
    const char *lora_weights_file, const char *emit_tkm_path) {
    char *dsl = hf_synthesize_tkm_dsl(mcfg, chunk_seq);
    if (!dsl) return NULL;
    if (emit_tkm_path && emit_tkm_path[0]) {
        FILE *ef = fopen(emit_tkm_path, "wb");
        if (ef) {
            fwrite(dsl, 1, strlen(dsl), ef);
            fclose(ef);
            printf("  Emitted DSL: %s\n", emit_tkm_path);
        }
    }
    TkmGraph *g = (TkmGraph*)calloc(1, sizeof(TkmGraph));
    if (!g) { free(dsl); return NULL; }
    tkm_parse_dsl(g, dsl, 1);
    tkm_optimize_and_bind(g);
    tkm_plan_memory_ex(g, 0);
    char *cuda_src = tkm_codegen_cuda_string(g);
    TkmRuntime *rt = tkm_runtime_ignite_inference(g, cuda_src);
    free(cuda_src);
    tkm_graph_free(g);
    free(g);
    free(dsl);
    if (!rt) return NULL;

    int is_gguf = hf_is_gguf_path(model_dir);
    HfWeightMap wmap = is_gguf ? hf_build_gguf_weight_map(mcfg) : hf_build_weight_map(mcfg);
    int st_ok = is_gguf
        ? tkm_load_gguf(rt, model_dir, wmap.entries, wmap.count)
        : tkm_load_safetensors(rt, model_dir, wmap.entries, wmap.count);
    if (st_ok && lora_weights_file && lora_weights_file[0]) {
        st_ok = tkm_load_lora_safetensors(rt, lora_weights_file, wmap.entries, wmap.count);
    }
    hf_free_weight_map(&wmap);
    if (!st_ok || !tkm_runtime_enable_kv_cache_ex(rt, max_seq, mcfg->kv_quant_mode)) {
        tkm_runtime_free(rt);
        return NULL;
    }
    return rt;
}

#endif /* TKM_HF_COMMON_H */
