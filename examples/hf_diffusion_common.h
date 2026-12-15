// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32
// Shared Pure-C HuggingFace Diffusers Pipeline Synthesizer, Weight Mapper & Latent Image Generator
// Supports: CLIPTextModel + UNet2DConditionModel (SD 1.5 / Tiny-SD / SD 2.1) / DiT + AutoencoderKL VAE

#ifndef TKM_HF_DIFFUSION_COMMON_H
#define TKM_HF_DIFFUSION_COMMON_H

#include <stdarg.h>
#include "hf_common.h"
#include "tkm_image.h"

typedef struct {
    /* CLIP Text Encoder */
    int   has_text_encoder;
    int   text_vocab_size;
    int   text_hidden_size;
    int   text_interm_size;
    int   text_layers;
    int   text_heads;
    int   text_max_pos;
    int   text_quick_gelu;
    int32_t bos_token_id;
    int32_t eos_token_id;
    int32_t pad_token_id;

    /* Denoiser (UNet2DConditionModel or DiTTransformer2DModel) */
    int   is_dit;
    int   in_channels;
    int   out_channels;
    int   sample_size;          /* Default latent spatial H=W (e.g. 64 for 512x512) */
    int   num_blocks;           /* 3 (Tiny-SD) or 4 (SD 1.5 / SD 2.1) */
    int   block_out_ch[6];
    int   down_has_attn[6];
    int   up_has_attn[6];
    int   mid_has_attn;
    int   layers_per_block;
    int   transformer_layers_per_block[6];
    int   attn_head_spec[6];    /* <= 32: num_heads; > 32: head_dim */
    int   norm_groups;
    float norm_eps;
    int   cross_attn_dim;
    int   flip_sin_to_cos;

    /* DiT-specific */
    int   dit_patch_size;
    int   dit_layers;
    int   dit_heads;
    int   dit_head_dim;

    /* AutoencoderKL VAE Decoder */
    int   has_vae;
    int   vae_latent_ch;
    int   vae_out_ch;
    int   vae_num_blocks;
    int   vae_block_ch[6];
    int   vae_layers_per_block;
    int   vae_norm_groups;
    float vae_norm_eps;
    float vae_scaling_factor;
    float vae_shift_factor;
    int   vae_has_post_quant_conv;

    /* Scheduler defaults from scheduler/scheduler_config.json */
    TkmDiffusionPredType pred_type;
    float beta_start;
    float beta_end;
    int   scaled_linear_betas;
    int   num_train_timesteps;

    /* Runtime precision */
    TkmQuantType quant_mode;
    int          quant_group_size;
} HfDiffusionConfig;

typedef struct {
    uint64_t *v_hashes;
    char    **v_keys;
    int32_t  *v_ids;
    size_t    v_cap;
    uint64_t *m_hashes;
    char    **m_pairs;
    int32_t  *m_ranks;
    size_t    m_cap;
    char     *arena;
    int       lowercase;
} HfClipBpe;

#define HF_DIFF_MIN_IMAGE_DIM 64
#define HF_DIFF_MAX_IMAGE_DIM 2048

typedef struct {
    char               pipeline_dir[512];
    char               lora_path[512];
    int                low_vram;
    int                img_h;
    int                img_w;
    int                denoise_h;
    int                denoise_w;
    int                vae_h;
    int                vae_w;
    HfDiffusionConfig  cfg;
    TkmTokenizer      *tok;
    HfClipBpe         *clip_bpe;
    TkmRuntime        *txt_rt;
    TkmRuntime        *denoise_rt; /* Compiled for B=2 (CFG) or B=1 */
    int                denoise_batch;
    TkmRuntime        *vae_rt;
} HfDiffusionPipeline;

static int hf_diff_parse_int_array(const char *json, const char *key, int *out_arr, int max_n) {
    if (!json || !out_arr || max_n <= 0) return 0;
    const char *p = hf_find_json_key_val(json, key);
    if (!p) return 0;
    if (*p != '[') {
        out_arr[0] = atoi(p);
        return 1;
    }
    p++;
    int n = 0;
    while (*p && *p != ']' && n < max_n) {
        while (*p && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ',')) p++;
        if (!*p || *p == ']') break;
        char *endp = NULL;
        long v = strtol(p, &endp, 10);
        if (endp == p) break;
        out_arr[n++] = (int)v;
        p = endp;
    }
    return n;
}

static int hf_diff_parse_str_contains_array(const char *json, const char *key, const char *substr,
                                            int *out_flags, int max_n) {
    if (!json || !out_flags || max_n <= 0) return 0;
    const char *p = hf_find_json_key_val(json, key);
    if (!p || *p != '[') return 0;
    p++;
    int n = 0;
    while (*p && *p != ']' && n < max_n) {
        while (*p && *p != ']' && *p != '"') p++;
        if (*p != '"') break;
        p++;
        char item[128];
        size_t k = 0;
        while (*p && *p != '"' && k + 1 < sizeof(item)) item[k++] = *p++;
        item[k] = '\0';
        if (*p == '"') p++;
        out_flags[n++] = (strstr(item, substr) != NULL) ? 1 : 0;
    }
    return n;
}

static int hf_diff_file_exists(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fclose(f);
    return 1;
}

static int hf_diff_st_has_tensor(const char *dir_or_file, const char *tensor_name) {
    char cand[1024];
    const char *st_path = dir_or_file;
    if (!strstr(dir_or_file, ".safetensors")) {
        static const char * const st_names[] = {
            "diffusion_pytorch_model.safetensors",
            "diffusion_pytorch_model.fp16.safetensors",
            "model.safetensors",
            "model.fp16.safetensors"
        };
        cand[0] = '\0';
        for (size_t i = 0; i < 4; i++) {
            snprintf(cand, sizeof(cand), "%s/%s", dir_or_file, st_names[i]);
            if (hf_diff_file_exists(cand)) break;
        }
        st_path = cand;
    }
    FILE *f = fopen(st_path, "rb");
    if (!f) return 0;
    uint8_t h8[8];
    if (fread(h8, 1, 8, f) != 8) { fclose(f); return 0; }
    uint64_t hlen = 0;
    for (int i = 0; i < 8; i++) hlen |= ((uint64_t)h8[i] << (8 * i));
    if (hlen == 0 || hlen > (64ULL << 20)) { fclose(f); return 0; }
    char *hdr = (char*)malloc((size_t)hlen + 1);
    if (!hdr) { fclose(f); return 0; }
    if (fread(hdr, 1, (size_t)hlen, f) != (size_t)hlen) { free(hdr); fclose(f); return 0; }
    hdr[hlen] = '\0';
    fclose(f);
    int found = hf_hdr_has_tensor(hdr, tensor_name);
    free(hdr);
    return found;
}

static int hf_diffusion_inspect_dir(const char *pipe_dir, HfDiffusionConfig *cfg) {
    if (!pipe_dir || !cfg) return 0;
    memset(cfg, 0, sizeof(*cfg));
    cfg->in_channels         = 4;
    cfg->out_channels        = 4;
    cfg->sample_size         = 64;
    cfg->norm_groups         = 32;
    cfg->norm_eps            = 1e-5f;
    cfg->flip_sin_to_cos     = 1;
    cfg->mid_has_attn        = 1;
    cfg->vae_scaling_factor  = 0.18215f;
    cfg->vae_shift_factor    = 0.0f;
    cfg->beta_start          = 0.00085f;
    cfg->beta_end            = 0.0120f;
    cfg->scaled_linear_betas = 1;
    cfg->num_train_timesteps = 1000;
    cfg->pred_type           = TKM_PRED_EPSILON;
    cfg->quant_group_size    = 64;

    char path[768];
    /* 1. CLIP Text Encoder */
    snprintf(path, sizeof(path), "%s/text_encoder/config.json", pipe_dir);
    char *tjson = hf_read_whole_text(path, NULL);
    if (tjson) {
        cfg->has_text_encoder = 1;
        cfg->text_vocab_size  = hf_json_get_int(tjson, "vocab_size", 49408);
        cfg->text_hidden_size = hf_json_get_int(tjson, "hidden_size", 768);
        cfg->text_interm_size = hf_json_get_int(tjson, "intermediate_size", 3072);
        cfg->text_layers      = hf_json_get_int(tjson, "num_hidden_layers", 12);
        cfg->text_heads       = hf_json_get_int(tjson, "num_attention_heads", 12);
        cfg->text_max_pos     = hf_json_get_int(tjson, "max_position_embeddings", 77);
        cfg->bos_token_id     = (int32_t)hf_json_get_int(tjson, "bos_token_id", 49406);
        cfg->eos_token_id     = (int32_t)hf_json_get_int(tjson, "eos_token_id", 49407);
        cfg->pad_token_id     = (int32_t)hf_json_get_int(tjson, "pad_token_id", cfg->eos_token_id);
        char act[32] = "";
        hf_json_get_str(tjson, "hidden_act", act, sizeof(act), "quick_gelu");
        cfg->text_quick_gelu  = (strstr(act, "quick") != NULL) ? 1 : 0;
        free(tjson);
        /* Diffusers SD 1.5 text_encoder/config.json often leaves PretrainedConfig defaults 0/2/1;
           fix CLIP special token IDs for standard 49408-vocab OpenAI/LAION CLIP text encoders. */
        if (cfg->text_vocab_size == 49408 && cfg->bos_token_id < 49000) {
            cfg->bos_token_id = 49406;
            cfg->eos_token_id = 49407;
            char tc_path[768];
            snprintf(tc_path, sizeof(tc_path), "%s/tokenizer/tokenizer_config.json", pipe_dir);
            char *tc_json = hf_read_whole_text(tc_path, NULL);
            if (tc_json && strstr(tc_json, "\"!\"")) cfg->pad_token_id = 0;
            else                                     cfg->pad_token_id = 49407;
            free(tc_json);
        }
    }

    /* 2. Denoiser: check unet/config.json first, then transformer/config.json (DiT) */
    snprintf(path, sizeof(path), "%s/unet/config.json", pipe_dir);
    char *ujson = hf_read_whole_text(path, NULL);
    if (ujson) {
        cfg->is_dit           = 0;
        cfg->in_channels      = hf_json_get_int(ujson, "in_channels", 4);
        cfg->out_channels     = hf_json_get_int(ujson, "out_channels", 4);
        cfg->sample_size      = hf_json_get_int(ujson, "sample_size", 64);
        cfg->layers_per_block = hf_json_get_int(ujson, "layers_per_block", 2);
        cfg->norm_groups      = hf_json_get_int(ujson, "norm_num_groups", 32);
        cfg->norm_eps         = hf_json_get_float(ujson, "norm_eps", 1e-5f);
        cfg->cross_attn_dim   = hf_json_get_int(ujson, "cross_attention_dim",
                                                cfg->text_hidden_size > 0 ? cfg->text_hidden_size : 768);
        cfg->flip_sin_to_cos  = hf_json_get_bool(ujson, "flip_sin_to_cos", 1);

        int nb = hf_diff_parse_int_array(ujson, "block_out_channels", cfg->block_out_ch, 6);
        if (nb <= 0) {
            cfg->block_out_ch[0] = 320; cfg->block_out_ch[1] = 640;
            cfg->block_out_ch[2] = 1280; cfg->block_out_ch[3] = 1280;
            nb = 4;
        }
        cfg->num_blocks = nb;

        int nd = hf_diff_parse_str_contains_array(ujson, "down_block_types", "Attn", cfg->down_has_attn, 6);
        if (nd != nb) {
            for (int i = 0; i < nb; i++) cfg->down_has_attn[i] = (i < nb - 1) ? 1 : 0;
        }
        int nu = hf_diff_parse_str_contains_array(ujson, "up_block_types", "Attn", cfg->up_has_attn, 6);
        if (nu != nb) {
            for (int i = 0; i < nb; i++) cfg->up_has_attn[i] = (i > 0) ? 1 : 0;
        }
        char mid_t[64] = "";
        hf_json_get_str(ujson, "mid_block_type", mid_t, sizeof(mid_t), "UNetMidBlock2DCrossAttn");
        cfg->mid_has_attn = (strstr(mid_t, "Attn") != NULL) ? 1 : 0;

        int nh = hf_diff_parse_int_array(ujson, "num_attention_heads", cfg->attn_head_spec, 6);
        if (nh <= 0) nh = hf_diff_parse_int_array(ujson, "attention_head_dim", cfg->attn_head_spec, 6);
        if (nh <= 0) {
            int sc_h = hf_json_get_int(ujson, "num_attention_heads", 0);
            if (sc_h <= 0) sc_h = hf_json_get_int(ujson, "attention_head_dim", 8);
            cfg->attn_head_spec[0] = (sc_h > 0) ? sc_h : 8;
            nh = 1;
        }
        for (int i = nh; i < nb; i++) cfg->attn_head_spec[i] = cfg->attn_head_spec[nh - 1];

        int ntl = hf_diff_parse_int_array(ujson, "transformer_layers_per_block", cfg->transformer_layers_per_block, 6);
        if (ntl <= 0) { cfg->transformer_layers_per_block[0] = 1; ntl = 1; }
        for (int i = ntl; i < nb; i++) cfg->transformer_layers_per_block[i] = cfg->transformer_layers_per_block[ntl - 1];
        free(ujson);
    } else {
        snprintf(path, sizeof(path), "%s/transformer/config.json", pipe_dir);
        char *djson = hf_read_whole_text(path, NULL);
        if (!djson) return 0;
        cfg->is_dit         = 1;
        cfg->in_channels    = hf_json_get_int(djson, "in_channels", 4);
        cfg->out_channels   = hf_json_get_int(djson, "out_channels", cfg->in_channels);
        cfg->sample_size    = hf_json_get_int(djson, "sample_size", 32);
        cfg->dit_patch_size = hf_json_get_int(djson, "patch_size", 2);
        cfg->dit_layers     = hf_json_get_int(djson, "num_layers", 12);
        cfg->dit_heads      = hf_json_get_int(djson, "num_attention_heads", 12);
        cfg->dit_head_dim   = hf_json_get_int(djson, "attention_head_dim", 64);
        cfg->cross_attn_dim = hf_json_get_int(djson, "cross_attention_dim", 0);
        cfg->pred_type      = TKM_PRED_FLOW_MATCH;
        free(djson);
    }

    /* 3. AutoencoderKL VAE */
    snprintf(path, sizeof(path), "%s/vae/config.json", pipe_dir);
    char *vjson = hf_read_whole_text(path, NULL);
    if (vjson) {
        cfg->has_vae              = 1;
        cfg->vae_latent_ch        = hf_json_get_int(vjson, "latent_channels", cfg->out_channels);
        cfg->vae_out_ch           = hf_json_get_int(vjson, "out_channels", 3);
        cfg->vae_layers_per_block = hf_json_get_int(vjson, "layers_per_block", 2);
        cfg->vae_norm_groups      = hf_json_get_int(vjson, "norm_num_groups", 32);
        cfg->vae_norm_eps         = hf_json_get_float(vjson, "norm_eps", 1e-6f);
        cfg->vae_scaling_factor   = hf_json_get_float(vjson, "scaling_factor", 0.18215f);
        cfg->vae_shift_factor     = hf_json_get_float(vjson, "shift_factor", 0.0f);
        int vb = hf_diff_parse_int_array(vjson, "block_out_channels", cfg->vae_block_ch, 6);
        if (vb <= 0) {
            cfg->vae_block_ch[0] = 128; cfg->vae_block_ch[1] = 256;
            cfg->vae_block_ch[2] = 512; cfg->vae_block_ch[3] = 512;
            vb = 4;
        }
        cfg->vae_num_blocks = vb;
        char vdir[768];
        snprintf(vdir, sizeof(vdir), "%s/vae", pipe_dir);
        cfg->vae_has_post_quant_conv = hf_diff_st_has_tensor(vdir, "post_quant_conv.weight");
        free(vjson);
    }

    /* 4. Scheduler */
    snprintf(path, sizeof(path), "%s/scheduler/scheduler_config.json", pipe_dir);
    char *sjson = hf_read_whole_text(path, NULL);
    if (sjson) {
        cfg->beta_start          = hf_json_get_float(sjson, "beta_start", cfg->beta_start);
        cfg->beta_end            = hf_json_get_float(sjson, "beta_end",   cfg->beta_end);
        cfg->num_train_timesteps = hf_json_get_int(sjson, "num_train_timesteps", 1000);
        char bsched[64] = "", ptype[64] = "";
        hf_json_get_str(sjson, "beta_schedule", bsched, sizeof(bsched), "scaled_linear");
        hf_json_get_str(sjson, "prediction_type", ptype, sizeof(ptype), "epsilon");
        cfg->scaled_linear_betas = (strstr(bsched, "scaled") != NULL) ? 1 : 0;
        if (!strcmp(ptype, "v_prediction")) cfg->pred_type = TKM_PRED_V_PRED;
        else if (strstr(ptype, "flow"))     cfg->pred_type = TKM_PRED_FLOW_MATCH;
        else                                cfg->pred_type = TKM_PRED_EPSILON;
        free(sjson);
    }
    return 1;
}

static void hf_diff_resolve_heads(int ch, int spec, int *out_heads, int *out_hd) {
    if (spec > 32 && (ch % spec) == 0) {
        *out_hd    = spec;
        *out_heads = ch / spec;
    } else {
        int h = (spec > 0 && (ch % spec) == 0) ? spec : 8;
        if ((ch % h) != 0) h = 1;
        *out_heads = h;
        *out_hd    = ch / h;
    }
}

/* --- Dynamic String Buffer for Large UNet / VAE .tkm DSL Synthesis --- */
typedef struct {
    char  *buf;
    size_t len;
    size_t cap;
} HfDiffStr;

static void hds_appendf(HfDiffStr *s, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need <= 0) return;
    if (s->len + (size_t)need + 1 >= s->cap) {
        size_t ncap = (s->cap == 0) ? 16384u : (s->cap * 2u);
        while (ncap <= s->len + (size_t)need + 1) ncap *= 2u;
        char *nb = (char*)realloc(s->buf, ncap);
        if (!nb) return;
        s->buf = nb;
        s->cap = ncap;
    }
    va_start(ap, fmt);
    vsnprintf(s->buf + s->len, s->cap - s->len, fmt, ap);
    va_end(ap);
    s->len += (size_t)need;
}

/* --- 1. Synthesize & Map CLIP Text Encoder --- */
static TkmRuntime *hf_diff_load_clip_text(const char *pipe_dir, const HfDiffusionConfig *cfg) {
    if (!cfg->has_text_encoder) return NULL;
    int D = cfg->text_hidden_size;
    int hd = D / cfg->text_heads;
    const char *act = cfg->text_quick_gelu ? "SwishBeta(1.702)" : "GELU";

    HfDiffStr ds = {0};
    hds_appendf(&ds, "input: tokens 1x%d\nflow:\n", cfg->text_max_pos);
    hds_appendf(&ds, "  tok_emb: Embedding(vocab=%d, c=%d)\n", cfg->text_vocab_size, D);
    hds_appendf(&ds, "  pos_emb: PosEmbed1D(len=%d)\n", cfg->text_max_pos);
    hds_appendf(&ds, "  enc x %d: {\n", cfg->text_layers);
    hds_appendf(&ds, "    attn: {\n");
    hds_appendf(&ds, "      b: LN(1e-5) -> {\n");
    hds_appendf(&ds, "        q: FC(%d, bias=true)\n", D);
    hds_appendf(&ds, "        k: FC(%d, bias=true)\n", D);
    hds_appendf(&ds, "        v: FC(%d, bias=true)\n", D);
    hds_appendf(&ds, "      } -> GQA(q=%d, kv=%d, d=%d, causal=true) -> FC(%d, bias=true)\n",
                cfg->text_heads, cfg->text_heads, hd, D);
    hds_appendf(&ds, "      s: Identity\n    } -> Add\n");
    hds_appendf(&ds, "    mlp: {\n");
    hds_appendf(&ds, "      b: LN(1e-5) -> FC(%d, bias=true) -> %s -> FC(%d, bias=true)\n",
                cfg->text_interm_size, act, D);
    hds_appendf(&ds, "      s: Identity\n    } -> Add\n");
    hds_appendf(&ds, "  }\n  final_ln: LN(1e-5)\n");

    TkmGraph *g = (TkmGraph*)calloc(1, sizeof(TkmGraph));
    tkm_parse_dsl(g, ds.buf, 1);
    tkm_optimize_and_bind(g);
    tkm_plan_memory_ex(g, 0);
    char *cu = tkm_codegen_cuda_string(g);
    TkmRuntime *rt = tkm_runtime_ignite_inference(g, cu);
    free(cu); tkm_graph_free(g); free(g); free(ds.buf);
    if (!rt) return NULL;

    char st_dir[768];
    snprintf(st_dir, sizeof(st_dir), "%s/text_encoder", pipe_dir);
    int has_tm_prefix = hf_diff_st_has_tensor(st_dir, "text_model.embeddings.token_embedding.weight");
    const char *pfx = has_tm_prefix ? "text_model." : "";

    size_t max_e = (size_t)cfg->text_layers * 20u + 16u;
    size_t acap  = max_e * 192u, aoff = 0;
    HfWeightMap wm = {0};
    wm.entries   = (TkmSafetensorMapEntry*)calloc(max_e, sizeof(TkmSafetensorMapEntry));
    wm.str_arena = (char*)malloc(acap);

    char hk[256], tk[256];
    snprintf(hk, sizeof(hk), "%sembeddings.token_embedding.weight", pfx);
    hf_add_map_pair(&wm, &aoff, acap, hk, "tok_emb.weight", TKM_ST_NONE);
    snprintf(hk, sizeof(hk), "%sembeddings.position_embedding.weight", pfx);
    hf_add_map_pair(&wm, &aoff, acap, hk, "pos_emb.weight", TKM_ST_NONE);

    for (int l = 0; l < cfg->text_layers; l++) {
        snprintf(hk, sizeof(hk), "%sencoder.layers.%d.layer_norm1.weight", pfx, l);
        snprintf(tk, sizeof(tk), "enc.%d.attn.b.weight", l);
        hf_add_map_pair(&wm, &aoff, acap, hk, tk, TKM_ST_NONE);
        snprintf(hk, sizeof(hk), "%sencoder.layers.%d.layer_norm1.bias", pfx, l);
        snprintf(tk, sizeof(tk), "enc.%d.attn.b.beta", l);
        hf_add_map_pair(&wm, &aoff, acap, hk, tk, TKM_ST_NONE);

        const char *qkv[3] = { "q_proj", "k_proj", "v_proj" };
        const char *tqk[3] = { "q", "k", "v" };
        for (int s = 0; s < 3; s++) {
            snprintf(hk, sizeof(hk), "%sencoder.layers.%d.self_attn.%s.weight", pfx, l, qkv[s]);
            snprintf(tk, sizeof(tk), "enc.%d.attn.b.%s.weight", l, tqk[s]);
            hf_add_map_pair(&wm, &aoff, acap, hk, tk, TKM_ST_TRANSPOSE_2D);
            snprintf(hk, sizeof(hk), "%sencoder.layers.%d.self_attn.%s.bias", pfx, l, qkv[s]);
            snprintf(tk, sizeof(tk), "enc.%d.attn.b.%s.bias", l, tqk[s]);
            hf_add_map_pair(&wm, &aoff, acap, hk, tk, TKM_ST_NONE);
        }
        snprintf(hk, sizeof(hk), "%sencoder.layers.%d.self_attn.out_proj.weight", pfx, l);
        snprintf(tk, sizeof(tk), "enc.%d.attn.b.fc.weight", l);
        hf_add_map_pair(&wm, &aoff, acap, hk, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hk, sizeof(hk), "%sencoder.layers.%d.self_attn.out_proj.bias", pfx, l);
        snprintf(tk, sizeof(tk), "enc.%d.attn.b.fc.bias", l);
        hf_add_map_pair(&wm, &aoff, acap, hk, tk, TKM_ST_NONE);

        snprintf(hk, sizeof(hk), "%sencoder.layers.%d.layer_norm2.weight", pfx, l);
        snprintf(tk, sizeof(tk), "enc.%d.mlp.b.weight", l);
        hf_add_map_pair(&wm, &aoff, acap, hk, tk, TKM_ST_NONE);
        snprintf(hk, sizeof(hk), "%sencoder.layers.%d.layer_norm2.bias", pfx, l);
        snprintf(tk, sizeof(tk), "enc.%d.mlp.b.beta", l);
        hf_add_map_pair(&wm, &aoff, acap, hk, tk, TKM_ST_NONE);

        snprintf(hk, sizeof(hk), "%sencoder.layers.%d.mlp.fc1.weight", pfx, l);
        snprintf(tk, sizeof(tk), "enc.%d.mlp.b.fc.weight", l);
        hf_add_map_pair(&wm, &aoff, acap, hk, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hk, sizeof(hk), "%sencoder.layers.%d.mlp.fc1.bias", pfx, l);
        snprintf(tk, sizeof(tk), "enc.%d.mlp.b.fc.bias", l);
        hf_add_map_pair(&wm, &aoff, acap, hk, tk, TKM_ST_NONE);

        snprintf(hk, sizeof(hk), "%sencoder.layers.%d.mlp.fc2.weight", pfx, l);
        snprintf(tk, sizeof(tk), "enc.%d.mlp.b.fc_2.weight", l);
        hf_add_map_pair(&wm, &aoff, acap, hk, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hk, sizeof(hk), "%sencoder.layers.%d.mlp.fc2.bias", pfx, l);
        snprintf(tk, sizeof(tk), "enc.%d.mlp.b.fc_2.bias", l);
        hf_add_map_pair(&wm, &aoff, acap, hk, tk, TKM_ST_NONE);
    }
    snprintf(hk, sizeof(hk), "%sfinal_layer_norm.weight", pfx);
    hf_add_map_pair(&wm, &aoff, acap, hk, "final_ln.weight", TKM_ST_NONE);
    snprintf(hk, sizeof(hk), "%sfinal_layer_norm.bias", pfx);
    hf_add_map_pair(&wm, &aoff, acap, hk, "final_ln.beta", TKM_ST_NONE);

    int ok = tkm_load_safetensors(rt, st_dir, wm.entries, wm.count);
    hf_free_weight_map(&wm);
    if (!ok) { tkm_runtime_free(rt); return NULL; }
    return rt;
}

/* Helper to emit one ResnetBlock2D + map entries for UNet / VAE */
static void hf_diff_emit_resnet2d(HfDiffStr *ds, HfWeightMap *wm, size_t *aoff, size_t acap,
                                  const char *tkm_scope, const char *hf_prefix,
                                  int in_ch, int out_ch, int groups, float eps, int has_temb) {
    char hk[256], tk[256];
    hds_appendf(ds, "  %s: {\n", tkm_scope);
    if (has_temb) {
        hds_appendf(ds, "    res: {\n");
        hds_appendf(ds, "      h: GroupNorm(%d, %g) -> SiLU -> Conv(c=%d, k=3, s=1, p=1)\n", groups, eps, out_ch);
        hds_appendf(ds, "      t: @temb -> SiLU -> FC(%d, bias=true)\n", out_ch);
        hds_appendf(ds, "    } -> Add -> GroupNorm(%d, %g) -> SiLU -> Conv(c=%d, k=3, s=1, p=1)\n", groups, eps, out_ch);
    } else {
        hds_appendf(ds, "    res: GroupNorm(%d, %g) -> SiLU -> Conv(c=%d, k=3, s=1, p=1) -> GroupNorm(%d, %g) -> SiLU -> Conv(c=%d, k=3, s=1, p=1)\n",
                    groups, eps, out_ch, groups, eps, out_ch);
    }
    if (in_ch != out_ch) {
        hds_appendf(ds, "    sc: Conv(c=%d, k=1, s=1, p=0)\n", out_ch);
    } else {
        hds_appendf(ds, "    sc: Identity\n");
    }
    hds_appendf(ds, "  } -> Add\n");

    const char *n1_sc = has_temb ? "res.h" : "res";
    const char *c1_sc = has_temb ? "res.h.conv" : "res.conv";
    const char *n2_sc = has_temb ? "res" : "res.groupnorm";
    const char *c2_sc = has_temb ? "res.conv" : "res.conv_2";

    snprintf(hk, sizeof(hk), "%s.norm1.weight", hf_prefix);
    snprintf(tk, sizeof(tk), "%s.%s.weight", tkm_scope, n1_sc);
    hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_NONE);
    snprintf(hk, sizeof(hk), "%s.norm1.bias", hf_prefix);
    snprintf(tk, sizeof(tk), "%s.%s.beta", tkm_scope, n1_sc);
    hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_NONE);

    snprintf(hk, sizeof(hk), "%s.conv1.weight", hf_prefix);
    snprintf(tk, sizeof(tk), "%s.%s.weight", tkm_scope, c1_sc);
    hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_PERMUTE_CONV_OIHW);
    snprintf(hk, sizeof(hk), "%s.conv1.bias", hf_prefix);
    snprintf(tk, sizeof(tk), "%s.%s.bias", tkm_scope, c1_sc);
    hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_NONE);

    if (has_temb) {
        snprintf(hk, sizeof(hk), "%s.time_emb_proj.weight", hf_prefix);
        snprintf(tk, sizeof(tk), "%s.res.t.weight", tkm_scope);
        hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hk, sizeof(hk), "%s.time_emb_proj.bias", hf_prefix);
        snprintf(tk, sizeof(tk), "%s.res.t.bias", tkm_scope);
        hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_NONE);
    }

    snprintf(hk, sizeof(hk), "%s.norm2.weight", hf_prefix);
    snprintf(tk, sizeof(tk), "%s.%s.weight", tkm_scope, n2_sc);
    hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_NONE);
    snprintf(hk, sizeof(hk), "%s.norm2.bias", hf_prefix);
    snprintf(tk, sizeof(tk), "%s.%s.beta", tkm_scope, n2_sc);
    hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_NONE);

    snprintf(hk, sizeof(hk), "%s.conv2.weight", hf_prefix);
    snprintf(tk, sizeof(tk), "%s.%s.weight", tkm_scope, c2_sc);
    hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_PERMUTE_CONV_OIHW);
    snprintf(hk, sizeof(hk), "%s.conv2.bias", hf_prefix);
    snprintf(tk, sizeof(tk), "%s.%s.bias", tkm_scope, c2_sc);
    hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_NONE);

    if (in_ch != out_ch) {
        snprintf(hk, sizeof(hk), "%s.conv_shortcut.weight", hf_prefix);
        snprintf(tk, sizeof(tk), "%s.sc.weight", tkm_scope);
        hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_PERMUTE_CONV_OIHW);
        snprintf(hk, sizeof(hk), "%s.conv_shortcut.bias", hf_prefix);
        snprintf(tk, sizeof(tk), "%s.sc.bias", tkm_scope);
        hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_NONE);
    }
}

/* Helper to emit Transformer2DModel spatial attention block for UNet */
static void hf_diff_emit_unet_attn(HfDiffStr *ds, HfWeightMap *wm, size_t *aoff, size_t acap,
                                   const char *tkm_scope, const char *hf_prefix,
                                   int ch, int heads, int hd, int n_tf_layers,
                                   int groups, float eps, int ctx_dim) {
    char hk[256], tk[256];
    int inner = ch * 4;
    hds_appendf(ds, "  %s_in: Identity\n", tkm_scope);
    hds_appendf(ds, "  %s_pin: GroupNorm(%d, %g) -> FC(%d, bias=true)\n", tkm_scope, groups, eps, ch);

    snprintf(hk, sizeof(hk), "%s.norm.weight", hf_prefix);
    snprintf(tk, sizeof(tk), "%s_pin.weight", tkm_scope);
    hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_NONE);
    snprintf(hk, sizeof(hk), "%s.norm.bias", hf_prefix);
    snprintf(tk, sizeof(tk), "%s_pin.beta", tkm_scope);
    hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_NONE);

    snprintf(hk, sizeof(hk), "%s.proj_in.weight", hf_prefix);
    snprintf(tk, sizeof(tk), "%s_pin.fc.weight", tkm_scope);
    hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_TRANSPOSE_2D);
    snprintf(hk, sizeof(hk), "%s.proj_in.bias", hf_prefix);
    snprintf(tk, sizeof(tk), "%s_pin.fc.bias", tkm_scope);
    hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_NONE);

    for (int t = 0; t < n_tf_layers; t++) {
        hds_appendf(ds, "  %s_t%d_a1: { b: LN(1e-5) -> { q: FC(%d, bias=false), k: FC(%d, bias=false), v: FC(%d, bias=false) } -> GQA(q=%d, kv=%d, d=%d, causal=false) -> FC(%d, bias=true), s: Identity } -> Add\n",
                    tkm_scope, t, ch, ch, ch, heads, heads, hd, ch);
        hds_appendf(ds, "  %s_t%d_a2: { b: LN(1e-5) -> CrossGQA(q=%d, kv=%d, d=%d, ctx_dim=%d, bias=true), s: Identity } -> Add\n",
                    tkm_scope, t, heads, heads, hd, ctx_dim);
        hds_appendf(ds, "  %s_t%d_ff: { b: LN(1e-5) -> { val: FC(%d, bias=true), gate: FC(%d, bias=true) -> GELU } -> Mul -> FC(%d, bias=true), s: Identity } -> Add\n",
                    tkm_scope, t, inner, inner, ch);

        /* norm1 & attn1 */
        snprintf(hk, sizeof(hk), "%s.transformer_blocks.%d.norm1.weight", hf_prefix, t);
        snprintf(tk, sizeof(tk), "%s_t%d_a1.b.weight", tkm_scope, t);
        hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_NONE);
        snprintf(hk, sizeof(hk), "%s.transformer_blocks.%d.norm1.bias", hf_prefix, t);
        snprintf(tk, sizeof(tk), "%s_t%d_a1.b.beta", tkm_scope, t);
        hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_NONE);

        const char *qkv[3] = { "to_q", "to_k", "to_v" };
        const char *tqk[3] = { "q", "k", "v" };
        for (int s = 0; s < 3; s++) {
            snprintf(hk, sizeof(hk), "%s.transformer_blocks.%d.attn1.%s.weight", hf_prefix, t, qkv[s]);
            snprintf(tk, sizeof(tk), "%s_t%d_a1.b.%s.weight", tkm_scope, t, tqk[s]);
            hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_TRANSPOSE_2D);
        }
        snprintf(hk, sizeof(hk), "%s.transformer_blocks.%d.attn1.to_out.0.weight", hf_prefix, t);
        snprintf(tk, sizeof(tk), "%s_t%d_a1.b.fc.weight", tkm_scope, t);
        hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hk, sizeof(hk), "%s.transformer_blocks.%d.attn1.to_out.0.bias", hf_prefix, t);
        snprintf(tk, sizeof(tk), "%s_t%d_a1.b.fc.bias", tkm_scope, t);
        hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_NONE);

        /* norm2 & attn2 (CrossGQA) */
        snprintf(hk, sizeof(hk), "%s.transformer_blocks.%d.norm2.weight", hf_prefix, t);
        snprintf(tk, sizeof(tk), "%s_t%d_a2.b.weight", tkm_scope, t);
        hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_NONE);
        snprintf(hk, sizeof(hk), "%s.transformer_blocks.%d.norm2.bias", hf_prefix, t);
        snprintf(tk, sizeof(tk), "%s_t%d_a2.b.beta", tkm_scope, t);
        hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_NONE);

        const char *xqkv[4]  = { "to_q", "to_k", "to_v", "to_out.0" };
        const char *txqkv[4] = { "q_proj", "k_proj", "v_proj", "out_proj" };
        for (int s = 0; s < 4; s++) {
            snprintf(hk, sizeof(hk), "%s.transformer_blocks.%d.attn2.%s.weight", hf_prefix, t, xqkv[s]);
            snprintf(tk, sizeof(tk), "%s_t%d_a2.b.%s.weight", tkm_scope, t, txqkv[s]);
            hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_TRANSPOSE_2D);
            snprintf(hk, sizeof(hk), "%s.transformer_blocks.%d.attn2.%s.bias", hf_prefix, t, xqkv[s]);
            snprintf(tk, sizeof(tk), "%s_t%d_a2.b.%s.bias", tkm_scope, t, txqkv[s]);
            hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_NONE);
        }

        /* norm3 & GEGLU FeedForward */
        snprintf(hk, sizeof(hk), "%s.transformer_blocks.%d.norm3.weight", hf_prefix, t);
        snprintf(tk, sizeof(tk), "%s_t%d_ff.b.weight", tkm_scope, t);
        hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_NONE);
        snprintf(hk, sizeof(hk), "%s.transformer_blocks.%d.norm3.bias", hf_prefix, t);
        snprintf(tk, sizeof(tk), "%s_t%d_ff.b.beta", tkm_scope, t);
        hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_NONE);

        snprintf(hk, sizeof(hk), "%s.transformer_blocks.%d.ff.net.0.proj.weight[0:%d]", hf_prefix, t, inner);
        snprintf(tk, sizeof(tk), "%s_t%d_ff.b.val.weight", tkm_scope, t);
        hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hk, sizeof(hk), "%s.transformer_blocks.%d.ff.net.0.proj.bias[0:%d]", hf_prefix, t, inner);
        snprintf(tk, sizeof(tk), "%s_t%d_ff.b.val.bias", tkm_scope, t);
        hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_NONE);

        snprintf(hk, sizeof(hk), "%s.transformer_blocks.%d.ff.net.0.proj.weight[%d:%d]", hf_prefix, t, inner, 2 * inner);
        snprintf(tk, sizeof(tk), "%s_t%d_ff.b.gate.weight", tkm_scope, t);
        hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hk, sizeof(hk), "%s.transformer_blocks.%d.ff.net.0.proj.bias[%d:%d]", hf_prefix, t, inner, 2 * inner);
        snprintf(tk, sizeof(tk), "%s_t%d_ff.b.gate.bias", tkm_scope, t);
        hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_NONE);

        snprintf(hk, sizeof(hk), "%s.transformer_blocks.%d.ff.net.2.weight", hf_prefix, t);
        snprintf(tk, sizeof(tk), "%s_t%d_ff.b.fc.weight", tkm_scope, t);
        hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hk, sizeof(hk), "%s.transformer_blocks.%d.ff.net.2.bias", hf_prefix, t);
        snprintf(tk, sizeof(tk), "%s_t%d_ff.b.fc.bias", tkm_scope, t);
        hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_NONE);
    }

    hds_appendf(ds, "  %s_out: { b: FC(%d, bias=true), s: @%s_in } -> Add\n", tkm_scope, ch, tkm_scope);
    snprintf(hk, sizeof(hk), "%s.proj_out.weight", hf_prefix);
    snprintf(tk, sizeof(tk), "%s_out.b.weight", tkm_scope);
    hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_TRANSPOSE_2D);
    snprintf(hk, sizeof(hk), "%s.proj_out.bias", hf_prefix);
    snprintf(tk, sizeof(tk), "%s_out.b.bias", tkm_scope);
    hf_add_map_pair(wm, aoff, acap, hk, tk, TKM_ST_NONE);
}

/* --- 2. Synthesize & Load UNet2DConditionModel or DiT Denoiser --- */
static TkmRuntime *hf_diff_load_denoiser(const char *pipe_dir, const HfDiffusionConfig *cfg,
                                         int lat_h, int lat_w, int batch_sz, const char *lora_path) {
    HfDiffStr ds = {0};
    size_t max_e = 2048u;
    size_t acap  = max_e * 224u, aoff = 0;
    HfWeightMap wm = {0};
    wm.entries   = (TkmSafetensorMapEntry*)calloc(max_e, sizeof(TkmSafetensorMapEntry));
    wm.str_arena = (char*)malloc(acap);

    hds_appendf(&ds, "input: %dx%dx%d\n", lat_h, lat_w, cfg->in_channels);
    if (cfg->quant_mode == TKM_QUANT_W4A16) {
        hds_appendf(&ds, "quant: w4a16(group=%d)\n", cfg->quant_group_size > 0 ? cfg->quant_group_size : 64);
    } else if (cfg->quant_mode == TKM_QUANT_W8A16) {
        hds_appendf(&ds, "quant: w8a16(group=%d)\n", cfg->quant_group_size > 0 ? cfg->quant_group_size : 64);
    }
    hds_appendf(&ds, "flow:\n");

    char st_dir[768];
    if (!cfg->is_dit) {
        snprintf(st_dir, sizeof(st_dir), "%s/unet", pipe_dir);
        int ch0 = cfg->block_out_ch[0];
        int temb_ch = ch0 * 4;
        hds_appendf(&ds, "  temb: @input -> TimeEmbed(dim=%d, max_period=10000, flip_sin_to_cos=%s) -> FC(%d, bias=true) -> SiLU -> FC(%d, bias=true)\n",
                    ch0, cfg->flip_sin_to_cos ? "true" : "false", temb_ch, temb_ch);
        hf_add_map_pair(&wm, &aoff, acap, "time_embedding.linear_1.weight", "temb.weight",    TKM_ST_TRANSPOSE_2D);
        hf_add_map_pair(&wm, &aoff, acap, "time_embedding.linear_1.bias",   "temb.bias",      TKM_ST_NONE);
        hf_add_map_pair(&wm, &aoff, acap, "time_embedding.linear_2.weight", "temb.fc.weight", TKM_ST_TRANSPOSE_2D);
        hf_add_map_pair(&wm, &aoff, acap, "time_embedding.linear_2.bias",   "temb.fc.bias",   TKM_ST_NONE);

        char skip_names[64][96];
        int  skip_chs[64];
        int  sp = 0;

        hds_appendf(&ds, "  conv_in: @input -> Conv(c=%d, k=3, s=1, p=1)\n", ch0);
        hf_add_map_pair(&wm, &aoff, acap, "conv_in.weight", "conv_in.weight", TKM_ST_PERMUTE_CONV_OIHW);
        hf_add_map_pair(&wm, &aoff, acap, "conv_in.bias",   "conv_in.bias",   TKM_ST_NONE);
        snprintf(skip_names[sp], sizeof(skip_names[sp]), "conv_in");
        skip_chs[sp++] = ch0;

        int cur_ch = ch0;
        for (int b = 0; b < cfg->num_blocks; b++) {
            int out_ch = cfg->block_out_ch[b];
            int heads = 8, hd = out_ch / 8;
            hf_diff_resolve_heads(out_ch, cfg->attn_head_spec[b], &heads, &hd);
            for (int r = 0; r < cfg->layers_per_block; r++) {
                char sc[64], hp[128];
                snprintf(sc, sizeof(sc), "db%d_r%d", b, r);
                snprintf(hp, sizeof(hp), "down_blocks.%d.resnets.%d", b, r);
                hf_diff_emit_resnet2d(&ds, &wm, &aoff, acap, sc, hp, cur_ch, out_ch,
                                      cfg->norm_groups, cfg->norm_eps, 1);
                cur_ch = out_ch;
                if (cfg->down_has_attn[b]) {
                    char asc[64], ahp[128];
                    snprintf(asc, sizeof(asc), "db%d_a%d", b, r);
                    snprintf(ahp, sizeof(ahp), "down_blocks.%d.attentions.%d", b, r);
                    hf_diff_emit_unet_attn(&ds, &wm, &aoff, acap, asc, ahp, out_ch, heads, hd,
                                           cfg->transformer_layers_per_block[b],
                                           cfg->norm_groups, cfg->norm_eps, cfg->cross_attn_dim);
                    snprintf(skip_names[sp], sizeof(skip_names[sp]), "%s_out", asc);
                } else {
                    snprintf(skip_names[sp], sizeof(skip_names[sp]), "%s", sc);
                }
                skip_chs[sp++] = cur_ch;
            }
            if (b < cfg->num_blocks - 1) {
                char dsc[64], dhp[128];
                snprintf(dsc, sizeof(dsc), "db%d_ds", b);
                hds_appendf(&ds, "  %s: Conv(c=%d, k=3, s=2, p=1)\n", dsc, cur_ch);
                snprintf(dhp, sizeof(dhp), "down_blocks.%d.downsamplers.0.conv.weight", b);
                char dtk[96];
                snprintf(dtk, sizeof(dtk), "%s.weight", dsc);
                hf_add_map_pair(&wm, &aoff, acap, dhp, dtk, TKM_ST_PERMUTE_CONV_OIHW);
                snprintf(dhp, sizeof(dhp), "down_blocks.%d.downsamplers.0.conv.bias", b);
                snprintf(dtk, sizeof(dtk), "%s.bias", dsc);
                hf_add_map_pair(&wm, &aoff, acap, dhp, dtk, TKM_ST_NONE);
                snprintf(skip_names[sp], sizeof(skip_names[sp]), "%s", dsc);
                skip_chs[sp++] = cur_ch;
            }
        }

        /* Mid Block */
        {
            int m_heads = 8, m_hd = cur_ch / 8;
            hf_diff_resolve_heads(cur_ch, cfg->attn_head_spec[cfg->num_blocks - 1], &m_heads, &m_hd);
            hf_diff_emit_resnet2d(&ds, &wm, &aoff, acap, "mid_r0", "mid_block.resnets.0",
                                  cur_ch, cur_ch, cfg->norm_groups, cfg->norm_eps, 1);
            if (cfg->mid_has_attn) {
                hf_diff_emit_unet_attn(&ds, &wm, &aoff, acap, "mid_a0", "mid_block.attentions.0",
                                       cur_ch, m_heads, m_hd,
                                       cfg->transformer_layers_per_block[cfg->num_blocks - 1],
                                       cfg->norm_groups, cfg->norm_eps, cfg->cross_attn_dim);
            }
            hf_diff_emit_resnet2d(&ds, &wm, &aoff, acap, "mid_r1", "mid_block.resnets.1",
                                  cur_ch, cur_ch, cfg->norm_groups, cfg->norm_eps, 1);
        }

        /* Up Blocks */
        for (int b = 0; b < cfg->num_blocks; b++) {
            int rev_b  = cfg->num_blocks - 1 - b;
            int out_ch = cfg->block_out_ch[rev_b];
            int heads = 8, hd = out_ch / 8;
            hf_diff_resolve_heads(out_ch, cfg->attn_head_spec[rev_b], &heads, &hd);
            for (int r = 0; r <= cfg->layers_per_block; r++) {
                sp--;
                hds_appendf(&ds, "  ub%d_cat%d: { cur: Identity, skip: @%s } -> Concat\n",
                            b, r, skip_names[sp]);
                int cat_ch = cur_ch + skip_chs[sp];
                char sc[64], hp[128];
                snprintf(sc, sizeof(sc), "ub%d_r%d", b, r);
                snprintf(hp, sizeof(hp), "up_blocks.%d.resnets.%d", b, r);
                hf_diff_emit_resnet2d(&ds, &wm, &aoff, acap, sc, hp, cat_ch, out_ch,
                                      cfg->norm_groups, cfg->norm_eps, 1);
                cur_ch = out_ch;
                if (cfg->up_has_attn[b]) {
                    char asc[64], ahp[128];
                    snprintf(asc, sizeof(asc), "ub%d_a%d", b, r);
                    snprintf(ahp, sizeof(ahp), "up_blocks.%d.attentions.%d", b, r);
                    hf_diff_emit_unet_attn(&ds, &wm, &aoff, acap, asc, ahp, out_ch, heads, hd,
                                           cfg->transformer_layers_per_block[rev_b],
                                           cfg->norm_groups, cfg->norm_eps, cfg->cross_attn_dim);
                }
            }
            if (b < cfg->num_blocks - 1) {
                char usc[64], uhp[128], utk[96];
                snprintf(usc, sizeof(usc), "ub%d_us", b);
                hds_appendf(&ds, "  %s: Upsample2D(2, mode=nearest) -> Conv(c=%d, k=3, s=1, p=1)\n", usc, cur_ch);
                snprintf(uhp, sizeof(uhp), "up_blocks.%d.upsamplers.0.conv.weight", b);
                snprintf(utk, sizeof(utk), "%s.weight", usc);
                hf_add_map_pair(&wm, &aoff, acap, uhp, utk, TKM_ST_PERMUTE_CONV_OIHW);
                snprintf(uhp, sizeof(uhp), "up_blocks.%d.upsamplers.0.conv.bias", b);
                snprintf(utk, sizeof(utk), "%s.bias", usc);
                hf_add_map_pair(&wm, &aoff, acap, uhp, utk, TKM_ST_NONE);
            }
        }

        hds_appendf(&ds, "  conv_norm_out: GroupNorm(%d, %g) -> SiLU\n", cfg->norm_groups, cfg->norm_eps);
        hds_appendf(&ds, "  conv_out: Conv(c=%d, k=3, s=1, p=1)\n", cfg->out_channels);
        hf_add_map_pair(&wm, &aoff, acap, "conv_norm_out.weight", "conv_norm_out.weight", TKM_ST_NONE);
        hf_add_map_pair(&wm, &aoff, acap, "conv_norm_out.bias",   "conv_norm_out.beta",   TKM_ST_NONE);
        hf_add_map_pair(&wm, &aoff, acap, "conv_out.weight",      "conv_out.weight",      TKM_ST_PERMUTE_CONV_OIHW);
        hf_add_map_pair(&wm, &aoff, acap, "conv_out.bias",        "conv_out.bias",        TKM_ST_NONE);
    } else {
        /* DiTTransformer2DModel */
        snprintf(st_dir, sizeof(st_dir), "%s/transformer", pipe_dir);
        int P = cfg->dit_patch_size > 0 ? cfg->dit_patch_size : 2;
        int D = cfg->dit_heads * cfg->dit_head_dim;
        int grid = lat_h / P;
        hds_appendf(&ds, "  temb: @input -> TimeEmbed(dim=256, max_period=10000) -> FC(%d, bias=true) -> SiLU -> FC(%d, bias=true)\n", D, D);
        hf_add_map_pair(&wm, &aoff, acap, "pos_embed.proj.weight", "patch.weight", TKM_ST_PERMUTE_CONV_OIHW);
        hf_add_map_pair(&wm, &aoff, acap, "pos_embed.proj.bias",   "patch.bias",   TKM_ST_NONE);
        hf_add_map_pair(&wm, &aoff, acap, "adaln_single.emb.timestep_embedder.linear_1.weight", "temb.weight",    TKM_ST_TRANSPOSE_2D);
        hf_add_map_pair(&wm, &aoff, acap, "adaln_single.emb.timestep_embedder.linear_1.bias",   "temb.bias",      TKM_ST_NONE);
        hf_add_map_pair(&wm, &aoff, acap, "adaln_single.emb.timestep_embedder.linear_2.weight", "temb.fc.weight", TKM_ST_TRANSPOSE_2D);
        hf_add_map_pair(&wm, &aoff, acap, "adaln_single.emb.timestep_embedder.linear_2.bias",   "temb.fc.bias",   TKM_ST_NONE);

        hds_appendf(&ds, "  patch: @input -> Conv(c=%d, k=%d, s=%d, p=0) -> PosEmbed2D(grid=%d)\n", D, P, P, grid);
        hf_add_map_pair(&wm, &aoff, acap, "pos_embed.pos_embed", "patch.posembed2d.weight", TKM_ST_NONE);

        for (int l = 0; l < cfg->dit_layers; l++) {
            hds_appendf(&ds, "  b%d_in: Identity\n", l);
            hds_appendf(&ds, "  b%d_sa: { sub: { x: Identity, mod: @temb -> SiLU -> FC(%d) } -> AdaLN(1e-6) -> { q: FC(%d), k: FC(%d), v: FC(%d) } -> GQA(q=%d, kv=%d, d=%d, causal=false) -> FC(%d), g: @temb -> SiLU -> FC(%d) } -> Mul\n",
                        l, 2 * D, D, D, D, cfg->dit_heads, cfg->dit_heads, cfg->dit_head_dim, D, D);
            hds_appendf(&ds, "  b%d_r1: { a: @b%d_in, b: Identity } -> Add\n", l, l);
            if (cfg->cross_attn_dim > 0) {
                hds_appendf(&ds, "  b%d_xa: { b: LN(1e-6) -> CrossGQA(q=%d, kv=%d, d=%d, ctx_dim=%d), s: Identity } -> Add\n",
                            l, cfg->dit_heads, cfg->dit_heads, cfg->dit_head_dim, cfg->cross_attn_dim);
            }
            hds_appendf(&ds, "  b%d_ff: { sub: { x: Identity, mod: @temb -> SiLU -> FC(%d) } -> AdaLN(1e-6) -> FC(%d) -> GELU -> FC(%d), g: @temb -> SiLU -> FC(%d) } -> Mul\n",
                        l, 2 * D, 4 * D, D, D);
            hds_appendf(&ds, "  b%d_r2: { a: @b%d_%s, b: Identity } -> Add\n",
                        l, l, cfg->cross_attn_dim > 0 ? "xa" : "r1");
        }
        int out_p = P * P * cfg->out_channels;
        hds_appendf(&ds, "  hd: { x: Identity, mod: @temb -> SiLU -> FC(%d) } -> AdaLN(1e-6) -> FC(%d) -> Unpatchify(%d)\n",
                    2 * D, out_p, P);
    }

    TkmGraph *g = (TkmGraph*)calloc(1, sizeof(TkmGraph));
    tkm_parse_dsl(g, ds.buf, batch_sz);
    tkm_optimize_and_bind(g);
    tkm_plan_memory_ex(g, 0);
    char *cu = tkm_codegen_cuda_string(g);
    TkmRuntime *rt = tkm_runtime_ignite_inference(g, cu);
    free(cu); tkm_graph_free(g); free(g); free(ds.buf);
    if (!rt) { hf_free_weight_map(&wm); return NULL; }

    int ok = tkm_load_safetensors(rt, st_dir, wm.entries, wm.count);
    if (ok && lora_path && lora_path[0]) {
        tkm_load_lora_safetensors(rt, lora_path, wm.entries, wm.count);
    }
    hf_free_weight_map(&wm);
    if (!ok) { tkm_runtime_free(rt); return NULL; }
    return rt;
}

/* --- 3. Synthesize & Load AutoencoderKL VAE Decoder --- */
static TkmRuntime *hf_diff_load_vae_decoder(const char *pipe_dir, const HfDiffusionConfig *cfg,
                                            int lat_h, int lat_w) {
    if (!cfg->has_vae) return NULL;
    HfDiffStr ds = {0};
    size_t max_e = 512u;
    size_t acap  = max_e * 192u, aoff = 0;
    HfWeightMap wm = {0};
    wm.entries   = (TkmSafetensorMapEntry*)calloc(max_e, sizeof(TkmSafetensorMapEntry));
    wm.str_arena = (char*)malloc(acap);

    hds_appendf(&ds, "input: %dx%dx%d\nflow:\n", lat_h, lat_w, cfg->vae_latent_ch);
    if (cfg->vae_has_post_quant_conv) {
        hds_appendf(&ds, "  pqc: Conv(c=%d, k=1, s=1, p=0)\n", cfg->vae_latent_ch);
        hf_add_map_pair(&wm, &aoff, acap, "post_quant_conv.weight", "pqc.weight", TKM_ST_PERMUTE_CONV_OIHW);
        hf_add_map_pair(&wm, &aoff, acap, "post_quant_conv.bias",   "pqc.bias",   TKM_ST_NONE);
    }

    int cur_ch = cfg->vae_block_ch[cfg->vae_num_blocks - 1];
    hds_appendf(&ds, "  cin: Conv(c=%d, k=3, s=1, p=1)\n", cur_ch);
    hf_add_map_pair(&wm, &aoff, acap, "decoder.conv_in.weight", "cin.weight", TKM_ST_PERMUTE_CONV_OIHW);
    hf_add_map_pair(&wm, &aoff, acap, "decoder.conv_in.bias",   "cin.bias",   TKM_ST_NONE);

    hf_diff_emit_resnet2d(&ds, &wm, &aoff, acap, "mid_r0", "decoder.mid_block.resnets.0",
                          cur_ch, cur_ch, cfg->vae_norm_groups, cfg->vae_norm_eps, 0);

    /* Mid-block single-head spatial self-attention (hd = cur_ch, e.g. 512) */
    hds_appendf(&ds, "  mid_att: {\n");
    hds_appendf(&ds, "    b: GroupNorm(%d, %g) -> { q: FC(%d, bias=true), k: FC(%d, bias=true), v: FC(%d, bias=true) } -> GQA(q=1, kv=1, d=%d, causal=false) -> FC(%d, bias=true)\n",
                cfg->vae_norm_groups, cfg->vae_norm_eps, cur_ch, cur_ch, cur_ch, cur_ch, cur_ch);
    hds_appendf(&ds, "    s: Identity\n  } -> Add\n");

    hf_add_map_pair(&wm, &aoff, acap, "decoder.mid_block.attentions.0.group_norm.weight", "mid_att.b.weight", TKM_ST_NONE);
    hf_add_map_pair(&wm, &aoff, acap, "decoder.mid_block.attentions.0.group_norm.bias",   "mid_att.b.beta",   TKM_ST_NONE);

    char vdir[768];
    snprintf(vdir, sizeof(vdir), "%s/vae", pipe_dir);
    int vae_new_keys = hf_diff_st_has_tensor(vdir, "decoder.mid_block.attentions.0.to_q.weight");
    const char *vq[3] = {
        vae_new_keys ? "to_q" : "query",
        vae_new_keys ? "to_k" : "key",
        vae_new_keys ? "to_v" : "value"
    };
    const char *vo = vae_new_keys ? "to_out.0" : "proj_attn";
    const char *tq[3] = { "q", "k", "v" };
    for (int s = 0; s < 3; s++) {
        char hk[256], tk[256];
        snprintf(hk, sizeof(hk), "decoder.mid_block.attentions.0.%s.weight", vq[s]);
        snprintf(tk, sizeof(tk), "mid_att.b.%s.weight", tq[s]);
        hf_add_map_pair(&wm, &aoff, acap, hk, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hk, sizeof(hk), "decoder.mid_block.attentions.0.%s.bias", vq[s]);
        snprintf(tk, sizeof(tk), "mid_att.b.%s.bias", tq[s]);
        hf_add_map_pair(&wm, &aoff, acap, hk, tk, TKM_ST_NONE);
    }
    {
        char hk[256];
        snprintf(hk, sizeof(hk), "decoder.mid_block.attentions.0.%s.weight", vo);
        hf_add_map_pair(&wm, &aoff, acap, hk, "mid_att.b.fc.weight", TKM_ST_TRANSPOSE_2D);
        snprintf(hk, sizeof(hk), "decoder.mid_block.attentions.0.%s.bias", vo);
        hf_add_map_pair(&wm, &aoff, acap, hk, "mid_att.b.fc.bias",   TKM_ST_NONE);
    }

    hf_diff_emit_resnet2d(&ds, &wm, &aoff, acap, "mid_r1", "decoder.mid_block.resnets.1",
                          cur_ch, cur_ch, cfg->vae_norm_groups, cfg->vae_norm_eps, 0);

    for (int b = 0; b < cfg->vae_num_blocks; b++) {
        int out_ch = cfg->vae_block_ch[cfg->vae_num_blocks - 1 - b];
        for (int r = 0; r <= cfg->vae_layers_per_block; r++) {
            char sc[64], hp[128];
            snprintf(sc, sizeof(sc), "vub%d_r%d", b, r);
            snprintf(hp, sizeof(hp), "decoder.up_blocks.%d.resnets.%d", b, r);
            hf_diff_emit_resnet2d(&ds, &wm, &aoff, acap, sc, hp, cur_ch, out_ch,
                                  cfg->vae_norm_groups, cfg->vae_norm_eps, 0);
            cur_ch = out_ch;
        }
        if (b < cfg->vae_num_blocks - 1) {
            char usc[64], uhp[128], utk[96];
            snprintf(usc, sizeof(usc), "vub%d_us", b);
            hds_appendf(&ds, "  %s: Upsample2D(2, mode=nearest) -> Conv(c=%d, k=3, s=1, p=1)\n", usc, cur_ch);
            snprintf(uhp, sizeof(uhp), "decoder.up_blocks.%d.upsamplers.0.conv.weight", b);
            snprintf(utk, sizeof(utk), "%s.weight", usc);
            hf_add_map_pair(&wm, &aoff, acap, uhp, utk, TKM_ST_PERMUTE_CONV_OIHW);
            snprintf(uhp, sizeof(uhp), "decoder.up_blocks.%d.upsamplers.0.conv.bias", b);
            snprintf(utk, sizeof(utk), "%s.bias", usc);
            hf_add_map_pair(&wm, &aoff, acap, uhp, utk, TKM_ST_NONE);
        }
    }

    hds_appendf(&ds, "  vnorm_out: GroupNorm(%d, %g) -> SiLU\n", cfg->vae_norm_groups, cfg->vae_norm_eps);
    hds_appendf(&ds, "  vconv_out: Conv(c=%d, k=3, s=1, p=1)\n", cfg->vae_out_ch);
    hf_add_map_pair(&wm, &aoff, acap, "decoder.conv_norm_out.weight", "vnorm_out.weight", TKM_ST_NONE);
    hf_add_map_pair(&wm, &aoff, acap, "decoder.conv_norm_out.bias",   "vnorm_out.beta",   TKM_ST_NONE);
    hf_add_map_pair(&wm, &aoff, acap, "decoder.conv_out.weight",      "vconv_out.weight", TKM_ST_PERMUTE_CONV_OIHW);
    hf_add_map_pair(&wm, &aoff, acap, "decoder.conv_out.bias",        "vconv_out.bias",   TKM_ST_NONE);

    TkmGraph *g = (TkmGraph*)calloc(1, sizeof(TkmGraph));
    tkm_parse_dsl(g, ds.buf, 1);
    tkm_optimize_and_bind(g);
    tkm_plan_memory_ex(g, 0);
    char *cu = tkm_codegen_cuda_string(g);
    TkmRuntime *rt = tkm_runtime_ignite_inference(g, cu);
    free(cu); tkm_graph_free(g); free(g); free(ds.buf);
    if (!rt) { hf_free_weight_map(&wm); return NULL; }

    int ok = tkm_load_safetensors(rt, vdir, wm.entries, wm.count);
    hf_free_weight_map(&wm);
    if (!ok) { tkm_runtime_free(rt); return NULL; }
    return rt;
}

static uint64_t hf_clip_fnv1a(const char *s, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)(unsigned char)s[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static void hf_clip_bpe_free(HfClipBpe *b) {
    if (!b) return;
    free(b->v_hashes); free(b->v_keys); free(b->v_ids);
    free(b->m_hashes); free(b->m_pairs); free(b->m_ranks);
    free(b->arena);
    free(b);
}

static size_t hf_clip_unescape_json_str(const char **pp, char *dst, size_t cap) {
    const char *p = *pp;
    if (*p != '"') return 0;
    p++;
    size_t o = 0;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) {
            p++;
            if (*p == 'u' && isxdigit((unsigned char)p[1]) && isxdigit((unsigned char)p[2]) &&
                isxdigit((unsigned char)p[3]) && isxdigit((unsigned char)p[4])) {
                char hx[5] = { p[1], p[2], p[3], p[4], 0 };
                uint32_t cp = (uint32_t)strtoul(hx, NULL, 16);
                p += 5;
                if (cp < 0x80u) {
                    if (o + 1 < cap) dst[o++] = (char)cp;
                } else if (cp < 0x800u) {
                    if (o + 2 < cap) {
                        dst[o++] = (char)(0xC0u | (cp >> 6));
                        dst[o++] = (char)(0x80u | (cp & 0x3Fu));
                    }
                } else {
                    if (o + 3 < cap) {
                        dst[o++] = (char)(0xE0u | (cp >> 12));
                        dst[o++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
                        dst[o++] = (char)(0x80u | (cp & 0x3Fu));
                    }
                }
                continue;
            }
            char c = *p++;
            if (c == 'n') c = '\n';
            else if (c == 'r') c = '\r';
            else if (c == 't') c = '\t';
            if (o + 1 < cap) dst[o++] = c;
        } else {
            if (o + 1 < cap) dst[o++] = *p;
            p++;
        }
    }
    if (*p == '"') p++;
    dst[o] = '\0';
    *pp = p;
    return o;
}

static HfClipBpe *hf_clip_bpe_load(const char *tok_dir) {
    char vpath[1024], mpath[1024];
    snprintf(vpath, sizeof(vpath), "%s/vocab.json", tok_dir);
    snprintf(mpath, sizeof(mpath), "%s/merges.txt", tok_dir);
    size_t vsz = 0, msz = 0;
    char *vtxt = hf_read_whole_text(vpath, &vsz);
    char *mtxt = hf_read_whole_text(mpath, &msz);
    if (!vtxt || !mtxt) { free(vtxt); free(mtxt); return NULL; }

    HfClipBpe *b = (HfClipBpe*)calloc(1, sizeof(HfClipBpe));
    b->v_cap = 131072u;
    b->m_cap = 131072u;
    b->v_hashes = (uint64_t*)calloc(b->v_cap, sizeof(uint64_t));
    b->v_keys   = (char**)calloc(b->v_cap, sizeof(char*));
    b->v_ids    = (int32_t*)calloc(b->v_cap, sizeof(int32_t));
    b->m_hashes = (uint64_t*)calloc(b->m_cap, sizeof(uint64_t));
    b->m_pairs  = (char**)calloc(b->m_cap, sizeof(char*));
    b->m_ranks  = (int32_t*)calloc(b->m_cap, sizeof(int32_t));
    size_t acap = vsz + msz + 262144u, aoff = 0;
    b->arena    = (char*)malloc(acap);
    b->lowercase = 1;

    /* Parse vocab.json: {"tok": id, ...} */
    const char *p = vtxt;
    while (*p) {
        while (*p && *p != '"') p++;
        if (!*p) break;
        char kbuf[512];
        size_t kl = hf_clip_unescape_json_str(&p, kbuf, sizeof(kbuf));
        while (*p && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ':')) p++;
        char *endp = NULL;
        long id = strtol(p, &endp, 10);
        if (endp && endp != p && aoff + kl + 1 < acap) {
            char *ks = b->arena + aoff;
            memcpy(ks, kbuf, kl + 1);
            aoff += kl + 1;
            uint64_t h = hf_clip_fnv1a(ks, kl);
            size_t sl = (size_t)(h & (b->v_cap - 1u));
            while (b->v_hashes[sl] != 0) sl = (sl + 1u) & (b->v_cap - 1u);
            b->v_hashes[sl] = h;
            b->v_keys[sl]   = ks;
            b->v_ids[sl]    = (int32_t)id;
            p = endp;
        }
    }

    /* Parse merges.txt: skip #version line, then "<a_tok> <b_tok>" with tab separator in table */
    int32_t rank = 0;
    const char *mp = mtxt;
    while (*mp) {
        const char *le = mp;
        while (*le && *le != '\n' && *le != '\r') le++;
        size_t ll = (size_t)(le - mp);
        if (ll > 0 && mp[0] != '#') {
            const char *sp = NULL;
            for (size_t i = 0; i < ll; i++) {
                if (mp[i] == ' ') { sp = mp + i; break; }
            }
            if (sp && sp > mp && (size_t)(le - (sp + 1)) > 0 && aoff + ll + 2 < acap) {
                size_t l1 = (size_t)(sp - mp);
                size_t l2 = (size_t)(le - (sp + 1));
                char *ps = b->arena + aoff;
                memcpy(ps, mp, l1);
                ps[l1] = '\t';
                memcpy(ps + l1 + 1, sp + 1, l2);
                ps[l1 + 1 + l2] = '\0';
                size_t pl = l1 + 1 + l2;
                aoff += pl + 1;
                uint64_t h = hf_clip_fnv1a(ps, pl);
                size_t sl = (size_t)(h & (b->m_cap - 1u));
                while (b->m_hashes[sl] != 0) sl = (sl + 1u) & (b->m_cap - 1u);
                b->m_hashes[sl] = h;
                b->m_pairs[sl]  = ps;
                b->m_ranks[sl]  = rank++;
            }
        }
        mp = le;
        while (*mp == '\r' || *mp == '\n') mp++;
    }
    free(vtxt);
    free(mtxt);
    return b;
}

static int32_t hf_clip_vocab_lookup(const HfClipBpe *b, const char *s, int32_t unk_id) {
    size_t l = strlen(s);
    uint64_t h = hf_clip_fnv1a(s, l);
    size_t sl = (size_t)(h & (b->v_cap - 1u));
    while (b->v_hashes[sl] != 0) {
        if (b->v_hashes[sl] == h && !strcmp(b->v_keys[sl], s)) return b->v_ids[sl];
        sl = (sl + 1u) & (b->v_cap - 1u);
    }
    return unk_id;
}

static int32_t hf_clip_merge_rank(const HfClipBpe *b, const char *a, const char *c) {
    char pair[512];
    int n = snprintf(pair, sizeof(pair), "%s\t%s", a, c);
    if (n <= 0 || (size_t)n >= sizeof(pair)) return 0x7fffffff;
    uint64_t h = hf_clip_fnv1a(pair, (size_t)n);
    size_t sl = (size_t)(h & (b->m_cap - 1u));
    while (b->m_hashes[sl] != 0) {
        if (b->m_hashes[sl] == h && !strcmp(b->m_pairs[sl], pair)) return b->m_ranks[sl];
        sl = (sl + 1u) & (b->m_cap - 1u);
    }
    return 0x7fffffff;
}

static size_t hf_clip_bpe_encode(const HfClipBpe *b, const char *text, int32_t unk_id,
                                 int32_t *out_ids, size_t max_out) {
    if (!b || !text || !out_ids || max_out == 0) return 0;
    size_t out_n = 0;
    const unsigned char *p = (const unsigned char*)text;
    while (*p && out_n < max_out) {
        while (*p && isspace(*p)) p++;
        if (!*p) break;

        char syms[128][128];
        int n_syms = 0;
        if (isalnum(*p)) {
            while (*p && isalnum(*p) && n_syms < 127) {
                char c = (char)(b->lowercase ? tolower(*p) : *p);
                syms[n_syms][0] = c;
                syms[n_syms][1] = '\0';
                n_syms++;
                p++;
            }
        } else if (*p < 0x80u) {
            syms[0][0] = (char)*p++;
            syms[0][1] = '\0';
            n_syms = 1;
        } else {
            /* Copy single UTF-8 codepoint */
            int ulen = (*p >= 0xF0u) ? 4 : ((*p >= 0xE0u) ? 3 : 2);
            int k = 0;
            while (*p && k < ulen) syms[0][k++] = (char)*p++;
            syms[0][k] = '\0';
            n_syms = 1;
        }
        if (n_syms <= 0) continue;
        strncat(syms[n_syms - 1], "</w>", sizeof(syms[0]) - strlen(syms[n_syms - 1]) - 1);

        while (n_syms > 1) {
            int best_i = -1;
            int32_t best_r = 0x7fffffff;
            for (int i = 0; i < n_syms - 1; i++) {
                int32_t r = hf_clip_merge_rank(b, syms[i], syms[i + 1]);
                if (r < best_r) { best_r = r; best_i = i; }
            }
            if (best_i < 0) break;
            char merged[256];
            snprintf(merged, sizeof(merged), "%s%s", syms[best_i], syms[best_i + 1]);
            memcpy(syms[best_i], merged, sizeof(syms[0]) - 1);
            syms[best_i][sizeof(syms[0]) - 1] = '\0';
            for (int j = best_i + 1; j < n_syms - 1; j++) {
                memcpy(syms[j], syms[j + 1], sizeof(syms[0]));
            }
            n_syms--;
        }

        for (int i = 0; i < n_syms && out_n < max_out; i++) {
            out_ids[out_n++] = hf_clip_vocab_lookup(b, syms[i], unk_id);
        }
    }
    return out_n;
}

static void hf_diff_encode_prompt_tokens(const HfDiffusionPipeline *p, const char *text, int32_t *out_ids) {
    int L = p->cfg.text_max_pos > 0 ? p->cfg.text_max_pos : 77;
    for (int i = 0; i < L; i++) out_ids[i] = p->cfg.pad_token_id;
    out_ids[0] = p->cfg.bos_token_id;
    int pos = 1;
    if (text && text[0] && L > 2) {
        size_t tmp_cap = (size_t)L > 256u ? (size_t)L : 256u;
        int32_t *tmp = (int32_t*)malloc(tmp_cap * sizeof(int32_t));
        if (tmp) {
            size_t n = 0;
            if (p->clip_bpe) {
                n = hf_clip_bpe_encode(p->clip_bpe, text, p->cfg.eos_token_id, tmp, tmp_cap);
            } else if (p->tok) {
                n = tkm_tokenizer_encode(p->tok, text, 0, 0, tmp, tmp_cap);
            }
            for (size_t i = 0; i < n && pos < L - 1; i++) {
                out_ids[pos++] = tmp[i];
            }
            free(tmp);
        }
    }
    if (pos < L) out_ids[pos] = p->cfg.eos_token_id;
}

static void hf_diffusion_pipeline_free(HfDiffusionPipeline *p);

static int hf_diffusion_pipeline_init(HfDiffusionPipeline *p, const char *pipe_dir,
                                      int img_w, int img_h, const char *quant_str,
                                      int group_size, const char *lora_path, int low_vram) {
    if (!p || !pipe_dir) return 0;
    memset(p, 0, sizeof(*p));
    if (img_w > HF_DIFF_MAX_IMAGE_DIM || img_h > HF_DIFF_MAX_IMAGE_DIM) {
        fprintf(stderr, "[hf_diffusion] Requested image size (%dx%d) exceeds max supported %d\n",
                img_w, img_h, HF_DIFF_MAX_IMAGE_DIM);
        return 0;
    }
    snprintf(p->pipeline_dir, sizeof(p->pipeline_dir), "%s", pipe_dir);
    if (lora_path) snprintf(p->lora_path, sizeof(p->lora_path), "%s", lora_path);
    p->low_vram = low_vram;

    if (!hf_diffusion_inspect_dir(pipe_dir, &p->cfg)) return 0;
    if (quant_str) {
        if (!strcmp(quant_str, "w4a16") || !strcmp(quant_str, "int4")) p->cfg.quant_mode = TKM_QUANT_W4A16;
        else if (!strcmp(quant_str, "w8a16") || !strcmp(quant_str, "int8")) p->cfg.quant_mode = TKM_QUANT_W8A16;
    }
    if (group_size > 0) p->cfg.quant_group_size = group_size;

    int def_px = p->cfg.sample_size * 8;
    if (def_px < HF_DIFF_MIN_IMAGE_DIM) def_px = 512;
    if (def_px > HF_DIFF_MAX_IMAGE_DIM) def_px = HF_DIFF_MAX_IMAGE_DIM;
    p->img_w = (img_w > 0) ? ((img_w / 64) * 64) : def_px;
    p->img_h = (img_h > 0) ? ((img_h / 64) * 64) : def_px;
    if (p->img_w < HF_DIFF_MIN_IMAGE_DIM) p->img_w = HF_DIFF_MIN_IMAGE_DIM;
    if (p->img_h < HF_DIFF_MIN_IMAGE_DIM) p->img_h = HF_DIFF_MIN_IMAGE_DIM;

    if (p->cfg.has_text_encoder) {
        char tok_dir[768];
        snprintf(tok_dir, sizeof(tok_dir), "%s/tokenizer", pipe_dir);
        p->clip_bpe = hf_clip_bpe_load(tok_dir);
        if (!p->clip_bpe) p->tok = hf_load_tokenizer_auto(tok_dir);
    }

    if (!low_vram) {
        int lat_h = p->img_h / 8, lat_w = p->img_w / 8;
        if (p->cfg.has_text_encoder) {
            p->txt_rt = hf_diff_load_clip_text(pipe_dir, &p->cfg);
            if (!p->txt_rt) { hf_diffusion_pipeline_free(p); return 0; }
        }
        p->denoise_batch = 2;
        p->denoise_rt = hf_diff_load_denoiser(pipe_dir, &p->cfg, lat_h, lat_w, 2, p->lora_path);
        if (!p->denoise_rt) { hf_diffusion_pipeline_free(p); return 0; }
        p->denoise_w = p->img_w;
        p->denoise_h = p->img_h;
        if (p->cfg.has_vae) {
            p->vae_rt = hf_diff_load_vae_decoder(pipe_dir, &p->cfg, lat_h, lat_w);
            if (!p->vae_rt) { hf_diffusion_pipeline_free(p); return 0; }
            p->vae_w = p->img_w;
            p->vae_h = p->img_h;
        }
    }
    return 1;
}

static void hf_diffusion_pipeline_free(HfDiffusionPipeline *p) {
    if (!p) return;
    if (p->txt_rt)     tkm_runtime_free(p->txt_rt);
    if (p->denoise_rt) tkm_runtime_free(p->denoise_rt);
    if (p->vae_rt)     tkm_runtime_free(p->vae_rt);
    if (p->clip_bpe)   hf_clip_bpe_free(p->clip_bpe);
    if (p->tok)        tkm_tokenizer_free(p->tok);
    memset(p, 0, sizeof(*p));
}

static int hf_diffusion_generate_image(
    HfDiffusionPipeline   *p,
    const char            *prompt,
    const char            *neg_prompt,
    int                    req_w,
    int                    req_h,
    int                    steps,
    float                  guidance_scale,
    TkmDiffusionSchedType  sched_type,
    uint64_t               seed,
    TkmImage              *out_img) {
    if (!p || !out_img) return 0;
    if (req_w > HF_DIFF_MAX_IMAGE_DIM || req_h > HF_DIFF_MAX_IMAGE_DIM) return 0;
    int img_w = (req_w > 0) ? ((req_w / 64) * 64) : p->img_w;
    int img_h = (req_h > 0) ? ((req_h / 64) * 64) : p->img_h;
    if (img_w < HF_DIFF_MIN_IMAGE_DIM) img_w = HF_DIFF_MIN_IMAGE_DIM;
    if (img_h < HF_DIFF_MIN_IMAGE_DIM) img_h = HF_DIFF_MIN_IMAGE_DIM;
    if (img_w > HF_DIFF_MAX_IMAGE_DIM || img_h > HF_DIFF_MAX_IMAGE_DIM) return 0;
    int lat_h = img_h / 8, lat_w = img_w / 8;

    int use_cfg = (guidance_scale > 1.0001f) ? 1 : 0;
    int need_b  = use_cfg ? 2 : 1;

    /* Stage 1: CLIP Prompt Encoding */
    float *ctx_embeds = NULL;
    int seq_l = p->cfg.text_max_pos > 0 ? p->cfg.text_max_pos : 77;
    int ctx_d = p->cfg.text_hidden_size;
    if (p->cfg.has_text_encoder && ctx_d > 0) {
        TkmRuntime *trt = p->txt_rt ? p->txt_rt : hf_diff_load_clip_text(p->pipeline_dir, &p->cfg);
        if (!trt) return 0;
        ctx_embeds = (float*)calloc((size_t)need_b * (size_t)seq_l * (size_t)ctx_d, sizeof(float));
        int32_t *ids = (int32_t*)calloc((size_t)seq_l, sizeof(int32_t));
        if (!ctx_embeds || !ids) {
            free(ctx_embeds);
            free(ids);
            if (!p->txt_rt) tkm_runtime_free(trt);
            return 0;
        }
        if (use_cfg) {
            hf_diff_encode_prompt_tokens(p, neg_prompt ? neg_prompt : "", ids);
            tkm_runtime_forward_tokens(trt, ids, ctx_embeds, (size_t)seq_l * (size_t)ctx_d);
            hf_diff_encode_prompt_tokens(p, prompt ? prompt : "", ids);
            tkm_runtime_forward_tokens(trt, ids, ctx_embeds + (size_t)seq_l * (size_t)ctx_d,
                                       (size_t)seq_l * (size_t)ctx_d);
        } else {
            hf_diff_encode_prompt_tokens(p, prompt ? prompt : "", ids);
            tkm_runtime_forward_tokens(trt, ids, ctx_embeds, (size_t)seq_l * (size_t)ctx_d);
        }
        free(ids);
        if (!p->txt_rt) tkm_runtime_free(trt);
    }

    /* Stage 2: Iterative Latent Denoising */
    int rebuild_denoise = (p->low_vram || !p->denoise_rt || p->denoise_batch != need_b ||
                           img_w != p->denoise_w || img_h != p->denoise_h);
    TkmRuntime *drt = p->denoise_rt;
    if (rebuild_denoise) {
        if (p->denoise_rt) {
            tkm_runtime_free(p->denoise_rt);
            p->denoise_rt = NULL;
            p->denoise_w  = 0;
            p->denoise_h  = 0;
        }
        drt = hf_diff_load_denoiser(p->pipeline_dir, &p->cfg, lat_h, lat_w, need_b, p->lora_path);
        if (!drt) { free(ctx_embeds); return 0; }
        if (!p->low_vram) {
            p->denoise_rt    = drt;
            p->denoise_batch = need_b;
            p->denoise_w     = img_w;
            p->denoise_h     = img_h;
            p->img_w         = img_w;
            p->img_h         = img_h;
        }
    }

    if (ctx_embeds && p->cfg.cross_attn_dim > 0) {
        tkm_runtime_set_cross_context(drt, ctx_embeds, seq_l, ctx_d);
    }
    free(ctx_embeds);

    size_t lat_elems = (size_t)lat_h * (size_t)lat_w * (size_t)p->cfg.out_channels;
    float *latents = (float*)calloc(lat_elems, sizeof(float));

    TkmDiffusionCfg dcfg = tkm_diffusion_cfg_default();
    dcfg.sched_type          = sched_type;
    dcfg.pred_type           = p->cfg.pred_type;
    dcfg.num_train_timesteps = p->cfg.num_train_timesteps;
    dcfg.num_infer_steps     = (steps > 0) ? steps : 20;
    dcfg.beta_start          = p->cfg.beta_start;
    dcfg.beta_end            = p->cfg.beta_end;
    dcfg.scaled_linear_betas = p->cfg.scaled_linear_betas;
    dcfg.guidance_scale      = guidance_scale;
    dcfg.seed                = seed;

    int ok_samp = tkm_runtime_sample_diffusion(drt, &dcfg, NULL, latents, lat_elems);
    if (p->low_vram) tkm_runtime_free(drt);
    if (!ok_samp) { free(latents); return 0; }

    /* Stage 3: AutoencoderKL VAE Decode */
    if (p->cfg.has_vae) {
        float inv_sc = (p->cfg.vae_scaling_factor > 0.0f) ? (1.0f / p->cfg.vae_scaling_factor) : (1.0f / 0.18215f);
        for (size_t i = 0; i < lat_elems; i++) {
            latents[i] = latents[i] * inv_sc + p->cfg.vae_shift_factor;
        }
        TkmRuntime *vrt = p->vae_rt;
        int rebuild_vae = (p->low_vram || !vrt || img_w != p->vae_w || img_h != p->vae_h);
        if (rebuild_vae) {
            if (p->vae_rt) {
                tkm_runtime_free(p->vae_rt);
                p->vae_rt = NULL;
                p->vae_w  = 0;
                p->vae_h  = 0;
            }
            vrt = hf_diff_load_vae_decoder(p->pipeline_dir, &p->cfg, lat_h, lat_w);
            if (!vrt) { free(latents); return 0; }
            if (!p->low_vram) {
                p->vae_rt = vrt;
                p->vae_w  = img_w;
                p->vae_h  = img_h;
            }
        }
        size_t rgb_elems = (size_t)img_h * (size_t)img_w * 3u;
        float *rgb_nhwc = (float*)malloc(rgb_elems * sizeof(float));
        if (!rgb_nhwc) {
            if (p->low_vram) tkm_runtime_free(vrt);
            free(latents);
            return 0;
        }
        size_t got = tkm_runtime_forward(vrt, latents, rgb_nhwc, rgb_elems);
        if (p->low_vram) tkm_runtime_free(vrt);
        free(latents);
        if (got != rgb_elems) { free(rgb_nhwc); return 0; }
        int ok_img = tkm_image_from_float_nhwc(rgb_nhwc, img_w, img_h, NULL, NULL, out_img);
        free(rgb_nhwc);
        return ok_img;
    }

    int ok_img = tkm_image_from_float_nhwc(latents, lat_w, lat_h, NULL, NULL, out_img);
    free(latents);
    return ok_img;
}

#endif /* TKM_HF_DIFFUSION_COMMON_H */
