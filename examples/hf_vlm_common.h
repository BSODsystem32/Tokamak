// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32
// Shared Vision-Language Model (SmolVLM / Idefics3) config, DSL synthesizer & image encoder helpers.

#ifndef TKM_HF_VLM_COMMON_H
#define TKM_HF_VLM_COMMON_H

#include "hf_common.h"
#include "tkm_image.h"

typedef struct {
    int          has_vision;
    int          image_size;
    int          patch_size;
    int          num_channels;
    int          vision_hidden;
    int          vision_interm;
    int          vision_layers;
    int          vision_heads;
    int          vision_head_dim;
    float        layer_norm_eps;
    int          scale_factor;
    int          text_hidden;
    int32_t      image_token_id;
    int          image_seq_len;
    int          max_longest_edge;
    TkmQuantType quant_mode;
    int          quant_group_size;
} HfVisionConfig;

static int hf_parse_vision_config(const char *config_path, const HfModelConfig *mcfg, HfVisionConfig *vcfg) {
    memset(vcfg, 0, sizeof(*vcfg));
    char *json = hf_read_whole_text(config_path, NULL);
    if (!json) return 0;

    const char *vc = hf_find_json_key_val(json, "vision_config");
    if (!vc || *vc != '{') {
        free(json);
        return 0;
    }
    const char *vc_end = hf_find_json_obj_end(vc);
    if (!vc_end) {
        free(json);
        return 0;
    }
    size_t vlen = (size_t)(vc_end - vc + 1);
    char *vsub = (char*)malloc(vlen + 1);
    if (!vsub) {
        free(json);
        return 0;
    }
    memcpy(vsub, vc, vlen);
    vsub[vlen] = '\0';

    vcfg->has_vision       = 1;
    vcfg->image_size       = hf_json_get_int(vsub, "image_size", 512);
    vcfg->patch_size       = hf_json_get_int(vsub, "patch_size", 16);
    vcfg->num_channels     = hf_json_get_int(vsub, "num_channels", 3);
    vcfg->vision_hidden    = hf_json_get_int(vsub, "hidden_size", 768);
    vcfg->vision_interm    = hf_json_get_int(vsub, "intermediate_size", 3072);
    vcfg->vision_layers    = hf_json_get_int(vsub, "num_hidden_layers", 12);
    vcfg->vision_heads     = hf_json_get_int(vsub, "num_attention_heads", 12);
    vcfg->vision_head_dim  = (vcfg->vision_heads > 0) ? (vcfg->vision_hidden / vcfg->vision_heads) : 64;
    vcfg->layer_norm_eps   = hf_json_get_float(vsub, "layer_norm_eps", 1e-6f);
    vcfg->max_longest_edge = vcfg->image_size * 4;

    const char *mis = hf_find_json_key_val(vsub, "max_image_size");
    if (mis && *mis == '{') {
        int le = hf_json_get_int(mis, "longest_edge", 0);
        if (le > 0) vcfg->image_size = le;
    }
    const char *sz = hf_find_json_key_val(vsub, "size");
    if (sz && *sz == '{') {
        int le = hf_json_get_int(sz, "longest_edge", 0);
        if (le > 0) vcfg->max_longest_edge = le;
    }

    vcfg->scale_factor   = hf_json_get_int(json, "scale_factor", 0);
    if (vcfg->scale_factor <= 0) vcfg->scale_factor = hf_json_get_int(json, "pixel_shuffle_factor", 4);
    vcfg->image_token_id = (int32_t)hf_json_get_int(json, "image_token_id", 49190);
    vcfg->text_hidden    = mcfg ? mcfg->hidden_size : 576;
    vcfg->quant_mode     = mcfg ? mcfg->quant_mode : TKM_QUANT_NONE;
    vcfg->quant_group_size = mcfg ? mcfg->quant_group_size : 64;

    int grid = (vcfg->patch_size > 0) ? (vcfg->image_size / vcfg->patch_size) : 32;
    int sf   = (vcfg->scale_factor > 0) ? vcfg->scale_factor : 1;
    vcfg->image_seq_len = (grid * grid) / (sf * sf);

    free(vsub);
    free(json);
    return (vcfg->vision_hidden > 0 && vcfg->vision_layers > 0 && vcfg->image_seq_len > 0);
}

static char *hf_synthesize_vision_tkm_dsl(const HfVisionConfig *vcfg) {
    int grid = vcfg->image_size / vcfg->patch_size;
    int gs = (vcfg->quant_group_size > 0) ? vcfg->quant_group_size : 64;
    int proj_in = vcfg->vision_hidden * vcfg->scale_factor * vcfg->scale_factor;
    while (gs > 8 && ((vcfg->vision_hidden % gs) != 0 || (vcfg->vision_interm % gs) != 0 ||
                      (proj_in % gs) != 0)) {
        gs /= 2;
    }

    char quant_line[64] = "";
    if (vcfg->quant_mode == TKM_QUANT_W4A16) {
        snprintf(quant_line, sizeof(quant_line), "quant: w4a16(group=%d)\n", gs);
    } else if (vcfg->quant_mode == TKM_QUANT_W8A16) {
        snprintf(quant_line, sizeof(quant_line), "quant: w8a16(group=%d)\n", gs);
    }

    size_t cap = 4096;
    char *dsl = (char*)malloc(cap);
    if (!dsl) return NULL;
    snprintf(dsl, cap,
        "# Auto-synthesized Vision+Connector by Tokamak v8.0.0 (%dx%d -> grid=%d, shuffle=%dx, %dL)\n"
        "input: %dx%dx%d\n"
        "prng: pcg32\n"
        "%s\n"
        "flow:\n"
        "  patch: Conv(c=%d, k=%d, s=%d, p=0, bias=true)\n"
        "  pos: PosEmbed2D(grid=%d, mode=bucket)\n"
        "  enc x %d: {\n"
        "    attn: {\n"
        "      branch: LN(%.8g) -> {\n"
        "        q: FC(%d, bias=true)\n"
        "        k: FC(%d, bias=true)\n"
        "        v: FC(%d, bias=true)\n"
        "      } -> GQA(q=%d, kv=%d, d=%d, causal=false) -> FC(%d, bias=true)\n"
        "      skip: Identity\n"
        "    } -> Add\n"
        "    ffn: {\n"
        "      branch: LN(%.8g) -> FC(%d, bias=true) -> GELU -> FC(%d, bias=true)\n"
        "      skip: Identity\n"
        "    } -> Add\n"
        "  }\n"
        "  norm: LN(%.8g)\n"
        "  shuf: PixelShuffle(%d)\n"
        "  proj: FC(%d, bias=false)\n",
        vcfg->image_size, vcfg->image_size, grid, vcfg->scale_factor, vcfg->vision_layers,
        vcfg->image_size, vcfg->image_size, vcfg->num_channels,
        quant_line,
        vcfg->vision_hidden, vcfg->patch_size, vcfg->patch_size,
        grid,
        vcfg->vision_layers,
        vcfg->layer_norm_eps,
        vcfg->vision_hidden, vcfg->vision_hidden, vcfg->vision_hidden,
        vcfg->vision_heads, vcfg->vision_heads, vcfg->vision_head_dim,
        vcfg->vision_hidden,
        vcfg->layer_norm_eps, vcfg->vision_interm, vcfg->vision_hidden,
        vcfg->layer_norm_eps,
        vcfg->scale_factor,
        vcfg->text_hidden);
    return dsl;
}

static HfWeightMap hf_build_vision_weight_map(const HfVisionConfig *vcfg) {
    HfWeightMap m;
    memset(&m, 0, sizeof(m));
    size_t max_entries = (size_t)vcfg->vision_layers * 20 + 16;
    size_t arena_cap   = max_entries * 224;
    m.entries   = (TkmSafetensorMapEntry*)calloc(max_entries, sizeof(TkmSafetensorMapEntry));
    m.str_arena = (char*)malloc(arena_cap);
    size_t off  = 0;

    hf_add_map_pair(&m, &off, arena_cap, "model.vision_model.embeddings.patch_embedding.weight",    "patch.weight", TKM_ST_PERMUTE_CONV_OIHW);
    hf_add_map_pair(&m, &off, arena_cap, "model.vision_model.embeddings.patch_embedding.bias",      "patch.bias",   TKM_ST_NONE);
    hf_add_map_pair(&m, &off, arena_cap, "model.vision_model.embeddings.position_embedding.weight", "pos.weight",   TKM_ST_NONE);
    hf_add_map_pair(&m, &off, arena_cap, "model.vision_model.post_layernorm.weight",                "norm.weight",  TKM_ST_NONE);
    hf_add_map_pair(&m, &off, arena_cap, "model.vision_model.post_layernorm.bias",                  "norm.beta",    TKM_ST_NONE);
    hf_add_map_pair(&m, &off, arena_cap, "model.connector.modality_projection.proj.weight",         "proj.weight",  TKM_ST_TRANSPOSE_2D);

    char hf[256], tk[160];
    for (int i = 0; i < vcfg->vision_layers; i++) {
        snprintf(hf, sizeof(hf), "model.vision_model.encoder.layers.%d.layer_norm1.weight", i);
        snprintf(tk, sizeof(tk), "enc.%d.attn.branch.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);
        snprintf(hf, sizeof(hf), "model.vision_model.encoder.layers.%d.layer_norm1.bias", i);
        snprintf(tk, sizeof(tk), "enc.%d.attn.branch.beta", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

        snprintf(hf, sizeof(hf), "model.vision_model.encoder.layers.%d.self_attn.q_proj.weight", i);
        snprintf(tk, sizeof(tk), "enc.%d.attn.branch.q.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hf, sizeof(hf), "model.vision_model.encoder.layers.%d.self_attn.q_proj.bias", i);
        snprintf(tk, sizeof(tk), "enc.%d.attn.branch.q.bias", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

        snprintf(hf, sizeof(hf), "model.vision_model.encoder.layers.%d.self_attn.k_proj.weight", i);
        snprintf(tk, sizeof(tk), "enc.%d.attn.branch.k.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hf, sizeof(hf), "model.vision_model.encoder.layers.%d.self_attn.k_proj.bias", i);
        snprintf(tk, sizeof(tk), "enc.%d.attn.branch.k.bias", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

        snprintf(hf, sizeof(hf), "model.vision_model.encoder.layers.%d.self_attn.v_proj.weight", i);
        snprintf(tk, sizeof(tk), "enc.%d.attn.branch.v.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hf, sizeof(hf), "model.vision_model.encoder.layers.%d.self_attn.v_proj.bias", i);
        snprintf(tk, sizeof(tk), "enc.%d.attn.branch.v.bias", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

        snprintf(hf, sizeof(hf), "model.vision_model.encoder.layers.%d.self_attn.out_proj.weight", i);
        snprintf(tk, sizeof(tk), "enc.%d.attn.branch.fc.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hf, sizeof(hf), "model.vision_model.encoder.layers.%d.self_attn.out_proj.bias", i);
        snprintf(tk, sizeof(tk), "enc.%d.attn.branch.fc.bias", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

        snprintf(hf, sizeof(hf), "model.vision_model.encoder.layers.%d.layer_norm2.weight", i);
        snprintf(tk, sizeof(tk), "enc.%d.ffn.branch.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);
        snprintf(hf, sizeof(hf), "model.vision_model.encoder.layers.%d.layer_norm2.bias", i);
        snprintf(tk, sizeof(tk), "enc.%d.ffn.branch.beta", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

        snprintf(hf, sizeof(hf), "model.vision_model.encoder.layers.%d.mlp.fc1.weight", i);
        snprintf(tk, sizeof(tk), "enc.%d.ffn.branch.fc.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hf, sizeof(hf), "model.vision_model.encoder.layers.%d.mlp.fc1.bias", i);
        snprintf(tk, sizeof(tk), "enc.%d.ffn.branch.fc.bias", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

        snprintf(hf, sizeof(hf), "model.vision_model.encoder.layers.%d.mlp.fc2.weight", i);
        snprintf(tk, sizeof(tk), "enc.%d.ffn.branch.fc_2.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hf, sizeof(hf), "model.vision_model.encoder.layers.%d.mlp.fc2.bias", i);
        snprintf(tk, sizeof(tk), "enc.%d.ffn.branch.fc_2.bias", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);
    }
    return m;
}

static TkmRuntime *hf_compile_and_load_vision_runtime(
    const char *model_dir, const HfVisionConfig *vcfg, const char *emit_tkm_path) {
    char *dsl = hf_synthesize_vision_tkm_dsl(vcfg);
    if (!dsl) return NULL;
    if (emit_tkm_path && emit_tkm_path[0]) {
        FILE *ef = fopen(emit_tkm_path, "wb");
        if (ef) { fwrite(dsl, 1, strlen(dsl), ef); fclose(ef); }
    }
    TkmGraph *g = (TkmGraph*)calloc(1, sizeof(TkmGraph));
    if (!g) { free(dsl); return NULL; }
    tkm_parse_dsl(g, dsl, 1);
    tkm_optimize_and_bind(g);
    tkm_plan_memory_ex(g, 0);
    char *cuda_src = tkm_codegen_cuda_string(g);
    TkmRuntime *vrt = tkm_runtime_ignite_inference(g, cuda_src);
    free(cuda_src);
    free(g);
    free(dsl);
    if (!vrt) return NULL;

    HfWeightMap wmap = hf_build_vision_weight_map(vcfg);
    int st_ok = tkm_load_safetensors(vrt, model_dir, wmap.entries, wmap.count);
    hf_free_weight_map(&wmap);
    if (!st_ok) {
        tkm_runtime_free(vrt);
        return NULL;
    }
    return vrt;
}

static int hf_vlm_encode_image(
    TkmRuntime *vision_rt, const HfVisionConfig *vcfg, const TkmImage *img,
    int do_split, float **out_embeds, int *out_num_vis_tokens, int *out_rows, int *out_cols) {
    if (!vision_rt || !vcfg || !img || !out_embeds || !out_num_vis_tokens || !out_rows || !out_cols) return 0;
    *out_embeds = NULL;
    *out_num_vis_tokens = 0;

    float *crops = NULL;
    int num_crops = 0, rows = 0, cols = 0;
    if (!tkm_image_preprocess_smolvlm(img, vcfg->image_size, vcfg->max_longest_edge, do_split,
                                      &crops, &num_crops, &rows, &cols)) {
        return 0;
    }
    size_t crop_in_elems = (size_t)vcfg->image_size * (size_t)vcfg->image_size * (size_t)vcfg->num_channels;
    size_t out_per_crop  = tkm_runtime_output_elements(vision_rt);
    size_t total_out     = (size_t)num_crops * out_per_crop;
    float *embeds = (float*)malloc(total_out * sizeof(float));
    if (!embeds) { free(crops); return 0; }

    for (int c = 0; c < num_crops; c++) {
        size_t got = tkm_runtime_forward(vision_rt,
                                         crops + (size_t)c * crop_in_elems,
                                         embeds + (size_t)c * out_per_crop,
                                         out_per_crop);
        if (got != out_per_crop) {
            free(embeds);
            free(crops);
            return 0;
        }
    }
    free(crops);
    *out_embeds = embeds;
    *out_num_vis_tokens = num_crops * vcfg->image_seq_len;
    *out_rows = rows;
    *out_cols = cols;
    return 1;
}

static size_t hf_vlm_format_image_tag(const HfVisionConfig *vcfg, int rows, int cols,
                                      char *out_buf, size_t out_cap) {
    if (!vcfg || !out_buf || out_cap == 0) return 0;
    out_buf[0] = '\0';
    size_t w = 0;
    int seq_len = vcfg->image_seq_len;
    if (rows > 0 && cols > 0) {
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                w += (size_t)snprintf(out_buf + w, out_cap - w, "<fake_token_around_image><row_%d_col_%d>", r + 1, c + 1);
                for (int k = 0; k < seq_len && w + 8 < out_cap; k++) {
                    memcpy(out_buf + w, "<image>", 7); w += 7;
                }
            }
            if (w + 2 < out_cap) out_buf[w++] = '\n';
        }
        if (w + 2 < out_cap) out_buf[w++] = '\n';
    }
    w += (size_t)snprintf(out_buf + w, out_cap - w, "<fake_token_around_image><global-img>");
    for (int k = 0; k < seq_len && w + 8 < out_cap; k++) {
        memcpy(out_buf + w, "<image>", 7); w += 7;
    }
    w += (size_t)snprintf(out_buf + w, out_cap - w, "<fake_token_around_image>");
    out_buf[w] = '\0';
    return w;
}

#endif /* TKM_HF_VLM_COMMON_H */
