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
    int          is_qwen2vl;
    int          spatial_merge_size;
    int          window_size;
    int          fullatt_block_indexes[16];
    int          num_fullatt;
    int          dyn_img_h;
    int          dyn_img_w;
    int          dyn_grid_h;
    int          dyn_grid_w;
    int          is_mmproj_gguf;
    int          has_mm_2layer;
    int          has_proj_bias;
    int          has_patch_bias;
    int          has_pos_embd;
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
    vcfg->has_patch_bias   = 1;
    vcfg->has_pos_embd     = 1;
    vcfg->is_qwen2vl       = (mcfg && (!strcmp(mcfg->model_type, "qwen2_vl") ||
                                       !strcmp(mcfg->model_type, "qwen2_5_vl"))) ? 1 : 0;
    vcfg->image_size       = hf_json_get_int(vsub, "image_size", vcfg->is_qwen2vl ? 224 : 512);
    vcfg->patch_size       = hf_json_get_int(vsub, "patch_size", vcfg->is_qwen2vl ? 14 : 16);
    vcfg->num_channels     = hf_json_get_int(vsub, "num_channels", 3);
    vcfg->vision_hidden    = hf_json_get_int(vsub, "hidden_size", vcfg->is_qwen2vl ? 1280 : 768);
    vcfg->vision_interm    = hf_json_get_int(vsub, "intermediate_size", vcfg->is_qwen2vl ? 3420 : 3072);
    vcfg->vision_layers    = hf_json_get_int(vsub, "num_hidden_layers",
                                             hf_json_get_int(vsub, "depth", vcfg->is_qwen2vl ? 32 : 12));
    vcfg->vision_heads     = hf_json_get_int(vsub, "num_attention_heads",
                                             hf_json_get_int(vsub, "num_heads", vcfg->is_qwen2vl ? 16 : 12));
    vcfg->vision_head_dim  = (vcfg->vision_heads > 0) ? (vcfg->vision_hidden / vcfg->vision_heads) : 64;
    vcfg->layer_norm_eps   = hf_json_get_float(vsub, "layer_norm_eps", 1e-6f);
    vcfg->max_longest_edge = vcfg->image_size * 4;
    vcfg->spatial_merge_size = hf_json_get_int(vsub, "spatial_merge_size", 2);
    vcfg->window_size      = hf_json_get_int(vsub, "window_size", 112);
    vcfg->num_fullatt      = 0;
    if (vcfg->is_qwen2vl) {
        for (int b = 7; b < vcfg->vision_layers && vcfg->num_fullatt < 16; b += 8) {
            vcfg->fullatt_block_indexes[vcfg->num_fullatt++] = b;
        }
        vcfg->dyn_img_h = vcfg->image_size;
        vcfg->dyn_img_w = vcfg->image_size;
        vcfg->dyn_grid_h = vcfg->dyn_img_h / vcfg->patch_size;
        vcfg->dyn_grid_w = vcfg->dyn_img_w / vcfg->patch_size;
    }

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
    if (vcfg->scale_factor <= 0) vcfg->scale_factor = hf_json_get_int(json, "pixel_shuffle_factor",
                                                                      vcfg->is_qwen2vl ? vcfg->spatial_merge_size : 4);
    vcfg->image_token_id = (int32_t)hf_json_get_int(json, "image_token_id", vcfg->is_qwen2vl ? 151655 : 49190);
    int out_h = hf_json_get_int(vsub, "out_hidden_size", 0);
    vcfg->text_hidden    = (out_h > 0) ? out_h : (mcfg ? mcfg->hidden_size : 576);
    vcfg->quant_mode     = mcfg ? mcfg->quant_mode : TKM_QUANT_NONE;
    vcfg->quant_group_size = mcfg ? mcfg->quant_group_size : 64;

    int grid = (vcfg->patch_size > 0) ? (vcfg->image_size / vcfg->patch_size) : 32;
    int sf   = (vcfg->scale_factor > 0) ? vcfg->scale_factor : 1;
    vcfg->image_seq_len = (grid * grid) / (sf * sf);

    free(vsub);
    free(json);
    return (vcfg->vision_hidden > 0 && vcfg->vision_layers > 0 && vcfg->image_seq_len > 0);
}

static int qwen2vl_is_fullatt(const HfVisionConfig *vcfg, int layer_idx) {
    for (int i = 0; i < vcfg->num_fullatt; i++) {
        if (vcfg->fullatt_block_indexes[i] == layer_idx) return 1;
    }
    return 0;
}

static char *hf_synthesize_vision_tkm_dsl(const HfVisionConfig *vcfg) {
    if (vcfg->is_qwen2vl) {
        int ih = vcfg->dyn_img_h > 0 ? vcfg->dyn_img_h : vcfg->image_size;
        int iw = vcfg->dyn_img_w > 0 ? vcfg->dyn_img_w : vcfg->image_size;
        int ms = vcfg->spatial_merge_size > 0 ? vcfg->spatial_merge_size : 2;
        int win_p = (vcfg->window_size > 0 && vcfg->patch_size > 0) ? (vcfg->window_size / vcfg->patch_size) : 0;
        int proj_in = vcfg->vision_hidden * ms * ms;
        size_t cap = (size_t)vcfg->vision_layers * 512 + 4096;
        char *dsl = (char*)malloc(cap);
        if (!dsl) return NULL;
        size_t pos = hf_sn_adv(0, cap, snprintf(dsl, cap,
            "# Auto-synthesized Qwen2.5-VL ViT by Tokamak v10.0.0 (%dx%d, %dL)\n"
            "input: %dx%dx%d\n"
            "prng: pcg32\n\n"
            "flow:\n"
            "  patch: Conv(c=%d, k=%d, s=%d, p=0, bias=false)\n",
            ih, iw, vcfg->vision_layers,
            ih, iw, vcfg->num_channels,
            vcfg->vision_hidden, vcfg->patch_size, vcfg->patch_size));
        for (int l = 0; l < vcfg->vision_layers; l++) {
            char win_str[48] = "";
            if (win_p > 0 && !qwen2vl_is_fullatt(vcfg, l)) {
                snprintf(win_str, sizeof(win_str), ", window_2d=%d", win_p);
            }
            pos = hf_sn_adv(pos, cap, snprintf(dsl + pos, cap - pos,
                "  enc_%d: {\n"
                "    attn: {\n"
                "      branch: RMSNorm(%.8g) -> {\n"
                "        q: FC(%d, bias=true) -> RoPE(mode=2d, theta=10000.0)\n"
                "        k: FC(%d, bias=true) -> RoPE(mode=2d, theta=10000.0)\n"
                "        v: FC(%d, bias=true)\n"
                "      } -> GQA(q=%d, kv=%d, d=%d, causal=false%s) -> FC(%d, bias=true)\n"
                "      skip: Identity\n"
                "    } -> Add\n"
                "    ffn: {\n"
                "      branch: RMSNorm(%.8g) -> {\n"
                "        gate: FC(%d, bias=true) -> SiLU\n"
                "        up: FC(%d, bias=true)\n"
                "      } -> Mul -> FC(%d, bias=true)\n"
                "      skip: Identity\n"
                "    } -> Add\n"
                "  }\n",
                l, vcfg->layer_norm_eps,
                vcfg->vision_hidden, vcfg->vision_hidden, vcfg->vision_hidden,
                vcfg->vision_heads, vcfg->vision_heads, vcfg->vision_head_dim, win_str,
                vcfg->vision_hidden,
                vcfg->layer_norm_eps,
                vcfg->vision_interm, vcfg->vision_interm, vcfg->vision_hidden));
        }
        snprintf(dsl + pos, cap - pos,
            "  norm: RMSNorm(%.8g)\n"
            "  shuf: PatchMerge(%d)\n"
            "  proj_0: FC(%d, bias=true) -> GELU\n"
            "  proj_2: FC(%d, bias=true)\n",
            vcfg->layer_norm_eps, ms, proj_in, vcfg->text_hidden);
        return dsl;
    }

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

    char shuf_line[64] = "";
    if (vcfg->scale_factor > 1) {
        snprintf(shuf_line, sizeof(shuf_line), "  shuf: PixelShuffle(%d)\n", vcfg->scale_factor);
    }
    char pos_line[64] = "";
    if (!vcfg->is_mmproj_gguf || vcfg->has_pos_embd) {
        snprintf(pos_line, sizeof(pos_line), "  pos: PosEmbed2D(grid=%d, mode=bucket)\n", grid);
    }
    char proj_block[160] = "";
    if (vcfg->has_mm_2layer) {
        snprintf(proj_block, sizeof(proj_block),
                 "  proj_0: FC(%d, bias=%s) -> GELU\n"
                 "  proj_2: FC(%d, bias=%s)\n",
                 vcfg->text_hidden, vcfg->has_proj_bias ? "true" : "false",
                 vcfg->text_hidden, vcfg->has_proj_bias ? "true" : "false");
    } else {
        snprintf(proj_block, sizeof(proj_block),
                 "  proj: FC(%d, bias=%s)\n",
                 vcfg->text_hidden, vcfg->has_proj_bias ? "true" : "false");
    }

    size_t cap = 4096;
    char *dsl = (char*)malloc(cap);
    if (!dsl) return NULL;
    snprintf(dsl, cap,
        "# Auto-synthesized Vision+Connector by Tokamak v11.0.0 (%dx%d -> grid=%d, shuffle=%dx, %dL)\n"
        "input: %dx%dx%d\n"
        "prng: pcg32\n"
        "%s\n"
        "flow:\n"
        "  patch: Conv(c=%d, k=%d, s=%d, p=0, bias=%s)\n"
        "%s"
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
        "%s"
        "%s",
        vcfg->image_size, vcfg->image_size, grid, vcfg->scale_factor, vcfg->vision_layers,
        vcfg->image_size, vcfg->image_size, vcfg->num_channels,
        quant_line,
        vcfg->vision_hidden, vcfg->patch_size, vcfg->patch_size,
        (!vcfg->is_mmproj_gguf || vcfg->has_patch_bias) ? "true" : "false",
        pos_line,
        vcfg->vision_layers,
        vcfg->layer_norm_eps,
        vcfg->vision_hidden, vcfg->vision_hidden, vcfg->vision_hidden,
        vcfg->vision_heads, vcfg->vision_heads, vcfg->vision_head_dim,
        vcfg->vision_hidden,
        vcfg->layer_norm_eps, vcfg->vision_interm, vcfg->vision_hidden,
        vcfg->layer_norm_eps,
        shuf_line,
        proj_block);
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

    if (vcfg->is_qwen2vl) {
        int H = vcfg->vision_hidden;
        hf_add_map_pair(&m, &off, arena_cap, "visual.patch_embed.proj.weight", "patch.weight",
                        TKM_ST_SUM_TEMPORAL_PAIR | TKM_ST_PERMUTE_CONV_OIHW);
        hf_add_map_pair(&m, &off, arena_cap, "visual.merger.ln_q.weight", "norm.weight", TKM_ST_NONE);
        hf_add_map_pair(&m, &off, arena_cap, "visual.merger.mlp.0.weight", "proj_0.weight", TKM_ST_TRANSPOSE_2D);
        hf_add_map_pair(&m, &off, arena_cap, "visual.merger.mlp.0.bias",   "proj_0.bias",   TKM_ST_NONE);
        hf_add_map_pair(&m, &off, arena_cap, "visual.merger.mlp.2.weight", "proj_2.weight", TKM_ST_TRANSPOSE_2D);
        hf_add_map_pair(&m, &off, arena_cap, "visual.merger.mlp.2.bias",   "proj_2.bias",   TKM_ST_NONE);

        char hf[256], tk[160];
        for (int i = 0; i < vcfg->vision_layers; i++) {
            snprintf(hf, sizeof(hf), "visual.blocks.%d.norm1.weight", i);
            snprintf(tk, sizeof(tk), "enc_%d.attn.branch.weight", i);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

            snprintf(hf, sizeof(hf), "visual.blocks.%d.attn.qkv.weight[0:%d]", i, H);
            snprintf(tk, sizeof(tk), "enc_%d.attn.branch.q.weight", i);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D | TKM_ST_PERMUTE_ROPE_SPLIT_HALF);
            snprintf(hf, sizeof(hf), "visual.blocks.%d.attn.qkv.bias[0:%d]", i, H);
            snprintf(tk, sizeof(tk), "enc_%d.attn.branch.q.bias", i);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_PERMUTE_ROPE_SPLIT_HALF);

            snprintf(hf, sizeof(hf), "visual.blocks.%d.attn.qkv.weight[%d:%d]", i, H, 2 * H);
            snprintf(tk, sizeof(tk), "enc_%d.attn.branch.k.weight", i);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D | TKM_ST_PERMUTE_ROPE_SPLIT_HALF);
            snprintf(hf, sizeof(hf), "visual.blocks.%d.attn.qkv.bias[%d:%d]", i, H, 2 * H);
            snprintf(tk, sizeof(tk), "enc_%d.attn.branch.k.bias", i);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_PERMUTE_ROPE_SPLIT_HALF);

            snprintf(hf, sizeof(hf), "visual.blocks.%d.attn.qkv.weight[%d:%d]", i, 2 * H, 3 * H);
            snprintf(tk, sizeof(tk), "enc_%d.attn.branch.v.weight", i);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
            snprintf(hf, sizeof(hf), "visual.blocks.%d.attn.qkv.bias[%d:%d]", i, 2 * H, 3 * H);
            snprintf(tk, sizeof(tk), "enc_%d.attn.branch.v.bias", i);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

            snprintf(hf, sizeof(hf), "visual.blocks.%d.attn.proj.weight", i);
            snprintf(tk, sizeof(tk), "enc_%d.attn.branch.fc.weight", i);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
            snprintf(hf, sizeof(hf), "visual.blocks.%d.attn.proj.bias", i);
            snprintf(tk, sizeof(tk), "enc_%d.attn.branch.fc.bias", i);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

            snprintf(hf, sizeof(hf), "visual.blocks.%d.norm2.weight", i);
            snprintf(tk, sizeof(tk), "enc_%d.ffn.branch.weight", i);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

            snprintf(hf, sizeof(hf), "visual.blocks.%d.mlp.gate_proj.weight", i);
            snprintf(tk, sizeof(tk), "enc_%d.ffn.branch.gate.weight", i);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
            snprintf(hf, sizeof(hf), "visual.blocks.%d.mlp.gate_proj.bias", i);
            snprintf(tk, sizeof(tk), "enc_%d.ffn.branch.gate.bias", i);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

            snprintf(hf, sizeof(hf), "visual.blocks.%d.mlp.up_proj.weight", i);
            snprintf(tk, sizeof(tk), "enc_%d.ffn.branch.up.weight", i);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
            snprintf(hf, sizeof(hf), "visual.blocks.%d.mlp.up_proj.bias", i);
            snprintf(tk, sizeof(tk), "enc_%d.ffn.branch.up.bias", i);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

            snprintf(hf, sizeof(hf), "visual.blocks.%d.mlp.down_proj.weight", i);
            snprintf(tk, sizeof(tk), "enc_%d.ffn.branch.fc.weight", i);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
            snprintf(hf, sizeof(hf), "visual.blocks.%d.mlp.down_proj.bias", i);
            snprintf(tk, sizeof(tk), "enc_%d.ffn.branch.fc.bias", i);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);
        }
        return m;
    }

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

static int hf_parse_mmproj_gguf_config(const char *mmproj_path, const HfModelConfig *mcfg, HfVisionConfig *vcfg) {
    memset(vcfg, 0, sizeof(*vcfg));
    TkmGgufFile *gf = tkm_gguf_open(mmproj_path);
    if (!gf) return 0;

    char proj_type[64] = "";
    tkm_gguf_get_str(gf, "clip.projector_type", proj_type, sizeof(proj_type));

    int64_t iv = 0;
    float fv = 0.0f;
    vcfg->has_vision     = 1;
    vcfg->is_mmproj_gguf = 1;
    vcfg->is_qwen2vl     = (strstr(proj_type, "qwen2") != NULL || tkm_gguf_has_tensor(gf, "v.blk.0.ffn_gate.weight")) ? 1 : 0;
    vcfg->image_size     = tkm_gguf_get_i64(gf, "clip.vision.image_size", &iv) && iv > 0 ? (int)iv : (vcfg->is_qwen2vl ? 224 : 512);
    vcfg->patch_size     = tkm_gguf_get_i64(gf, "clip.vision.patch_size", &iv) && iv > 0 ? (int)iv : (vcfg->is_qwen2vl ? 14 : 16);
    vcfg->num_channels   = 3;
    vcfg->vision_hidden  = tkm_gguf_get_i64(gf, "clip.vision.embedding_length", &iv) && iv > 0 ? (int)iv : 768;
    vcfg->vision_interm  = tkm_gguf_get_i64(gf, "clip.vision.feed_forward_length", &iv) && iv > 0 ? (int)iv : (vcfg->vision_hidden * 4);
    vcfg->vision_layers  = tkm_gguf_get_i64(gf, "clip.vision.block_count", &iv) && iv > 0 ? (int)iv : 12;
    vcfg->vision_heads   = tkm_gguf_get_i64(gf, "clip.vision.attention.head_count", &iv) && iv > 0 ? (int)iv : 12;
    vcfg->vision_head_dim = (vcfg->vision_heads > 0) ? (vcfg->vision_hidden / vcfg->vision_heads) : 64;
    vcfg->layer_norm_eps = tkm_gguf_get_f32(gf, "clip.vision.attention.layer_norm_epsilon", &fv) && fv > 0.0f ? fv : 1e-6f;
    vcfg->text_hidden    = tkm_gguf_get_i64(gf, "clip.vision.projection_dim", &iv) && iv > 0 ? (int)iv : (mcfg ? mcfg->hidden_size : 576);
    vcfg->max_longest_edge = vcfg->image_size * 4;

    int sf = 1;
    if (tkm_gguf_get_i64(gf, "clip.vision.scale_factor", &iv) && iv > 0) sf = (int)iv;
    else if (tkm_gguf_get_i64(gf, "clip.vision.spatial_merge_size", &iv) && iv > 0) sf = (int)iv;
    else if (strstr(proj_type, "idefics3") != NULL || strstr(proj_type, "smolvlm") != NULL) sf = 4;
    else if (vcfg->is_qwen2vl) sf = 2;
    else {
        int64_t mne[4] = {0}; int mnd = 0, mgt = 0;
        if ((tkm_gguf_tensor_info(gf, "mm.model.fc.weight", mne, &mnd, &mgt) ||
             tkm_gguf_tensor_info(gf, "mm.0.weight", mne, &mnd, &mgt)) && mne[0] > vcfg->vision_hidden) {
            int ratio = (int)(mne[0] / vcfg->vision_hidden);
            if (ratio == 4) sf = 2;
            else if (ratio == 9) sf = 3;
            else if (ratio == 16) sf = 4;
        }
    }
    vcfg->scale_factor       = sf;
    vcfg->spatial_merge_size = sf > 1 ? sf : 2;
    vcfg->window_size        = tkm_gguf_get_i64(gf, "clip.vision.window_size", &iv) && iv > 0 ? (int)iv : 112;
    vcfg->has_patch_bias     = tkm_gguf_has_tensor(gf, "v.patch_embd.bias") ? 1 : 0;
    vcfg->has_pos_embd       = tkm_gguf_has_tensor(gf, "v.position_embd.weight") ? 1 : 0;
    vcfg->has_mm_2layer      = tkm_gguf_has_tensor(gf, "mm.2.weight") ? 1 : 0;
    vcfg->has_proj_bias      = (tkm_gguf_has_tensor(gf, "mm.0.bias") || tkm_gguf_has_tensor(gf, "mm.model.fc.bias")) ? 1 : 0;
    vcfg->image_token_id     = vcfg->is_qwen2vl ? 151655 : 49190;
    vcfg->quant_mode         = TKM_QUANT_NONE;
    vcfg->quant_group_size   = 64;

    if (vcfg->is_qwen2vl) {
        vcfg->num_fullatt = 0;
        for (int b = 7; b < vcfg->vision_layers && vcfg->num_fullatt < 16; b += 8) {
            vcfg->fullatt_block_indexes[vcfg->num_fullatt++] = b;
        }
        vcfg->dyn_img_h  = vcfg->image_size;
        vcfg->dyn_img_w  = vcfg->image_size;
        vcfg->dyn_grid_h = vcfg->dyn_img_h / vcfg->patch_size;
        vcfg->dyn_grid_w = vcfg->dyn_img_w / vcfg->patch_size;
    }

    int grid = (vcfg->patch_size > 0) ? (vcfg->image_size / vcfg->patch_size) : 32;
    vcfg->image_seq_len = (grid * grid) / (sf * sf);
    tkm_gguf_close(gf);
    return (vcfg->vision_hidden > 0 && vcfg->vision_layers > 0 && vcfg->image_seq_len > 0);
}

static HfWeightMap hf_build_mmproj_gguf_map(const HfVisionConfig *vcfg, const TkmGgufFile *gf) {
    HfWeightMap m;
    memset(&m, 0, sizeof(m));
    size_t max_entries = (size_t)vcfg->vision_layers * 24 + 24;
    size_t arena_cap   = max_entries * 192;
    m.entries   = (TkmSafetensorMapEntry*)calloc(max_entries, sizeof(TkmSafetensorMapEntry));
    m.str_arena = (char*)malloc(arena_cap);
    if (!m.entries || !m.str_arena) { free(m.entries); free(m.str_arena); memset(&m, 0, sizeof(m)); return m; }
    size_t off = 0;

    if (vcfg->is_qwen2vl) {
        int H = vcfg->vision_hidden;
        int has_tpair = (gf && tkm_gguf_has_tensor(gf, "v.patch_embd.weight.1")) ? 1 : 0;
        (void)has_tpair;
        hf_add_map_pair(&m, &off, arena_cap, "v.patch_embd.weight", "patch.weight",
                        TKM_ST_SUM_TEMPORAL_PAIR | TKM_ST_PERMUTE_CONV_OIHW);
        hf_add_map_pair(&m, &off, arena_cap, "v.post_ln.weight", "norm.weight", TKM_ST_NONE);
        hf_add_map_pair(&m, &off, arena_cap, "mm.0.weight", "proj_0.weight", TKM_ST_TRANSPOSE_2D);
        hf_add_map_pair(&m, &off, arena_cap, "mm.0.bias",   "proj_0.bias",   TKM_ST_NONE);
        hf_add_map_pair(&m, &off, arena_cap, "mm.2.weight", "proj_2.weight", TKM_ST_TRANSPOSE_2D);
        hf_add_map_pair(&m, &off, arena_cap, "mm.2.bias",   "proj_2.bias",   TKM_ST_NONE);

        char hf[256], tk[160];
        int packed_qkv = (gf && tkm_gguf_has_tensor(gf, "v.blk.0.attn_qkv.weight")) ? 1 : 0;
        for (int i = 0; i < vcfg->vision_layers; i++) {
            snprintf(hf, sizeof(hf), "v.blk.%d.ln1.weight", i);
            snprintf(tk, sizeof(tk), "enc_%d.attn.branch.weight", i);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

            if (packed_qkv) {
                snprintf(hf, sizeof(hf), "v.blk.%d.attn_qkv.weight[0:%d]", i, H);
                snprintf(tk, sizeof(tk), "enc_%d.attn.branch.q.weight", i);
                hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D | TKM_ST_PERMUTE_ROPE_SPLIT_HALF);
                snprintf(hf, sizeof(hf), "v.blk.%d.attn_qkv.bias[0:%d]", i, H);
                snprintf(tk, sizeof(tk), "enc_%d.attn.branch.q.bias", i);
                hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_PERMUTE_ROPE_SPLIT_HALF);

                snprintf(hf, sizeof(hf), "v.blk.%d.attn_qkv.weight[%d:%d]", i, H, 2 * H);
                snprintf(tk, sizeof(tk), "enc_%d.attn.branch.k.weight", i);
                hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D | TKM_ST_PERMUTE_ROPE_SPLIT_HALF);
                snprintf(hf, sizeof(hf), "v.blk.%d.attn_qkv.bias[%d:%d]", i, H, 2 * H);
                snprintf(tk, sizeof(tk), "enc_%d.attn.branch.k.bias", i);
                hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_PERMUTE_ROPE_SPLIT_HALF);

                snprintf(hf, sizeof(hf), "v.blk.%d.attn_qkv.weight[%d:%d]", i, 2 * H, 3 * H);
                snprintf(tk, sizeof(tk), "enc_%d.attn.branch.v.weight", i);
                hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
                snprintf(hf, sizeof(hf), "v.blk.%d.attn_qkv.bias[%d:%d]", i, 2 * H, 3 * H);
                snprintf(tk, sizeof(tk), "enc_%d.attn.branch.v.bias", i);
                hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);
            } else {
                snprintf(hf, sizeof(hf), "v.blk.%d.attn_q.weight", i);
                snprintf(tk, sizeof(tk), "enc_%d.attn.branch.q.weight", i);
                hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D | TKM_ST_PERMUTE_ROPE_SPLIT_HALF);
                snprintf(hf, sizeof(hf), "v.blk.%d.attn_q.bias", i);
                snprintf(tk, sizeof(tk), "enc_%d.attn.branch.q.bias", i);
                hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_PERMUTE_ROPE_SPLIT_HALF);

                snprintf(hf, sizeof(hf), "v.blk.%d.attn_k.weight", i);
                snprintf(tk, sizeof(tk), "enc_%d.attn.branch.k.weight", i);
                hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D | TKM_ST_PERMUTE_ROPE_SPLIT_HALF);
                snprintf(hf, sizeof(hf), "v.blk.%d.attn_k.bias", i);
                snprintf(tk, sizeof(tk), "enc_%d.attn.branch.k.bias", i);
                hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_PERMUTE_ROPE_SPLIT_HALF);

                snprintf(hf, sizeof(hf), "v.blk.%d.attn_v.weight", i);
                snprintf(tk, sizeof(tk), "enc_%d.attn.branch.v.weight", i);
                hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
                snprintf(hf, sizeof(hf), "v.blk.%d.attn_v.bias", i);
                snprintf(tk, sizeof(tk), "enc_%d.attn.branch.v.bias", i);
                hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);
            }

            snprintf(hf, sizeof(hf), "v.blk.%d.attn_out.weight", i);
            snprintf(tk, sizeof(tk), "enc_%d.attn.branch.fc.weight", i);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
            snprintf(hf, sizeof(hf), "v.blk.%d.attn_out.bias", i);
            snprintf(tk, sizeof(tk), "enc_%d.attn.branch.fc.bias", i);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

            snprintf(hf, sizeof(hf), "v.blk.%d.ln2.weight", i);
            snprintf(tk, sizeof(tk), "enc_%d.ffn.branch.weight", i);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

            snprintf(hf, sizeof(hf), "v.blk.%d.ffn_gate.weight", i);
            snprintf(tk, sizeof(tk), "enc_%d.ffn.branch.gate.weight", i);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
            snprintf(hf, sizeof(hf), "v.blk.%d.ffn_gate.bias", i);
            snprintf(tk, sizeof(tk), "enc_%d.ffn.branch.gate.bias", i);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

            snprintf(hf, sizeof(hf), "v.blk.%d.ffn_up.weight", i);
            snprintf(tk, sizeof(tk), "enc_%d.ffn.branch.up.weight", i);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
            snprintf(hf, sizeof(hf), "v.blk.%d.ffn_up.bias", i);
            snprintf(tk, sizeof(tk), "enc_%d.ffn.branch.up.bias", i);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

            snprintf(hf, sizeof(hf), "v.blk.%d.ffn_down.weight", i);
            snprintf(tk, sizeof(tk), "enc_%d.ffn.branch.fc.weight", i);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
            snprintf(hf, sizeof(hf), "v.blk.%d.ffn_down.bias", i);
            snprintf(tk, sizeof(tk), "enc_%d.ffn.branch.fc.bias", i);
            hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);
        }
        return m;
    }

    hf_add_map_pair(&m, &off, arena_cap, "v.patch_embd.weight", "patch.weight", TKM_ST_PERMUTE_CONV_OIHW);
    if (vcfg->has_patch_bias) {
        hf_add_map_pair(&m, &off, arena_cap, "v.patch_embd.bias", "patch.bias", TKM_ST_NONE);
    }
    if (vcfg->has_pos_embd) {
        hf_add_map_pair(&m, &off, arena_cap, "v.position_embd.weight", "pos.weight", TKM_ST_NONE);
    }
    hf_add_map_pair(&m, &off, arena_cap, "v.post_ln.weight", "norm.weight", TKM_ST_NONE);
    hf_add_map_pair(&m, &off, arena_cap, "v.post_ln.bias",   "norm.beta",   TKM_ST_NONE);

    if (vcfg->has_mm_2layer) {
        hf_add_map_pair(&m, &off, arena_cap, "mm.0.weight", "proj_0.weight", TKM_ST_TRANSPOSE_2D);
        if (vcfg->has_proj_bias) hf_add_map_pair(&m, &off, arena_cap, "mm.0.bias", "proj_0.bias", TKM_ST_NONE);
        hf_add_map_pair(&m, &off, arena_cap, "mm.2.weight", "proj_2.weight", TKM_ST_TRANSPOSE_2D);
        if (vcfg->has_proj_bias) hf_add_map_pair(&m, &off, arena_cap, "mm.2.bias", "proj_2.bias", TKM_ST_NONE);
    } else {
        const char *mm_w = (gf && tkm_gguf_has_tensor(gf, "mm.model.fc.weight")) ? "mm.model.fc.weight" : "mm.0.weight";
        const char *mm_b = (gf && tkm_gguf_has_tensor(gf, "mm.model.fc.bias"))   ? "mm.model.fc.bias"   : "mm.0.bias";
        hf_add_map_pair(&m, &off, arena_cap, mm_w, "proj.weight", TKM_ST_TRANSPOSE_2D);
        if (vcfg->has_proj_bias) hf_add_map_pair(&m, &off, arena_cap, mm_b, "proj.bias", TKM_ST_NONE);
    }

    char hf[256], tk[160];
    for (int i = 0; i < vcfg->vision_layers; i++) {
        snprintf(hf, sizeof(hf), "v.blk.%d.ln1.weight", i);
        snprintf(tk, sizeof(tk), "enc.%d.attn.branch.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);
        snprintf(hf, sizeof(hf), "v.blk.%d.ln1.bias", i);
        snprintf(tk, sizeof(tk), "enc.%d.attn.branch.beta", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

        snprintf(hf, sizeof(hf), "v.blk.%d.attn_q.weight", i);
        snprintf(tk, sizeof(tk), "enc.%d.attn.branch.q.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hf, sizeof(hf), "v.blk.%d.attn_q.bias", i);
        snprintf(tk, sizeof(tk), "enc.%d.attn.branch.q.bias", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

        snprintf(hf, sizeof(hf), "v.blk.%d.attn_k.weight", i);
        snprintf(tk, sizeof(tk), "enc.%d.attn.branch.k.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hf, sizeof(hf), "v.blk.%d.attn_k.bias", i);
        snprintf(tk, sizeof(tk), "enc.%d.attn.branch.k.bias", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

        snprintf(hf, sizeof(hf), "v.blk.%d.attn_v.weight", i);
        snprintf(tk, sizeof(tk), "enc.%d.attn.branch.v.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hf, sizeof(hf), "v.blk.%d.attn_v.bias", i);
        snprintf(tk, sizeof(tk), "enc.%d.attn.branch.v.bias", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

        snprintf(hf, sizeof(hf), "v.blk.%d.attn_out.weight", i);
        snprintf(tk, sizeof(tk), "enc.%d.attn.branch.fc.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hf, sizeof(hf), "v.blk.%d.attn_out.bias", i);
        snprintf(tk, sizeof(tk), "enc.%d.attn.branch.fc.bias", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

        snprintf(hf, sizeof(hf), "v.blk.%d.ln2.weight", i);
        snprintf(tk, sizeof(tk), "enc.%d.ffn.branch.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);
        snprintf(hf, sizeof(hf), "v.blk.%d.ln2.bias", i);
        snprintf(tk, sizeof(tk), "enc.%d.ffn.branch.beta", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

        snprintf(hf, sizeof(hf), "v.blk.%d.ffn_up.weight", i);
        snprintf(tk, sizeof(tk), "enc.%d.ffn.branch.fc.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hf, sizeof(hf), "v.blk.%d.ffn_up.bias", i);
        snprintf(tk, sizeof(tk), "enc.%d.ffn.branch.fc.bias", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

        snprintf(hf, sizeof(hf), "v.blk.%d.ffn_down.weight", i);
        snprintf(tk, sizeof(tk), "enc.%d.ffn.branch.fc_2.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hf, sizeof(hf), "v.blk.%d.ffn_down.bias", i);
        snprintf(tk, sizeof(tk), "enc.%d.ffn.branch.fc_2.bias", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);
    }
    return m;
}

static void hf_resolve_vlm_image_token_id(const TkmTokenizer *tok, HfVisionConfig *vcfg) {
    if (!tok || !vcfg) return;
    static const char *cands_qwen[] = { "<|image_pad|>", "<|vision_pad|>", "<image>" };
    static const char *cands_gen[]  = { "<image>", "<|image_pad|>", "<img_token>", "<image_soft_token>" };
    const char **cands = vcfg->is_qwen2vl ? cands_qwen : cands_gen;
    int n_cands = vcfg->is_qwen2vl ? 3 : 4;
    for (int i = 0; i < n_cands; i++) {
        int32_t id = tkm_tokenizer_token_to_id(tok, cands[i]);
        if (id >= 0) {
            vcfg->image_token_id = id;
            return;
        }
    }
}

static TkmRuntime *hf_compile_and_load_vision_runtime(
    const char *model_or_mmproj_path, const HfVisionConfig *vcfg, const char *emit_tkm_path) {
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
    tkm_graph_free(g);
    free(g);
    free(dsl);
    if (!vrt) return NULL;

    int st_ok = 0;
    if (vcfg->is_mmproj_gguf || hf_is_gguf_path(model_or_mmproj_path)) {
        TkmGgufFile *gf = tkm_gguf_open(model_or_mmproj_path);
        HfWeightMap wmap = hf_build_mmproj_gguf_map(vcfg, gf);
        if (gf) tkm_gguf_close(gf);
        st_ok = tkm_load_gguf(vrt, model_or_mmproj_path, wmap.entries, wmap.count);
        hf_free_weight_map(&wmap);
    } else {
        HfWeightMap wmap = hf_build_vision_weight_map(vcfg);
        st_ok = tkm_load_safetensors(vrt, model_or_mmproj_path, wmap.entries, wmap.count);
        hf_free_weight_map(&wmap);
    }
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

    if (vcfg->is_qwen2vl) {
        int ih = 0, iw = 0, gh = 0, gw = 0, nvis = 0;
        int target_px = (vcfg->dyn_img_h > 0 && vcfg->dyn_img_w > 0) ? (vcfg->dyn_img_h * vcfg->dyn_img_w) : (224 * 224);
        float *nhwc = NULL;
        if (!tkm_image_preprocess_qwen2vl(img, vcfg->patch_size,
                                          vcfg->spatial_merge_size > 0 ? vcfg->spatial_merge_size : 2,
                                          target_px, target_px,
                                          &nhwc, &ih, &iw, &gh, &gw, &nvis)) {
            return 0;
        }
        size_t out_elems = tkm_runtime_output_elements(vision_rt);
        float *embeds = (float*)malloc(out_elems * sizeof(float));
        if (!embeds) { free(nhwc); return 0; }
        size_t got = tkm_runtime_forward(vision_rt, nhwc, embeds, out_elems);
        free(nhwc);
        if (got != out_elems) { free(embeds); return 0; }
        int ms = vcfg->spatial_merge_size > 0 ? vcfg->spatial_merge_size : 2;
        *out_embeds = embeds;
        *out_num_vis_tokens = nvis;
        *out_rows = gh / ms;
        *out_cols = gw / ms;
        return 1;
    }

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
    if (vcfg->is_qwen2vl) {
        int nvis = (rows > 0 && cols > 0) ? (rows * cols) : vcfg->image_seq_len;
        w = hf_sn_adv(w, out_cap, snprintf(out_buf + w, out_cap - w, "<|vision_start|>"));
        for (int k = 0; k < nvis && w + 16 < out_cap; k++) {
            memcpy(out_buf + w, "<|image_pad|>", 13);
            w += 13;
        }
        w = hf_sn_adv(w, out_cap, snprintf(out_buf + w, out_cap - w, "<|vision_end|>"));
        out_buf[w] = '\0';
        return w;
    }
    int seq_len = vcfg->image_seq_len;
    if (rows > 0 && cols > 0) {
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                w = hf_sn_adv(w, out_cap, snprintf(out_buf + w, out_cap - w, "<fake_token_around_image><row_%d_col_%d>", r + 1, c + 1));
                for (int k = 0; k < seq_len && w + 8 < out_cap; k++) {
                    memcpy(out_buf + w, "<image>", 7); w += 7;
                }
            }
            if (w + 2 < out_cap) out_buf[w++] = '\n';
        }
        if (w + 2 < out_cap) out_buf[w++] = '\n';
    }
    w = hf_sn_adv(w, out_cap, snprintf(out_buf + w, out_cap - w, "<fake_token_around_image><global-img>"));
    for (int k = 0; k < seq_len && w + 8 < out_cap; k++) {
        memcpy(out_buf + w, "<image>", 7); w += 7;
    }
    w = hf_sn_adv(w, out_cap, snprintf(out_buf + w, out_cap - w, "<fake_token_around_image>"));
    out_buf[w] = '\0';
    return w;
}

#endif /* TKM_HF_VLM_COMMON_H */
