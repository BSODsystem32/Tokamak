// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32
// Shared Pure-C OpenAI Whisper Encoder-Decoder ASR synthesizer, weight mapper & transcription engine.

#ifndef TKM_HF_WHISPER_COMMON_H
#define TKM_HF_WHISPER_COMMON_H

#include "hf_common.h"
#include "tkm_audio.h"

typedef struct {
    int          d_model;
    int          num_mel_bins;
    int          max_source_positions;
    int          max_target_positions;
    int          encoder_layers;
    int          encoder_heads;
    int          encoder_ffn_dim;
    int          decoder_layers;
    int          decoder_heads;
    int          decoder_ffn_dim;
    int          vocab_size;
    int          tie_word_embeddings;
    int32_t      decoder_start_token_id;
    int32_t      eos_token_id;
    int32_t      no_timestamps_token_id;
    int32_t      transcribe_token_id;
    int32_t      translate_token_id;
    int32_t      first_timestamp_token_id;
    int          is_multilingual;
    TkmQuantType quant_mode;
    int          quant_group_size;
    TkmKvQuantType kv_quant_mode;
    uint32_t    *suppress_bitmask; /* Optional vocab bitmask (1 = allowed, 0 = suppressed) */
} HfWhisperConfig;

typedef struct {
    HfWhisperConfig cfg;
    TkmTokenizer   *tok;
    TkmRuntime     *enc_rt;
    TkmRuntime     *dec_rt;
    float          *enc_hidden_buf;
    size_t          enc_hidden_elems;
} HfWhisperContext;

static void hf_whisper_clear_suppress_bit(uint32_t *mask, int vocab_size, int tok_id) {
    if (!mask || tok_id < 0 || tok_id >= vocab_size) return;
    mask[tok_id >> 5] &= ~(1u << (tok_id & 31));
}

static void hf_whisper_parse_suppress_list(const char *json, const char *key,
                                           uint32_t *mask, int vocab_size, int32_t eos_id) {
    if (!json || !mask) return;
    const char *p = hf_find_json_key_val(json, key);
    if (!p || *p != '[') return;
    p++;
    while (*p && *p != ']') {
        while (*p && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ',')) p++;
        if (*p == ']' || *p == '\0') break;
        char *endp = NULL;
        long v = strtol(p, &endp, 10);
        if (endp == p) break;
        if (v >= 0 && v < vocab_size && (int32_t)v != eos_id) {
            hf_whisper_clear_suppress_bit(mask, vocab_size, (int)v);
        }
        p = endp;
    }
}

static int hf_parse_whisper_config(const char *model_dir_or_gguf, HfWhisperConfig *wcfg) {
    memset(wcfg, 0, sizeof(*wcfg));
    wcfg->quant_mode       = TKM_QUANT_NONE;
    wcfg->quant_group_size = 128;
    wcfg->kv_quant_mode    = TKM_KV_FP16;

    if (hf_is_gguf_path(model_dir_or_gguf)) {
        TkmGgufFile *gf = tkm_gguf_open(model_dir_or_gguf);
        if (!gf) return 0;
        int64_t iv = 0;
        wcfg->d_model              = tkm_gguf_get_i64(gf, "whisper.embedding_length", &iv) && iv > 0 ? (int)iv : 384;
        wcfg->num_mel_bins         = tkm_gguf_get_i64(gf, "whisper.n_mels", &iv) && iv > 0 ? (int)iv : 80;
        wcfg->max_source_positions = tkm_gguf_get_i64(gf, "whisper.n_audio_ctx", &iv) && iv > 0 ? (int)iv : 1500;
        wcfg->max_target_positions = tkm_gguf_get_i64(gf, "whisper.n_text_ctx", &iv) && iv > 0 ? (int)iv : 448;
        wcfg->encoder_layers       = tkm_gguf_get_i64(gf, "whisper.encoder.block_count", &iv) && iv > 0 ? (int)iv : 4;
        wcfg->encoder_heads        = tkm_gguf_get_i64(gf, "whisper.encoder.attention.head_count", &iv) && iv > 0 ? (int)iv : 6;
        wcfg->encoder_ffn_dim      = tkm_gguf_get_i64(gf, "whisper.encoder.feed_forward_length", &iv) && iv > 0 ? (int)iv : (wcfg->d_model * 4);
        wcfg->decoder_layers       = tkm_gguf_get_i64(gf, "whisper.decoder.block_count", &iv) && iv > 0 ? (int)iv : wcfg->encoder_layers;
        wcfg->decoder_heads        = tkm_gguf_get_i64(gf, "whisper.decoder.attention.head_count", &iv) && iv > 0 ? (int)iv : wcfg->encoder_heads;
        wcfg->decoder_ffn_dim      = tkm_gguf_get_i64(gf, "whisper.decoder.feed_forward_length", &iv) && iv > 0 ? (int)iv : (wcfg->d_model * 4);
        size_t tn = tkm_gguf_get_arr_len(gf, "tokenizer.ggml.tokens");
        wcfg->vocab_size           = tn > 0 ? (int)tn : 51865;
        wcfg->tie_word_embeddings  = tkm_gguf_has_tensor(gf, "decoder.proj_out.weight") ? 0 : 1;
        wcfg->is_multilingual      = (wcfg->vocab_size >= 51865) ? 1 : 0;
        wcfg->eos_token_id         = wcfg->is_multilingual ? 50257 : 50256;
        wcfg->decoder_start_token_id = wcfg->is_multilingual ? 50258 : 50257;
        wcfg->transcribe_token_id  = wcfg->is_multilingual ? 50359 : -1;
        wcfg->translate_token_id   = wcfg->is_multilingual ? 50358 : -1;
        wcfg->no_timestamps_token_id = wcfg->is_multilingual ? 50363 : 50362;
        wcfg->first_timestamp_token_id = wcfg->no_timestamps_token_id + 1;
        tkm_gguf_close(gf);
        return (wcfg->d_model > 0 && wcfg->encoder_layers > 0 && wcfg->decoder_layers > 0);
    }

    char cfg_path[1024], gen_path[1024], st_path[1024];
    snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", model_dir_or_gguf);
    snprintf(gen_path, sizeof(gen_path), "%s/generation_config.json", model_dir_or_gguf);
    snprintf(st_path,  sizeof(st_path),  "%s/model.safetensors", model_dir_or_gguf);

    char *json = hf_read_whole_text(cfg_path, NULL);
    if (!json) return 0;

    wcfg->d_model                = hf_json_get_int(json, "d_model", 384);
    wcfg->num_mel_bins           = hf_json_get_int(json, "num_mel_bins", 80);
    wcfg->max_source_positions   = hf_json_get_int(json, "max_source_positions", 1500);
    wcfg->max_target_positions   = hf_json_get_int(json, "max_target_positions", 448);
    wcfg->encoder_layers         = hf_json_get_int(json, "encoder_layers", 4);
    wcfg->encoder_heads          = hf_json_get_int(json, "encoder_attention_heads", 6);
    wcfg->encoder_ffn_dim        = hf_json_get_int(json, "encoder_ffn_dim", wcfg->d_model * 4);
    wcfg->decoder_layers         = hf_json_get_int(json, "decoder_layers", 4);
    wcfg->decoder_heads          = hf_json_get_int(json, "decoder_attention_heads", 6);
    wcfg->decoder_ffn_dim        = hf_json_get_int(json, "decoder_ffn_dim", wcfg->d_model * 4);
    wcfg->vocab_size             = hf_json_get_int(json, "vocab_size", 51865);
    wcfg->tie_word_embeddings    = hf_json_get_bool(json, "tie_word_embeddings", 1);
    wcfg->is_multilingual        = (wcfg->vocab_size >= 51865) ? 1 : 0;
    wcfg->eos_token_id           = (int32_t)hf_json_get_int(json, "eos_token_id", wcfg->is_multilingual ? 50257 : 50256);
    wcfg->decoder_start_token_id = (int32_t)hf_json_get_int(json, "decoder_start_token_id", wcfg->is_multilingual ? 50258 : 50257);
    wcfg->transcribe_token_id    = wcfg->is_multilingual ? 50359 : -1;
    wcfg->translate_token_id     = wcfg->is_multilingual ? 50358 : -1;
    wcfg->no_timestamps_token_id = wcfg->is_multilingual ? 50363 : 50362;
    wcfg->first_timestamp_token_id = wcfg->no_timestamps_token_id + 1;

    /* Inspect safetensors header for explicit proj_out.weight vs tied embed_tokens */
    FILE *fs = fopen(st_path, "rb");
    if (fs) {
        uint8_t szb[8];
        if (fread(szb, 1, 8, fs) == 8) {
            uint64_t hlen = 0;
            for (int b = 0; b < 8; b++) hlen |= ((uint64_t)szb[b] << (b * 8));
            if (hlen > 0 && hlen < 16ULL * 1024ULL * 1024ULL) {
                char *hdr = (char*)malloc((size_t)hlen + 1);
                if (hdr && fread(hdr, 1, (size_t)hlen, fs) == (size_t)hlen) {
                    hdr[hlen] = '\0';
                    if (hf_hdr_has_tensor(hdr, "proj_out.weight") && !hf_hdr_has_tensor(hdr, "model.decoder.embed_tokens.weight")) {
                        wcfg->tie_word_embeddings = 0;
                    } else if (!hf_hdr_has_tensor(hdr, "proj_out.weight")) {
                        wcfg->tie_word_embeddings = 1;
                    }
                }
                free(hdr);
            }
        }
        fclose(fs);
    }

    int words = (wcfg->vocab_size + 31) / 32;
    wcfg->suppress_bitmask = (uint32_t*)malloc((size_t)words * sizeof(uint32_t));
    if (wcfg->suppress_bitmask) {
        memset(wcfg->suppress_bitmask, 0xFF, (size_t)words * sizeof(uint32_t));
        int rem = wcfg->vocab_size & 31;
        if (rem > 0) wcfg->suppress_bitmask[words - 1] = (1u << rem) - 1u;
        hf_whisper_parse_suppress_list(json, "suppress_tokens", wcfg->suppress_bitmask, wcfg->vocab_size, wcfg->eos_token_id);
        char *gjson = hf_read_whole_text(gen_path, NULL);
        if (gjson) {
            int nts = hf_json_get_int(gjson, "no_timestamps_token_id", -1);
            if (nts > 0) {
                wcfg->no_timestamps_token_id   = (int32_t)nts;
                wcfg->first_timestamp_token_id = (int32_t)(nts + 1);
            }
            hf_whisper_parse_suppress_list(gjson, "suppress_tokens", wcfg->suppress_bitmask, wcfg->vocab_size, wcfg->eos_token_id);
            free(gjson);
        }
    }

    free(json);
    return (wcfg->d_model > 0 && wcfg->encoder_layers > 0 && wcfg->decoder_layers > 0 && wcfg->vocab_size > 0);
}

static void hf_whisper_resolve_special_tokens(const TkmTokenizer *tok, HfWhisperConfig *wcfg) {
    if (!tok || !wcfg) return;
    int32_t id;
    if ((id = tkm_tokenizer_token_to_id(tok, "<|startoftranscript|>")) >= 0) wcfg->decoder_start_token_id = id;
    if ((id = tkm_tokenizer_token_to_id(tok, "<|endoftext|>")) >= 0)         wcfg->eos_token_id = id;
    if ((id = tkm_tokenizer_token_to_id(tok, "<|notimestamps|>")) >= 0) {
        wcfg->no_timestamps_token_id   = id;
        wcfg->first_timestamp_token_id = id + 1;
    }
    if ((id = tkm_tokenizer_token_to_id(tok, "<|transcribe|>")) >= 0) wcfg->transcribe_token_id = id;
    if ((id = tkm_tokenizer_token_to_id(tok, "<|translate|>")) >= 0)  wcfg->translate_token_id  = id;
    if (tkm_tokenizer_token_to_id(tok, "<|en|>") >= 0) wcfg->is_multilingual = 1;
}

static char *hf_synthesize_whisper_encoder_dsl(const HfWhisperConfig *wcfg) {
    int mel_frames = wcfg->max_source_positions * 2;
    int hd = wcfg->d_model / wcfg->encoder_heads;
    int gs = wcfg->quant_group_size > 0 ? wcfg->quant_group_size : 128;
    while (gs > 8 && ((wcfg->d_model % gs) != 0 || (wcfg->encoder_ffn_dim % gs) != 0)) gs /= 2;
    char qline[64] = "";
    if (wcfg->quant_mode == TKM_QUANT_W4A16) snprintf(qline, sizeof(qline), "quant: w4a16(group=%d)\n", gs);
    else if (wcfg->quant_mode == TKM_QUANT_W8A16) snprintf(qline, sizeof(qline), "quant: w8a16(group=%d)\n", gs);

    size_t cap = 4096;
    char *dsl = (char*)malloc(cap);
    if (!dsl) return NULL;
    snprintf(dsl, cap,
        "# Auto-synthesized OpenAI Whisper Audio Encoder by Tokamak v11.0.0 (%dL, d=%d, mels=%d)\n"
        "input: 1x%dx%d\n"
        "prng: pcg32\n"
        "%s\n"
        "flow:\n"
        "  conv1: Conv1D(c=%d, k=3, s=1, p=1, bias=true) -> GELU\n"
        "  conv2: Conv1D(c=%d, k=3, s=2, p=1, bias=true) -> GELU\n"
        "  pos:   PosEmbed1D(len=%d)\n"
        "  enc x %d: {\n"
        "    attn: {\n"
        "      branch: LN(1e-5) -> {\n"
        "        q: FC(%d, bias=true)\n"
        "        k: FC(%d, bias=false)\n"
        "        v: FC(%d, bias=true)\n"
        "      } -> GQA(q=%d, kv=%d, d=%d, causal=false) -> FC(%d, bias=true)\n"
        "      skip: Identity\n"
        "    } -> Add\n"
        "    ffn: {\n"
        "      branch: LN(1e-5) -> FC(%d, bias=true) -> GELU -> FC(%d, bias=true)\n"
        "      skip: Identity\n"
        "    } -> Add\n"
        "  }\n"
        "  norm: LN(1e-5)\n",
        wcfg->encoder_layers, wcfg->d_model, wcfg->num_mel_bins,
        mel_frames, wcfg->num_mel_bins,
        qline,
        wcfg->d_model, wcfg->d_model, wcfg->max_source_positions,
        wcfg->encoder_layers,
        wcfg->d_model, wcfg->d_model, wcfg->d_model,
        wcfg->encoder_heads, wcfg->encoder_heads, hd, wcfg->d_model,
        wcfg->encoder_ffn_dim, wcfg->d_model);
    return dsl;
}

static char *hf_synthesize_whisper_decoder_dsl(const HfWhisperConfig *wcfg, int chunk_seq) {
    if (chunk_seq < 8) chunk_seq = 32;
    int hd = wcfg->d_model / wcfg->decoder_heads;
    int gs = wcfg->quant_group_size > 0 ? wcfg->quant_group_size : 128;
    while (gs > 8 && ((wcfg->d_model % gs) != 0 || (wcfg->decoder_ffn_dim % gs) != 0)) gs /= 2;
    char qline[64] = "";
    if (wcfg->quant_mode == TKM_QUANT_W4A16) snprintf(qline, sizeof(qline), "quant: w4a16(group=%d)\n", gs);
    else if (wcfg->quant_mode == TKM_QUANT_W8A16) snprintf(qline, sizeof(qline), "quant: w8a16(group=%d)\n", gs);

    char head_line[128];
    if (wcfg->tie_word_embeddings) {
        snprintf(head_line, sizeof(head_line), "  head: FC(%d, tie=embed, bias=false, quant=fp16)\n", wcfg->vocab_size);
    } else {
        snprintf(head_line, sizeof(head_line), "  head: FC(%d, bias=false, quant=fp16)\n", wcfg->vocab_size);
    }

    size_t cap = 4096;
    char *dsl = (char*)malloc(cap);
    if (!dsl) return NULL;
    snprintf(dsl, cap,
        "# Auto-synthesized OpenAI Whisper Text Decoder by Tokamak v11.0.0 (%dL, d=%d, vocab=%d)\n"
        "input: tokens %d\n"
        "prng: pcg32\n"
        "%s\n"
        "flow:\n"
        "  embed: Embedding(vocab=%d, dim=%d, quant=fp16)\n"
        "  pos:   PosEmbed1D(len=%d)\n"
        "  dec x %d: {\n"
        "    self_attn: {\n"
        "      branch: LN(1e-5) -> {\n"
        "        q: FC(%d, bias=true)\n"
        "        k: FC(%d, bias=false)\n"
        "        v: FC(%d, bias=true)\n"
        "      } -> GQA(q=%d, kv=%d, d=%d, causal=true) -> FC(%d, bias=true)\n"
        "      skip: Identity\n"
        "    } -> Add\n"
        "    cross_attn: {\n"
        "      branch: LN(1e-5) -> CrossGQA(q=%d, kv=%d, d=%d, ctx_dim=%d, bias=true)\n"
        "      skip: Identity\n"
        "    } -> Add\n"
        "    ffn: {\n"
        "      branch: LN(1e-5) -> FC(%d, bias=true) -> GELU -> FC(%d, bias=true)\n"
        "      skip: Identity\n"
        "    } -> Add\n"
        "  }\n"
        "  norm: LN(1e-5)\n"
        "%s",
        wcfg->decoder_layers, wcfg->d_model, wcfg->vocab_size,
        chunk_seq,
        qline,
        wcfg->vocab_size, wcfg->d_model,
        wcfg->max_target_positions,
        wcfg->decoder_layers,
        wcfg->d_model, wcfg->d_model, wcfg->d_model,
        wcfg->decoder_heads, wcfg->decoder_heads, hd, wcfg->d_model,
        wcfg->decoder_heads, wcfg->decoder_heads, hd, wcfg->d_model,
        wcfg->decoder_ffn_dim, wcfg->d_model,
        head_line);
    return dsl;
}

static HfWeightMap hf_build_whisper_encoder_map(const HfWhisperConfig *wcfg, int is_gguf) {
    HfWeightMap m;
    memset(&m, 0, sizeof(m));
    if (!wcfg) return m;
    int n_layers = wcfg->encoder_layers;
    if (n_layers <= 0 || n_layers > 256) return m;
    size_t max_entries = (size_t)n_layers * 24u + 16u;
    size_t arena_cap   = max_entries * 192u;
    if (max_entries > 8192u || arena_cap > (2u << 20)) return m;
    m.entries   = (TkmSafetensorMapEntry*)calloc(max_entries, sizeof(TkmSafetensorMapEntry));
    m.str_arena = (char*)malloc(arena_cap);
    size_t off  = 0;
    const char *pfx = is_gguf ? "encoder" : "model.encoder";
    char hf[256], tk[160];

    snprintf(hf, sizeof(hf), "%s.conv1.weight", pfx);
    hf_add_map_pair(&m, &off, arena_cap, hf, "conv1.weight", TKM_ST_PERMUTE_CONV1D_OIK);
    snprintf(hf, sizeof(hf), "%s.conv1.bias", pfx);
    hf_add_map_pair(&m, &off, arena_cap, hf, "conv1.bias", TKM_ST_NONE);

    snprintf(hf, sizeof(hf), "%s.conv2.weight", pfx);
    hf_add_map_pair(&m, &off, arena_cap, hf, "conv2.weight", TKM_ST_PERMUTE_CONV1D_OIK);
    snprintf(hf, sizeof(hf), "%s.conv2.bias", pfx);
    hf_add_map_pair(&m, &off, arena_cap, hf, "conv2.bias", TKM_ST_NONE);

    snprintf(hf, sizeof(hf), is_gguf ? "%s.positional_embedding" : "%s.embed_positions.weight", pfx);
    hf_add_map_pair(&m, &off, arena_cap, hf, "pos.weight", TKM_ST_NONE);

    snprintf(hf, sizeof(hf), "%s.layer_norm.weight", pfx);
    hf_add_map_pair(&m, &off, arena_cap, hf, "norm.weight", TKM_ST_NONE);
    snprintf(hf, sizeof(hf), "%s.layer_norm.bias", pfx);
    hf_add_map_pair(&m, &off, arena_cap, hf, "norm.beta", TKM_ST_NONE);

    for (int i = 0; i < wcfg->encoder_layers; i++) {
        snprintf(hf, sizeof(hf), "%s.layers.%d.self_attn_layer_norm.weight", pfx, i);
        snprintf(tk, sizeof(tk), "enc.%d.attn.branch.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);
        snprintf(hf, sizeof(hf), "%s.layers.%d.self_attn_layer_norm.bias", pfx, i);
        snprintf(tk, sizeof(tk), "enc.%d.attn.branch.beta", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

        snprintf(hf, sizeof(hf), "%s.layers.%d.self_attn.q_proj.weight", pfx, i);
        snprintf(tk, sizeof(tk), "enc.%d.attn.branch.q.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hf, sizeof(hf), "%s.layers.%d.self_attn.q_proj.bias", pfx, i);
        snprintf(tk, sizeof(tk), "enc.%d.attn.branch.q.bias", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

        snprintf(hf, sizeof(hf), "%s.layers.%d.self_attn.k_proj.weight", pfx, i);
        snprintf(tk, sizeof(tk), "enc.%d.attn.branch.k.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);

        snprintf(hf, sizeof(hf), "%s.layers.%d.self_attn.v_proj.weight", pfx, i);
        snprintf(tk, sizeof(tk), "enc.%d.attn.branch.v.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hf, sizeof(hf), "%s.layers.%d.self_attn.v_proj.bias", pfx, i);
        snprintf(tk, sizeof(tk), "enc.%d.attn.branch.v.bias", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

        snprintf(hf, sizeof(hf), "%s.layers.%d.self_attn.out_proj.weight", pfx, i);
        snprintf(tk, sizeof(tk), "enc.%d.attn.branch.fc.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hf, sizeof(hf), "%s.layers.%d.self_attn.out_proj.bias", pfx, i);
        snprintf(tk, sizeof(tk), "enc.%d.attn.branch.fc.bias", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

        snprintf(hf, sizeof(hf), "%s.layers.%d.final_layer_norm.weight", pfx, i);
        snprintf(tk, sizeof(tk), "enc.%d.ffn.branch.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);
        snprintf(hf, sizeof(hf), "%s.layers.%d.final_layer_norm.bias", pfx, i);
        snprintf(tk, sizeof(tk), "enc.%d.ffn.branch.beta", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

        snprintf(hf, sizeof(hf), "%s.layers.%d.fc1.weight", pfx, i);
        snprintf(tk, sizeof(tk), "enc.%d.ffn.branch.fc.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hf, sizeof(hf), "%s.layers.%d.fc1.bias", pfx, i);
        snprintf(tk, sizeof(tk), "enc.%d.ffn.branch.fc.bias", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

        snprintf(hf, sizeof(hf), "%s.layers.%d.fc2.weight", pfx, i);
        snprintf(tk, sizeof(tk), "enc.%d.ffn.branch.fc_2.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hf, sizeof(hf), "%s.layers.%d.fc2.bias", pfx, i);
        snprintf(tk, sizeof(tk), "enc.%d.ffn.branch.fc_2.bias", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);
    }
    return m;
}

static HfWeightMap hf_build_whisper_decoder_map(const HfWhisperConfig *wcfg, int is_gguf) {
    HfWeightMap m;
    memset(&m, 0, sizeof(m));
    if (!wcfg) return m;
    int n_layers = wcfg->decoder_layers;
    if (n_layers <= 0 || n_layers > 256) return m;
    size_t max_entries = (size_t)n_layers * 32u + 16u;
    size_t arena_cap   = max_entries * 208u;
    if (max_entries > 16384u || arena_cap > (4u << 20)) return m;
    m.entries   = (TkmSafetensorMapEntry*)calloc(max_entries, sizeof(TkmSafetensorMapEntry));
    m.str_arena = (char*)malloc(arena_cap);
    size_t off  = 0;
    const char *pfx = is_gguf ? "decoder" : "model.decoder";
    char hf[256], tk[160];

    snprintf(hf, sizeof(hf), is_gguf ? "%s.token_embedding.weight" : "%s.embed_tokens.weight", pfx);
    hf_add_map_pair(&m, &off, arena_cap, hf, "embed.weight", TKM_ST_NONE);

    snprintf(hf, sizeof(hf), is_gguf ? "%s.positional_embedding" : "%s.embed_positions.weight", pfx);
    hf_add_map_pair(&m, &off, arena_cap, hf, "pos.weight", TKM_ST_NONE);

    snprintf(hf, sizeof(hf), "%s.layer_norm.weight", pfx);
    hf_add_map_pair(&m, &off, arena_cap, hf, "norm.weight", TKM_ST_NONE);
    snprintf(hf, sizeof(hf), "%s.layer_norm.bias", pfx);
    hf_add_map_pair(&m, &off, arena_cap, hf, "norm.beta", TKM_ST_NONE);

    if (!wcfg->tie_word_embeddings) {
        hf_add_map_pair(&m, &off, arena_cap, is_gguf ? "decoder.proj_out.weight" : "proj_out.weight",
                        "head.weight", TKM_ST_TRANSPOSE_2D);
    }

    for (int i = 0; i < wcfg->decoder_layers; i++) {
        snprintf(hf, sizeof(hf), "%s.layers.%d.self_attn_layer_norm.weight", pfx, i);
        snprintf(tk, sizeof(tk), "dec.%d.self_attn.branch.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);
        snprintf(hf, sizeof(hf), "%s.layers.%d.self_attn_layer_norm.bias", pfx, i);
        snprintf(tk, sizeof(tk), "dec.%d.self_attn.branch.beta", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

        snprintf(hf, sizeof(hf), "%s.layers.%d.self_attn.q_proj.weight", pfx, i);
        snprintf(tk, sizeof(tk), "dec.%d.self_attn.branch.q.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hf, sizeof(hf), "%s.layers.%d.self_attn.q_proj.bias", pfx, i);
        snprintf(tk, sizeof(tk), "dec.%d.self_attn.branch.q.bias", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

        snprintf(hf, sizeof(hf), "%s.layers.%d.self_attn.k_proj.weight", pfx, i);
        snprintf(tk, sizeof(tk), "dec.%d.self_attn.branch.k.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);

        snprintf(hf, sizeof(hf), "%s.layers.%d.self_attn.v_proj.weight", pfx, i);
        snprintf(tk, sizeof(tk), "dec.%d.self_attn.branch.v.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hf, sizeof(hf), "%s.layers.%d.self_attn.v_proj.bias", pfx, i);
        snprintf(tk, sizeof(tk), "dec.%d.self_attn.branch.v.bias", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

        snprintf(hf, sizeof(hf), "%s.layers.%d.self_attn.out_proj.weight", pfx, i);
        snprintf(tk, sizeof(tk), "dec.%d.self_attn.branch.fc.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hf, sizeof(hf), "%s.layers.%d.self_attn.out_proj.bias", pfx, i);
        snprintf(tk, sizeof(tk), "dec.%d.self_attn.branch.fc.bias", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

        snprintf(hf, sizeof(hf), "%s.layers.%d.encoder_attn_layer_norm.weight", pfx, i);
        snprintf(tk, sizeof(tk), "dec.%d.cross_attn.branch.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);
        snprintf(hf, sizeof(hf), "%s.layers.%d.encoder_attn_layer_norm.bias", pfx, i);
        snprintf(tk, sizeof(tk), "dec.%d.cross_attn.branch.beta", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

        snprintf(hf, sizeof(hf), "%s.layers.%d.encoder_attn.q_proj.weight", pfx, i);
        snprintf(tk, sizeof(tk), "dec.%d.cross_attn.branch.q_proj.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hf, sizeof(hf), "%s.layers.%d.encoder_attn.q_proj.bias", pfx, i);
        snprintf(tk, sizeof(tk), "dec.%d.cross_attn.branch.q_proj.bias", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

        snprintf(hf, sizeof(hf), "%s.layers.%d.encoder_attn.k_proj.weight", pfx, i);
        snprintf(tk, sizeof(tk), "dec.%d.cross_attn.branch.k_proj.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);

        snprintf(hf, sizeof(hf), "%s.layers.%d.encoder_attn.v_proj.weight", pfx, i);
        snprintf(tk, sizeof(tk), "dec.%d.cross_attn.branch.v_proj.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hf, sizeof(hf), "%s.layers.%d.encoder_attn.v_proj.bias", pfx, i);
        snprintf(tk, sizeof(tk), "dec.%d.cross_attn.branch.v_proj.bias", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

        snprintf(hf, sizeof(hf), "%s.layers.%d.encoder_attn.out_proj.weight", pfx, i);
        snprintf(tk, sizeof(tk), "dec.%d.cross_attn.branch.out_proj.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hf, sizeof(hf), "%s.layers.%d.encoder_attn.out_proj.bias", pfx, i);
        snprintf(tk, sizeof(tk), "dec.%d.cross_attn.branch.out_proj.bias", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

        snprintf(hf, sizeof(hf), "%s.layers.%d.final_layer_norm.weight", pfx, i);
        snprintf(tk, sizeof(tk), "dec.%d.ffn.branch.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);
        snprintf(hf, sizeof(hf), "%s.layers.%d.final_layer_norm.bias", pfx, i);
        snprintf(tk, sizeof(tk), "dec.%d.ffn.branch.beta", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

        snprintf(hf, sizeof(hf), "%s.layers.%d.fc1.weight", pfx, i);
        snprintf(tk, sizeof(tk), "dec.%d.ffn.branch.fc.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hf, sizeof(hf), "%s.layers.%d.fc1.bias", pfx, i);
        snprintf(tk, sizeof(tk), "dec.%d.ffn.branch.fc.bias", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);

        snprintf(hf, sizeof(hf), "%s.layers.%d.fc2.weight", pfx, i);
        snprintf(tk, sizeof(tk), "dec.%d.ffn.branch.fc_2.weight", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_TRANSPOSE_2D);
        snprintf(hf, sizeof(hf), "%s.layers.%d.fc2.bias", pfx, i);
        snprintf(tk, sizeof(tk), "dec.%d.ffn.branch.fc_2.bias", i);
        hf_add_map_pair(&m, &off, arena_cap, hf, tk, TKM_ST_NONE);
    }
    return m;
}

static void hf_whisper_free(HfWhisperContext *ctx) {
    if (!ctx) return;
    if (ctx->enc_rt) tkm_runtime_free(ctx->enc_rt);
    if (ctx->dec_rt) tkm_runtime_free(ctx->dec_rt);
    if (ctx->tok)    tkm_tokenizer_free(ctx->tok);
    free(ctx->enc_hidden_buf);
    free(ctx->cfg.suppress_bitmask);
    memset(ctx, 0, sizeof(*ctx));
}

static int hf_whisper_init(const char *model_path, const char *quant_cli,
                           const char *kv_quant_cli, int group_ovr,
                           const char *emit_dsl_prefix, HfWhisperContext *out_ctx) {
    memset(out_ctx, 0, sizeof(*out_ctx));
    if (!hf_parse_whisper_config(model_path, &out_ctx->cfg)) return 0;

    if (quant_cli) {
        if (!strcmp(quant_cli, "w4a16") || !strcmp(quant_cli, "int4")) out_ctx->cfg.quant_mode = TKM_QUANT_W4A16;
        else if (!strcmp(quant_cli, "w8a16") || !strcmp(quant_cli, "int8")) out_ctx->cfg.quant_mode = TKM_QUANT_W8A16;
    }
    if (kv_quant_cli && (!strcmp(kv_quant_cli, "int8") || !strcmp(kv_quant_cli, "q8"))) {
        out_ctx->cfg.kv_quant_mode = TKM_KV_INT8;
    }
    if (group_ovr > 0) out_ctx->cfg.quant_group_size = group_ovr;

    out_ctx->tok = hf_load_tokenizer_auto(model_path);
    if (!out_ctx->tok) { hf_whisper_free(out_ctx); return 0; }
    hf_whisper_resolve_special_tokens(out_ctx->tok, &out_ctx->cfg);

    char *enc_dsl = hf_synthesize_whisper_encoder_dsl(&out_ctx->cfg);
    char *dec_dsl = hf_synthesize_whisper_decoder_dsl(&out_ctx->cfg, 32);
    if (!enc_dsl || !dec_dsl) { free(enc_dsl); free(dec_dsl); hf_whisper_free(out_ctx); return 0; }

    if (emit_dsl_prefix && emit_dsl_prefix[0]) {
        char p1[1024], p2[1024];
        snprintf(p1, sizeof(p1), "%s_encoder.tkm", emit_dsl_prefix);
        snprintf(p2, sizeof(p2), "%s_decoder.tkm", emit_dsl_prefix);
        FILE *f1 = fopen(p1, "wb"); if (f1) { fwrite(enc_dsl, 1, strlen(enc_dsl), f1); fclose(f1); }
        FILE *f2 = fopen(p2, "wb"); if (f2) { fwrite(dec_dsl, 1, strlen(dec_dsl), f2); fclose(f2); }
    }

    TkmGraph *eg = (TkmGraph*)calloc(1, sizeof(TkmGraph));
    TkmGraph *dg = (TkmGraph*)calloc(1, sizeof(TkmGraph));
    tkm_parse_dsl(eg, enc_dsl, 1); tkm_optimize_and_bind(eg); tkm_plan_memory_ex(eg, 0);
    tkm_parse_dsl(dg, dec_dsl, 1); tkm_optimize_and_bind(dg); tkm_plan_memory_ex(dg, 0);
    char *ecuda = tkm_codegen_cuda_string(eg);
    char *dcuda = tkm_codegen_cuda_string(dg);
    out_ctx->enc_rt = tkm_runtime_ignite_inference(eg, ecuda);
    out_ctx->dec_rt = tkm_runtime_ignite_inference(dg, dcuda);
    free(ecuda); free(dcuda); tkm_graph_free(eg); tkm_graph_free(dg); free(eg); free(dg); free(enc_dsl); free(dec_dsl);
    if (!out_ctx->enc_rt || !out_ctx->dec_rt) { hf_whisper_free(out_ctx); return 0; }

    int is_gguf = hf_is_gguf_path(model_path);
    HfWeightMap emap = hf_build_whisper_encoder_map(&out_ctx->cfg, is_gguf);
    HfWeightMap dmap = hf_build_whisper_decoder_map(&out_ctx->cfg, is_gguf);
    int eok = is_gguf ? tkm_load_gguf(out_ctx->enc_rt, model_path, emap.entries, emap.count)
                      : tkm_load_safetensors(out_ctx->enc_rt, model_path, emap.entries, emap.count);
    int dok = is_gguf ? tkm_load_gguf(out_ctx->dec_rt, model_path, dmap.entries, dmap.count)
                      : tkm_load_safetensors(out_ctx->dec_rt, model_path, dmap.entries, dmap.count);
    hf_free_weight_map(&emap);
    hf_free_weight_map(&dmap);
    if (!eok || !dok) { hf_whisper_free(out_ctx); return 0; }

    /* Pre-bind dummy cross-context size so decode CUDA Graph captures static max_source_positions */
    int max_src = out_ctx->cfg.max_source_positions;
    int d_mod   = out_ctx->cfg.d_model;
    if (max_src <= 0 || max_src > 16384 || d_mod <= 0 || d_mod > 16384) {
        hf_whisper_free(out_ctx);
        return 0;
    }
    size_t hidden_elems = (size_t)max_src * (size_t)d_mod;
    if (hidden_elems == 0 || hidden_elems > (size_t)(256u << 20)) {
        hf_whisper_free(out_ctx);
        return 0;
    }
    out_ctx->enc_hidden_elems = hidden_elems;
    out_ctx->enc_hidden_buf   = (float*)calloc(hidden_elems, sizeof(float));
    if (!out_ctx->enc_hidden_buf ||
        !tkm_runtime_set_cross_context(out_ctx->dec_rt, out_ctx->enc_hidden_buf,
                                       out_ctx->cfg.max_source_positions, out_ctx->cfg.d_model) ||
        !tkm_runtime_enable_kv_cache_ex(out_ctx->dec_rt, out_ctx->cfg.max_target_positions, out_ctx->cfg.kv_quant_mode)) {
        hf_whisper_free(out_ctx);
        return 0;
    }
    return 1;
}

static int hf_whisper_transcribe_audio(
    HfWhisperContext *ctx,
    const TkmAudio   *audio,
    const char       *lang_code,      /* e.g. "en", "zh", "ja" (default "en") */
    int               translate_task, /* 1 = translate to English, 0 = transcribe */
    int               with_timestamps,
    float             temperature,
    int               max_new_tokens,
    char             *out_text,
    size_t            out_cap,
    double           *out_mel_ms,
    double           *out_enc_ms,
    double           *out_dec_ms,
    int              *out_gen_tokens) {
    if (!ctx || !audio || !out_text || out_cap == 0) return 0;
    out_text[0] = '\0';
    if (max_new_tokens <= 0 || max_new_tokens > ctx->cfg.max_target_positions - 8) {
        max_new_tokens = ctx->cfg.max_target_positions - 8;
    }

    int total_frames_30s = ctx->cfg.max_source_positions * 2;
    size_t chunk_samples = (size_t)TKM_WHISPER_N_SAMPLES;
    size_t total_samples_16k = (size_t)llround((double)audio->num_samples * (double)TKM_WHISPER_SAMPLE_RATE / (double)audio->sample_rate);
    if (total_samples_16k == 0) total_samples_16k = 1;

    TkmAudio mono16 = {0};
    const TkmAudio *wav_use = audio;
    if (audio->sample_rate != TKM_WHISPER_SAMPLE_RATE) {
        if (!tkm_audio_resample(audio, TKM_WHISPER_SAMPLE_RATE, &mono16)) return 0;
        wav_use = &mono16;
    }

    int words = (ctx->cfg.vocab_size + 31) / 32;
    uint32_t *active_mask = NULL;
    if (ctx->cfg.suppress_bitmask) {
        active_mask = (uint32_t*)malloc((size_t)words * sizeof(uint32_t));
        if (active_mask) {
            memcpy(active_mask, ctx->cfg.suppress_bitmask, (size_t)words * sizeof(uint32_t));
            if (!with_timestamps && ctx->cfg.first_timestamp_token_id > 0) {
                for (int v = ctx->cfg.first_timestamp_token_id; v < ctx->cfg.vocab_size; v++) {
                    if (v != ctx->cfg.eos_token_id) hf_whisper_clear_suppress_bit(active_mask, ctx->cfg.vocab_size, v);
                }
            }
            if (ctx->cfg.no_timestamps_token_id >= 0 && !with_timestamps) {
                hf_whisper_clear_suppress_bit(active_mask, ctx->cfg.vocab_size, ctx->cfg.no_timestamps_token_id);
            }
            hf_whisper_clear_suppress_bit(active_mask, ctx->cfg.vocab_size, ctx->cfg.decoder_start_token_id);
        }
    }

    TkmSampleCfg scfg = tkm_sample_cfg_default();
    scfg.temperature        = temperature;
    scfg.repetition_penalty = 1.0f;
    tkm_runtime_set_sample_cfg(ctx->dec_rt, &scfg);

    double sum_mel_ms = 0.0, sum_enc_ms = 0.0, sum_dec_ms = 0.0;
    int sum_gen = 0;
    size_t wpos = 0;

    for (size_t s_off = 0; s_off < wav_use->num_samples; s_off += chunk_samples) {
        size_t rem = wav_use->num_samples - s_off;
        if (s_off > 0 && rem < 1600) break; /* Skip <0.1s trailing silence */
        TkmAudio seg;
        seg.sample_rate = TKM_WHISPER_SAMPLE_RATE;
        seg.channels    = 1;
        seg.num_samples = (rem < chunk_samples) ? rem : chunk_samples;
        seg.samples     = wav_use->samples + s_off;

        double t0 = hf_now_ms();
        float *mel_tm = (float*)malloc((size_t)total_frames_30s * (size_t)ctx->cfg.num_mel_bins * sizeof(float));
        int n_frames  = total_frames_30s;
        int mel_ok    = (mel_tm != NULL) &&
                        tkm_gpu_whisper_log_mel(seg.samples, seg.num_samples,
                                                ctx->cfg.num_mel_bins, total_frames_30s, mel_tm);
        if (!mel_ok) {
            free(mel_tm);
            mel_tm = NULL;
            if (!tkm_audio_whisper_log_mel(&seg, ctx->cfg.num_mel_bins, total_frames_30s, &mel_tm, &n_frames)) {
                free(active_mask); tkm_audio_free(&mono16); return 0;
            }
        }
        sum_mel_ms += (hf_now_ms() - t0);

        double t1 = hf_now_ms();
        size_t got = tkm_runtime_forward(ctx->enc_rt, mel_tm, ctx->enc_hidden_buf, ctx->enc_hidden_elems);
        free(mel_tm);
        if (got != ctx->enc_hidden_elems) {
            free(active_mask); tkm_audio_free(&mono16); return 0;
        }
        tkm_runtime_set_cross_context(ctx->dec_rt, ctx->enc_hidden_buf,
                                      ctx->cfg.max_source_positions, ctx->cfg.d_model);
        sum_enc_ms += (hf_now_ms() - t1);

        int32_t prompt[8];
        int np = 0;
        prompt[np++] = ctx->cfg.decoder_start_token_id;
        if (ctx->cfg.is_multilingual) {
            char ltag[32];
            snprintf(ltag, sizeof(ltag), "<|%s|>", (lang_code && lang_code[0]) ? lang_code : "en");
            int32_t lid = tkm_tokenizer_token_to_id(ctx->tok, ltag);
            if (lid < 0) lid = tkm_tokenizer_token_to_id(ctx->tok, "<|en|>");
            if (lid >= 0) prompt[np++] = lid;
            int32_t task_id = translate_task ? ctx->cfg.translate_token_id : ctx->cfg.transcribe_token_id;
            if (task_id >= 0) prompt[np++] = task_id;
        }
        if (!with_timestamps && ctx->cfg.no_timestamps_token_id >= 0) {
            prompt[np++] = ctx->cfg.no_timestamps_token_id;
        }

        double t2 = hf_now_ms();
        tkm_runtime_reset_kv_cache(ctx->dec_rt);
        if (active_mask) tkm_runtime_set_vocab_bitmask(ctx->dec_rt, active_mask, ctx->cfg.vocab_size);
        else             tkm_runtime_set_vocab_bitmask(ctx->dec_rt, NULL, 0);

        int32_t cur_tok = 0;
        if (!tkm_runtime_prefill_sample_tokens(ctx->dec_rt, prompt, np, &cur_tok)) {
            free(active_mask); tkm_audio_free(&mono16); return 0;
        }

        TkmUtf8Stream u8s;
        tkm_utf8_stream_init(&u8s);
        int step = 0;
        while (step < max_new_tokens && cur_tok != ctx->cfg.eos_token_id) {
            if (cur_tok < ctx->cfg.eos_token_id) {
                char piece[256];
                size_t nch = tkm_tokenizer_decode_stream(ctx->tok, &u8s, cur_tok, 1, piece, sizeof(piece));
                if (nch > 0 && wpos + nch + 1 < out_cap) {
                    memcpy(out_text + wpos, piece, nch);
                    wpos += nch;
                    out_text[wpos] = '\0';
                }
            } else if (with_timestamps && ctx->cfg.first_timestamp_token_id > 0 &&
                       cur_tok >= ctx->cfg.first_timestamp_token_id) {
                char flush_buf[16];
                size_t flen = tkm_utf8_stream_flush(&u8s, flush_buf, sizeof(flush_buf));
                if (flen > 0 && wpos + flen + 1 < out_cap) {
                    memcpy(out_text + wpos, flush_buf, flen);
                    wpos += flen;
                    out_text[wpos] = '\0';
                }
                char ts_tag[32];
                double sec = (double)(cur_tok - ctx->cfg.first_timestamp_token_id) * 0.02;
                int tlen = snprintf(ts_tag, sizeof(ts_tag), "<|%.2f|>", sec);
                if (tlen > 0 && wpos + (size_t)tlen + 1 < out_cap) {
                    memcpy(out_text + wpos, ts_tag, (size_t)tlen);
                    wpos += (size_t)tlen;
                    out_text[wpos] = '\0';
                }
            }
            step++;
            sum_gen++;
            if (step >= max_new_tokens) break;
            if (!tkm_runtime_decode_sample_token(ctx->dec_rt, &cur_tok, &cur_tok)) break;
        }
        char tail[16];
        size_t tlen = tkm_utf8_stream_flush(&u8s, tail, sizeof(tail));
        if (tlen > 0 && wpos + tlen + 1 < out_cap) {
            memcpy(out_text + wpos, tail, tlen);
            wpos += tlen;
            out_text[wpos] = '\0';
        }
        sum_dec_ms += (hf_now_ms() - t2);
    }

    tkm_runtime_set_vocab_bitmask(ctx->dec_rt, NULL, 0);
    free(active_mask);
    tkm_audio_free(&mono16);

    /* Trim leading ASCII spaces as OpenAI Whisper API does */
    size_t lead = 0;
    while (out_text[lead] == ' ') lead++;
    if (lead > 0) memmove(out_text, out_text + lead, strlen(out_text + lead) + 1);

    if (out_mel_ms)     *out_mel_ms     = sum_mel_ms;
    if (out_enc_ms)     *out_enc_ms     = sum_enc_ms;
    if (out_dec_ms)     *out_dec_ms     = sum_dec_ms;
    if (out_gen_tokens) *out_gen_tokens = sum_gen;
    return 1;
}

#endif /* TKM_HF_WHISPER_COMMON_H */
