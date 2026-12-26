// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/*
 * src/tkm_tokenizer.c -- Standalone Zero-Dependency Pure-C BPE Tokenizer
 *   Directly parses HuggingFace tokenizer.json & .gguf tokenizers (ByteLevel & SentencePiece BPE;
 *   GPT-2 / SmolLM2 / Qwen2.5 / Llama-3 / Idefics3) with zero external dependencies. Not linked into libtkm core.
 */
#include "tkm_tokenizer.h"
#include <ctype.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
   String Pool & Internal Data Structures
   ========================================================================= */
typedef struct {
    char  *buf;
    size_t len;
    size_t cap;
} StrPool;

static int pool_init(StrPool *p, size_t init_cap) {
    p->buf = (char*)malloc(init_cap);
    if (!p->buf) return 0;
    p->len = 0;
    p->cap = init_cap;
    return 1;
}

static size_t pool_append(StrPool *p, const void *src, size_t n) {
    if (p->len + n + 1 > p->cap) {
        size_t ncap = p->cap ? p->cap * 2 : 4096;
        while (ncap < p->len + n + 1) ncap *= 2;
        char *nb = (char*)realloc(p->buf, ncap);
        if (!nb) return SIZE_MAX;
        p->buf = nb;
        p->cap = ncap;
    }
    size_t off = p->len;
    if (n > 0) memcpy(p->buf + off, src, n);
    p->buf[off + n] = '\0';
    p->len += n + 1;
    return off;
}

typedef struct {
    size_t   str_off;
    uint32_t str_len;
    int32_t  id;
} VocabHashSlot;

typedef struct {
    uint64_t pair_key;   /* ((uint64_t)(uint32_t)left << 32) | (uint32_t)right */
    int32_t  rank;       /* 0-based priority (lower = merge earlier) */
    int32_t  merged_id;
} MergeHashSlot;

typedef struct {
    size_t   left_off;
    uint32_t left_len;
    size_t   right_off;
    uint32_t right_len;
} RawMergePair;

typedef struct {
    size_t   raw_off;    /* Decoded raw UTF-8 bytes in raw_pool */
    uint32_t raw_len;
    size_t   str_off;    /* Vocab string in str_pool */
    uint32_t str_len;
    uint8_t  present;
    uint8_t  is_special;
} TokenEntry;

typedef struct {
    size_t   str_off;    /* Literal UTF-8 string in str_pool */
    uint32_t str_len;
    int32_t  id;
    uint8_t  special;
} AddedToken;

struct TkmTokenizer {
    StrPool        str_pool;
    StrPool        raw_pool;

    TokenEntry    *id_table;
    int            vocab_cap;
    int            max_id;

    VocabHashSlot *vocab_ht;
    size_t         vocab_ht_mask;

    MergeHashSlot *merge_ht;
    size_t         merge_ht_mask;
    size_t         num_merges;

    AddedToken    *added;
    size_t         num_added;
    uint8_t        added_first_byte[256];

    uint16_t       byte_to_cp[256];
    int16_t        cp_to_byte[512];
    int32_t        byte_tok_id[256];

    int            individual_digits; /* 1 for Qwen2 (\p{N}), 3 for Llama-3 (\p{N}{1,3}), 0 for unlimited */
    int            punct_prefix_let;  /* 1 for [^\r\n\p{L}\p{N}]?\p{L}+ (Llama-3 / Qwen2) */
    int            is_sp_bpe;         /* 1 for SentencePiece BPE ("llama": U+2581 space + <0xHH> byte fallback) */
    float         *sp_scores;         /* Optional per-token score for SentencePiece greedy merge */
    int32_t        sp_byte_tok_id[256];
    int32_t        bos_id;
    int32_t        eos_id;
};

/* =========================================================================
   UTF-8 & GPT-2 ByteLevel Bijection Helpers
   ========================================================================= */
static size_t utf8_encode_cp(uint32_t cp, char *out) {
    if (cp <= 0x7Fu) {
        out[0] = (char)cp;
        return 1;
    } else if (cp <= 0x7FFu) {
        out[0] = (char)(0xC0u | (cp >> 6));
        out[1] = (char)(0x80u | (cp & 0x3Fu));
        return 2;
    } else if (cp <= 0xFFFFu) {
        out[0] = (char)(0xE0u | (cp >> 12));
        out[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        out[2] = (char)(0x80u | (cp & 0x3Fu));
        return 3;
    } else if (cp <= 0x10FFFFu) {
        out[0] = (char)(0xF0u | (cp >> 18));
        out[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        out[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        out[3] = (char)(0x80u | (cp & 0x3Fu));
        return 4;
    }
    out[0] = '?';
    return 1;
}

static size_t utf8_decode_cp(const char *s, size_t len, uint32_t *out_cp) {
    if (len == 0) { *out_cp = 0; return 0; }
    uint8_t b0 = (uint8_t)s[0];
    if (b0 < 0x80u) {
        *out_cp = b0;
        return 1;
    } else if ((b0 & 0xE0u) == 0xC0u && len >= 2 && ((uint8_t)s[1] & 0xC0u) == 0x80u) {
        *out_cp = ((uint32_t)(b0 & 0x1Fu) << 6) | ((uint32_t)s[1] & 0x3Fu);
        return 2;
    } else if ((b0 & 0xF0u) == 0xE0u && len >= 3 &&
               ((uint8_t)s[1] & 0xC0u) == 0x80u && ((uint8_t)s[2] & 0xC0u) == 0x80u) {
        *out_cp = ((uint32_t)(b0 & 0x0Fu) << 12) |
                  (((uint32_t)s[1] & 0x3Fu) << 6) |
                  ((uint32_t)s[2] & 0x3Fu);
        return 3;
    } else if ((b0 & 0xF8u) == 0xF0u && len >= 4 &&
               ((uint8_t)s[1] & 0xC0u) == 0x80u &&
               ((uint8_t)s[2] & 0xC0u) == 0x80u &&
               ((uint8_t)s[3] & 0xC0u) == 0x80u) {
        *out_cp = ((uint32_t)(b0 & 0x07u) << 18) |
                  (((uint32_t)s[1] & 0x3Fu) << 12) |
                  (((uint32_t)s[2] & 0x3Fu) << 6) |
                  ((uint32_t)s[3] & 0x3Fu);
        return 4;
    }
    *out_cp = b0;
    return 1;
}

static void init_gpt2_byte_tables(TkmTokenizer *tok) {
    for (int i = 0; i < 512; i++) tok->cp_to_byte[i] = -1;
    for (int i = 0; i < 256; i++) tok->byte_tok_id[i] = -1;
    uint16_t extra = 0;
    for (int b = 0; b < 256; b++) {
        int direct = ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255));
        uint16_t cp = direct ? (uint16_t)b : (uint16_t)(256u + extra++);
        tok->byte_to_cp[b] = cp;
        tok->cp_to_byte[cp] = (int16_t)b;
    }
}

/* =========================================================================
   Hash Tables (Vocab String -> ID, Merge Pair -> Rank/ID)
   ========================================================================= */
static uint64_t fnv1a_bytes(const char *s, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t mix_u64(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

static int vocab_ht_init(TkmTokenizer *tok, size_t min_entries) {
    size_t cap = 1024;
    while (cap < min_entries * 2 + 256) cap <<= 1;
    tok->vocab_ht = (VocabHashSlot*)malloc(cap * sizeof(VocabHashSlot));
    if (!tok->vocab_ht) return 0;
    for (size_t i = 0; i < cap; i++) {
        tok->vocab_ht[i].str_off = 0;
        tok->vocab_ht[i].str_len = 0;
        tok->vocab_ht[i].id      = -1;
    }
    tok->vocab_ht_mask = cap - 1;
    return 1;
}

static void vocab_ht_put(TkmTokenizer *tok, size_t str_off, uint32_t str_len, int32_t id) {
    const char *s = tok->str_pool.buf + str_off;
    size_t idx = (size_t)fnv1a_bytes(s, str_len) & tok->vocab_ht_mask;
    for (;;) {
        VocabHashSlot *sl = &tok->vocab_ht[idx];
        if (sl->id < 0) {
            sl->str_off = str_off;
            sl->str_len = str_len;
            sl->id      = id;
            return;
        }
        if (sl->str_len == str_len && !memcmp(tok->str_pool.buf + sl->str_off, s, str_len)) {
            sl->id = id;
            return;
        }
        idx = (idx + 1) & tok->vocab_ht_mask;
    }
}

static int32_t vocab_ht_get(const TkmTokenizer *tok, const char *s, size_t len) {
    if (!tok->vocab_ht) return -1;
    size_t idx = (size_t)fnv1a_bytes(s, len) & tok->vocab_ht_mask;
    for (;;) {
        const VocabHashSlot *sl = &tok->vocab_ht[idx];
        if (sl->id < 0) return -1;
        if (sl->str_len == len && !memcmp(tok->str_pool.buf + sl->str_off, s, len)) {
            return sl->id;
        }
        idx = (idx + 1) & tok->vocab_ht_mask;
    }
}

static int merge_ht_init(TkmTokenizer *tok, size_t min_entries) {
    size_t cap = 1024;
    while (cap < min_entries * 2 + 256) cap <<= 1;
    tok->merge_ht = (MergeHashSlot*)malloc(cap * sizeof(MergeHashSlot));
    if (!tok->merge_ht) return 0;
    for (size_t i = 0; i < cap; i++) {
        tok->merge_ht[i].pair_key  = UINT64_MAX;
        tok->merge_ht[i].rank      = INT_MAX;
        tok->merge_ht[i].merged_id = -1;
    }
    tok->merge_ht_mask = cap - 1;
    return 1;
}

static void merge_ht_put(TkmTokenizer *tok, int32_t left_id, int32_t right_id, int32_t rank, int32_t merged_id) {
    uint64_t key = ((uint64_t)(uint32_t)left_id << 32) | (uint32_t)right_id;
    size_t idx = (size_t)mix_u64(key) & tok->merge_ht_mask;
    for (;;) {
        MergeHashSlot *sl = &tok->merge_ht[idx];
        if (sl->pair_key == UINT64_MAX) {
            sl->pair_key  = key;
            sl->rank      = rank;
            sl->merged_id = merged_id;
            return;
        }
        if (sl->pair_key == key) {
            if (rank < sl->rank) {
                sl->rank      = rank;
                sl->merged_id = merged_id;
            }
            return;
        }
        idx = (idx + 1) & tok->merge_ht_mask;
    }
}

static const MergeHashSlot *merge_ht_get(const TkmTokenizer *tok, int32_t left_id, int32_t right_id) {
    if (!tok->merge_ht) return NULL;
    uint64_t key = ((uint64_t)(uint32_t)left_id << 32) | (uint32_t)right_id;
    size_t idx = (size_t)mix_u64(key) & tok->merge_ht_mask;
    for (;;) {
        const MergeHashSlot *sl = &tok->merge_ht[idx];
        if (sl->pair_key == UINT64_MAX) return NULL;
        if (sl->pair_key == key) return sl;
        idx = (idx + 1) & tok->merge_ht_mask;
    }
}

static int ensure_id_capacity(TkmTokenizer *tok, int id) {
    if (id < 0 || id >= 16777216) return 0;
    if (id >= tok->vocab_cap) {
        size_t ncap = tok->vocab_cap ? (size_t)tok->vocab_cap * 2u : 4096u;
        while (ncap <= (size_t)id) ncap *= 2u;
        if (ncap > 33554432u) return 0;
        TokenEntry *nt = (TokenEntry*)realloc(tok->id_table, ncap * sizeof(TokenEntry));
        if (!nt) return 0;
        memset(nt + tok->vocab_cap, 0, (ncap - (size_t)tok->vocab_cap) * sizeof(TokenEntry));
        tok->id_table  = nt;
        tok->vocab_cap = (int)ncap;
    }
    if (id > tok->max_id) tok->max_id = id;
    return 1;
}

/* =========================================================================
   Minimal Bounds-Checked JSON Scanner for tokenizer.json
   ========================================================================= */
typedef struct {
    const char *p;
    const char *end;
    char       *scratch;
    size_t      scratch_cap;
} JsonScan;

static void js_skip_ws(JsonScan *c) {
    while (c->p < c->end) {
        unsigned char ch = (unsigned char)*c->p;
        if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') c->p++;
        else break;
    }
}

static int js_hex_val(char ch) {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
    if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
    return -1;
}

static int js_ensure_scratch(JsonScan *c, size_t need) {
    if (need <= c->scratch_cap) return 1;
    size_t ncap = c->scratch_cap ? c->scratch_cap * 2 : 4096;
    while (ncap < need) ncap *= 2;
    char *nb = (char*)realloc(c->scratch, ncap);
    if (!nb) return 0;
    c->scratch = nb;
    c->scratch_cap = ncap;
    return 1;
}

static int js_parse_str(JsonScan *c, size_t *out_len) {
    js_skip_ws(c);
    if (c->p >= c->end || *c->p != '"') return 0;
    c->p++;
    size_t w = 0;
    while (c->p < c->end) {
        char ch = *c->p++;
        if (ch == '"') {
            if (!js_ensure_scratch(c, w + 1)) return 0;
            c->scratch[w] = '\0';
            if (out_len) *out_len = w;
            return 1;
        }
        if (!js_ensure_scratch(c, w + 8)) return 0;
        if (ch == '\\') {
            if (c->p >= c->end) return 0;
            char esc = *c->p++;
            switch (esc) {
                case '"':  c->scratch[w++] = '"';  break;
                case '\\': c->scratch[w++] = '\\'; break;
                case '/':  c->scratch[w++] = '/';  break;
                case 'b':  c->scratch[w++] = '\b'; break;
                case 'f':  c->scratch[w++] = '\f'; break;
                case 'n':  c->scratch[w++] = '\n'; break;
                case 'r':  c->scratch[w++] = '\r'; break;
                case 't':  c->scratch[w++] = '\t'; break;
                case 'u': {
                    if (c->end - c->p < 4) return 0;
                    int h0 = js_hex_val(c->p[0]), h1 = js_hex_val(c->p[1]);
                    int h2 = js_hex_val(c->p[2]), h3 = js_hex_val(c->p[3]);
                    if ((h0 | h1 | h2 | h3) < 0) return 0;
                    uint32_t cp = (uint32_t)((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                    c->p += 4;
                    if (cp >= 0xD800u && cp <= 0xDBFFu && c->end - c->p >= 6 &&
                        c->p[0] == '\\' && c->p[1] == 'u') {
                        int l0 = js_hex_val(c->p[2]), l1 = js_hex_val(c->p[3]);
                        int l2 = js_hex_val(c->p[4]), l3 = js_hex_val(c->p[5]);
                        if ((l0 | l1 | l2 | l3) >= 0) {
                            uint32_t lo = (uint32_t)((l0 << 12) | (l1 << 8) | (l2 << 4) | l3);
                            if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                                c->p += 6;
                            }
                        }
                    }
                    w += utf8_encode_cp(cp, c->scratch + w);
                    break;
                }
                default: return 0;
            }
        } else {
            c->scratch[w++] = ch;
        }
    }
    return 0;
}

static int js_parse_i64(JsonScan *c, int64_t *out) {
    js_skip_ws(c);
    if (c->p >= c->end) return 0;
    int neg = 0;
    if (*c->p == '-') { neg = 1; c->p++; }
    if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return 0;
    int64_t v = 0;
    while (c->p < c->end && isdigit((unsigned char)*c->p)) {
        v = v * 10 + (*c->p - '0');
        c->p++;
    }
    if (c->p < c->end && (*c->p == '.' || *c->p == 'e' || *c->p == 'E')) {
        while (c->p < c->end && (isalnum((unsigned char)*c->p) || *c->p == '.' || *c->p == '+' || *c->p == '-'))
            c->p++;
    }
    *out = neg ? -v : v;
    return 1;
}

static int js_parse_bool(JsonScan *c, int *out) {
    js_skip_ws(c);
    if (c->end - c->p >= 4 && !memcmp(c->p, "true", 4))  { c->p += 4; *out = 1; return 1; }
    if (c->end - c->p >= 5 && !memcmp(c->p, "false", 5)) { c->p += 5; *out = 0; return 1; }
    return 0;
}

static int js_skip_val(JsonScan *c, int depth) {
    if (depth > 64) return 0;
    js_skip_ws(c);
    if (c->p >= c->end) return 0;
    char ch = *c->p;
    if (ch == '"') return js_parse_str(c, NULL);
    if (ch == '{') {
        c->p++;
        js_skip_ws(c);
        if (c->p < c->end && *c->p == '}') { c->p++; return 1; }
        for (;;) {
            if (!js_parse_str(c, NULL)) return 0;
            js_skip_ws(c);
            if (c->p >= c->end || *c->p != ':') return 0;
            c->p++;
            if (!js_skip_val(c, depth + 1)) return 0;
            js_skip_ws(c);
            if (c->p >= c->end) return 0;
            if (*c->p == '}') { c->p++; return 1; }
            if (*c->p != ',') return 0;
            c->p++;
        }
    }
    if (ch == '[') {
        c->p++;
        js_skip_ws(c);
        if (c->p < c->end && *c->p == ']') { c->p++; return 1; }
        for (;;) {
            if (!js_skip_val(c, depth + 1)) return 0;
            js_skip_ws(c);
            if (c->p >= c->end) return 0;
            if (*c->p == ']') { c->p++; return 1; }
            if (*c->p != ',') return 0;
            c->p++;
        }
    }
    while (c->p < c->end) {
        char k = *c->p;
        if (k == ',' || k == '}' || k == ']' || k == ' ' || k == '\t' || k == '\n' || k == '\r')
            break;
        c->p++;
    }
    return 1;
}

/* =========================================================================
   tokenizer.json Section Parsers (vocab, merges, added_tokens, pre_tokenizer)
   ========================================================================= */
typedef struct {
    size_t   str_off;
    uint32_t str_len;
    int32_t  id;
} RawVocabPair;

static int register_vocab_token(TkmTokenizer *tok, const char *s, size_t slen, int32_t id, int is_added_literal) {
    if (!ensure_id_capacity(tok, id)) return 0;
    size_t soff = pool_append(&tok->str_pool, s, slen);
    if (soff == SIZE_MAX) return 0;
    vocab_ht_put(tok, soff, (uint32_t)slen, id);

    uint8_t *raw_tmp = (uint8_t*)malloc(slen + 4);
    if (!raw_tmp) return 0;
    size_t rlen = 0;

    if (is_added_literal) {
        if (slen > 0) memcpy(raw_tmp, s, slen);
        rlen = slen;
    } else if (slen == 6 && s[0] == '<' && s[1] == '0' && (s[2] == 'x' || s[2] == 'X') && s[5] == '>') {
        int hi = js_hex_val(s[3]), lo = js_hex_val(s[4]);
        if (hi >= 0 && lo >= 0) {
            raw_tmp[0] = (uint8_t)((hi << 4) | lo);
            rlen = 1;
            if (tok->byte_tok_id[raw_tmp[0]] < 0) tok->byte_tok_id[raw_tmp[0]] = id;
        } else {
            memcpy(raw_tmp, s, slen);
            rlen = slen;
        }
    } else {
        size_t pos = 0;
        int all_bl = 1;
        while (pos < slen) {
            uint32_t cp = 0;
            size_t adv = utf8_decode_cp(s + pos, slen - pos, &cp);
            if (adv == 0 || cp >= 512u || tok->cp_to_byte[cp] < 0) {
                all_bl = 0;
                break;
            }
            raw_tmp[rlen++] = (uint8_t)tok->cp_to_byte[cp];
            pos += adv;
        }
        if (!all_bl) {
            memcpy(raw_tmp, s, slen);
            rlen = slen;
        }
    }

    size_t roff = pool_append(&tok->raw_pool, raw_tmp, rlen);
    free(raw_tmp);
    if (roff == SIZE_MAX) return 0;

    tok->id_table[id].raw_off    = roff;
    tok->id_table[id].raw_len    = (uint32_t)rlen;
    tok->id_table[id].present    = 1;
    tok->id_table[id].is_special = is_added_literal ? 1 : 0;
    return 1;
}

static int parse_pre_tokenizer_hints(TkmTokenizer *tok, JsonScan *c) {
    const char *start = c->p;
    if (!js_skip_val(c, 1)) return 0;
    size_t span = (size_t)(c->p - start);
    /* Inspect raw JSON slice for pre-tokenizer traits without brittle schema coupling */
    for (size_t i = 0; i + 20 < span; i++) {
        if (!memcmp(start + i, "\"individual_digits\"", 19)) {
            const char *q = start + i + 19;
            while (q < c->p && (*q == ':' || *q == ' ' || *q == '\t' || *q == '\n' || *q == '\r')) q++;
            if (c->p - q >= 4 && !memcmp(q, "true", 4)) tok->individual_digits = 1;
        }
        if (!memcmp(start + i, "\\p{N}{1,3}", 10)) {
            if (tok->individual_digits == 0) tok->individual_digits = 3;
        }
        if (!memcmp(start + i, "[^\\r\\n\\p{L}\\p{N}]?\\p{L}+", 24)) {
            tok->punct_prefix_let = 1;
        }
    }
    return 1;
}

static int parse_added_tokens(TkmTokenizer *tok, JsonScan *c) {
    js_skip_ws(c);
    if (c->p >= c->end || *c->p != '[') return 0;
    c->p++;
    js_skip_ws(c);
    if (c->p < c->end && *c->p == ']') { c->p++; return 1; }

    size_t cap = 64;
    if (tok->added) {
        free(tok->added);
        tok->added = NULL;
    }
    tok->num_added = 0;
    tok->added = (AddedToken*)malloc(cap * sizeof(AddedToken));
    if (!tok->added) return 0;

    for (;;) {
        js_skip_ws(c);
        if (c->p >= c->end || *c->p != '{') return 0;
        c->p++;

        int64_t id = -1;
        int special = 0;
        size_t content_off = SIZE_MAX;
        uint32_t content_len = 0;

        js_skip_ws(c);
        if (c->p < c->end && *c->p == '}') {
            c->p++;
        } else {
            for (;;) {
                size_t klen = 0;
                if (!js_parse_str(c, &klen)) return 0;
                char key[32];
                snprintf(key, sizeof(key), "%s", c->scratch);
                js_skip_ws(c);
                if (c->p >= c->end || *c->p != ':') return 0;
                c->p++;

                if (!strcmp(key, "id")) {
                    if (!js_parse_i64(c, &id)) return 0;
                } else if (!strcmp(key, "content")) {
                    size_t slen = 0;
                    if (!js_parse_str(c, &slen)) return 0;
                    content_off = pool_append(&tok->str_pool, c->scratch, slen);
                    content_len = (uint32_t)slen;
                } else if (!strcmp(key, "special")) {
                    if (!js_parse_bool(c, &special)) return 0;
                } else {
                    if (!js_skip_val(c, 2)) return 0;
                }
                js_skip_ws(c);
                if (c->p >= c->end) return 0;
                if (*c->p == '}') { c->p++; break; }
                if (*c->p != ',') return 0;
                c->p++;
            }
        }

        if (id >= 0 && content_off != SIZE_MAX && content_len > 0) {
            if (tok->num_added >= cap) {
                cap *= 2;
                AddedToken *na = (AddedToken*)realloc(tok->added, cap * sizeof(AddedToken));
                if (!na) return 0;
                tok->added = na;
            }
            tok->added[tok->num_added].str_off = content_off;
            tok->added[tok->num_added].str_len = content_len;
            tok->added[tok->num_added].id      = (int32_t)id;
            tok->added[tok->num_added].special = (uint8_t)special;
            tok->num_added++;
        }

        js_skip_ws(c);
        if (c->p >= c->end) return 0;
        if (*c->p == ']') { c->p++; break; }
        if (*c->p != ',') return 0;
        c->p++;
    }
    return 1;
}

static int parse_model_object(TkmTokenizer *tok, JsonScan *c,
                              RawVocabPair **out_vocab, size_t *out_nv,
                              RawMergePair **out_merges, size_t *out_nm) {
    js_skip_ws(c);
    if (c->p >= c->end || *c->p != '{') return 0;
    c->p++;
    js_skip_ws(c);
    if (c->p < c->end && *c->p == '}') { c->p++; return 1; }

    size_t v_cap = 4096, v_cnt = 0;
    RawVocabPair *v_arr = (RawVocabPair*)malloc(v_cap * sizeof(RawVocabPair));
    size_t m_cap = 4096, m_cnt = 0;
    RawMergePair *m_arr = (RawMergePair*)malloc(m_cap * sizeof(RawMergePair));
    if (!v_arr || !m_arr) { free(v_arr); free(m_arr); return 0; }

    for (;;) {
        size_t klen = 0;
        if (!js_parse_str(c, &klen)) { free(v_arr); free(m_arr); return 0; }
        char mkey[32];
        snprintf(mkey, sizeof(mkey), "%s", c->scratch);
        js_skip_ws(c);
        if (c->p >= c->end || *c->p != ':') { free(v_arr); free(m_arr); return 0; }
        c->p++;

        if (!strcmp(mkey, "vocab")) {
            js_skip_ws(c);
            if (c->p >= c->end || *c->p != '{') { free(v_arr); free(m_arr); return 0; }
            c->p++;
            js_skip_ws(c);
            if (c->p < c->end && *c->p == '}') {
                c->p++;
            } else {
                for (;;) {
                    size_t slen = 0;
                    if (!js_parse_str(c, &slen)) { free(v_arr); free(m_arr); return 0; }
                    size_t soff = pool_append(&tok->str_pool, c->scratch, slen);
                    js_skip_ws(c);
                    if (c->p >= c->end || *c->p != ':') { free(v_arr); free(m_arr); return 0; }
                    c->p++;
                    int64_t tid = 0;
                    if (!js_parse_i64(c, &tid) || soff == SIZE_MAX ||
                        tid < 0 || tid > (int64_t)INT32_MAX || slen > (size_t)UINT32_MAX) {
                        free(v_arr); free(m_arr); return 0;
                    }
                    if (v_cnt >= v_cap) {
                        v_cap *= 2;
                        RawVocabPair *nv = (RawVocabPair*)realloc(v_arr, v_cap * sizeof(RawVocabPair));
                        if (!nv) { free(v_arr); free(m_arr); return 0; }
                        v_arr = nv;
                    }
                    v_arr[v_cnt].str_off = soff;
                    v_arr[v_cnt].str_len = (uint32_t)slen;
                    v_arr[v_cnt].id      = (int32_t)tid;
                    v_cnt++;

                    js_skip_ws(c);
                    if (c->p >= c->end) { free(v_arr); free(m_arr); return 0; }
                    if (*c->p == '}') { c->p++; break; }
                    if (*c->p != ',') { free(v_arr); free(m_arr); return 0; }
                    c->p++;
                }
            }
        } else if (!strcmp(mkey, "merges")) {
            js_skip_ws(c);
            if (c->p >= c->end || *c->p != '[') { free(v_arr); free(m_arr); return 0; }
            c->p++;
            js_skip_ws(c);
            if (c->p < c->end && *c->p == ']') {
                c->p++;
            } else {
                for (;;) {
                    js_skip_ws(c);
                    if (c->p >= c->end) { free(v_arr); free(m_arr); return 0; }
                    size_t loff = 0, roff = 0, llen = 0, rlen = 0;
                    if (*c->p == '[') {
                        /* Array merge format: ["left", "right"] */
                        c->p++;
                        if (!js_parse_str(c, &llen)) { free(v_arr); free(m_arr); return 0; }
                        loff = pool_append(&tok->str_pool, c->scratch, llen);
                        js_skip_ws(c);
                        if (c->p >= c->end || *c->p != ',') { free(v_arr); free(m_arr); return 0; }
                        c->p++;
                        if (!js_parse_str(c, &rlen)) { free(v_arr); free(m_arr); return 0; }
                        roff = pool_append(&tok->str_pool, c->scratch, rlen);
                        js_skip_ws(c);
                        if (c->p >= c->end || *c->p != ']') { free(v_arr); free(m_arr); return 0; }
                        c->p++;
                    } else {
                        /* String merge format: "left right" */
                        size_t pair_len = 0;
                        if (!js_parse_str(c, &pair_len)) { free(v_arr); free(m_arr); return 0; }
                        const char *sp = (const char*)memchr(c->scratch, ' ', pair_len);
                        if (!sp) { free(v_arr); free(m_arr); return 0; }
                        llen = (size_t)(sp - c->scratch);
                        rlen = pair_len - llen - 1;
                        loff = pool_append(&tok->str_pool, c->scratch, llen);
                        roff = pool_append(&tok->str_pool, sp + 1, rlen);
                    }
                    if (loff == SIZE_MAX || roff == SIZE_MAX) { free(v_arr); free(m_arr); return 0; }
                    if (m_cnt >= m_cap) {
                        m_cap *= 2;
                        RawMergePair *nm = (RawMergePair*)realloc(m_arr, m_cap * sizeof(RawMergePair));
                        if (!nm) { free(v_arr); free(m_arr); return 0; }
                        m_arr = nm;
                    }
                    m_arr[m_cnt].left_off  = loff;
                    m_arr[m_cnt].left_len  = (uint32_t)llen;
                    m_arr[m_cnt].right_off = roff;
                    m_arr[m_cnt].right_len = (uint32_t)rlen;
                    m_cnt++;

                    js_skip_ws(c);
                    if (c->p >= c->end) { free(v_arr); free(m_arr); return 0; }
                    if (*c->p == ']') { c->p++; break; }
                    if (*c->p != ',') { free(v_arr); free(m_arr); return 0; }
                    c->p++;
                }
            }
        } else {
            if (!js_skip_val(c, 2)) { free(v_arr); free(m_arr); return 0; }
        }

        js_skip_ws(c);
        if (c->p >= c->end) { free(v_arr); free(m_arr); return 0; }
        if (*c->p == '}') { c->p++; break; }
        if (*c->p != ',') { free(v_arr); free(m_arr); return 0; }
        c->p++;
    }

    *out_vocab  = v_arr;
    *out_nv     = v_cnt;
    *out_merges = m_arr;
    *out_nm     = m_cnt;
    return 1;
}

static int cmp_added_desc(const void *a, const void *b) {
    const AddedToken *pa = (const AddedToken*)a;
    const AddedToken *pb = (const AddedToken*)b;
    if (pa->str_len != pb->str_len) return (pb->str_len > pa->str_len) ? 1 : -1;
    return (pa->id > pb->id) - (pa->id < pb->id);
}

static void auto_detect_bos_eos(TkmTokenizer *tok) {
    static const char *bos_candidates[] = {
        "<|begin_of_text|>", "<|im_start|>", "<s>", "<|endoftext|>", NULL
    };
    static const char *eos_candidates[] = {
        "<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<|endoftext|>", "</s>", NULL
    };
    for (int i = 0; bos_candidates[i]; i++) {
        int32_t id = tkm_tokenizer_token_to_id(tok, bos_candidates[i]);
        if (id >= 0) { tok->bos_id = id; break; }
    }
    for (int i = 0; eos_candidates[i]; i++) {
        int32_t id = tkm_tokenizer_token_to_id(tok, eos_candidates[i]);
        if (id >= 0) { tok->eos_id = id; break; }
    }
}

/* =========================================================================
   Public Loader & Lifecycle
   ========================================================================= */
TkmTokenizer *tkm_tokenizer_load_buffer(const char *json_data, size_t json_len) {
    if (!json_data || json_len < 2) return NULL;

    TkmTokenizer *tok = (TkmTokenizer*)calloc(1, sizeof(TkmTokenizer));
    if (!tok) return NULL;
    tok->max_id = -1;
    tok->bos_id = -1;
    tok->eos_id = -1;
    init_gpt2_byte_tables(tok);

    if (!pool_init(&tok->str_pool, 1024 * 1024) || !pool_init(&tok->raw_pool, 1024 * 1024)) {
        tkm_tokenizer_free(tok);
        return NULL;
    }

    JsonScan cur;
    cur.p           = json_data;
    cur.end         = json_data + json_len;
    cur.scratch     = NULL;
    cur.scratch_cap = 0;

    RawVocabPair *raw_vocab  = NULL;
    size_t        num_vocab  = 0;
    RawMergePair *raw_merges = NULL;
    size_t        num_merges = 0;

    js_skip_ws(&cur);
    if (cur.p >= cur.end || *cur.p != '{') {
        free(cur.scratch);
        tkm_tokenizer_free(tok);
        return NULL;
    }
    cur.p++;

    int ok = 1;
    js_skip_ws(&cur);
    if (cur.p < cur.end && *cur.p != '}') {
        for (;;) {
            size_t klen = 0;
            if (!js_parse_str(&cur, &klen)) { ok = 0; break; }
            char rkey[64];
            snprintf(rkey, sizeof(rkey), "%s", cur.scratch);
            js_skip_ws(&cur);
            if (cur.p >= cur.end || *cur.p != ':') { ok = 0; break; }
            cur.p++;

            if (!strcmp(rkey, "added_tokens")) {
                if (!parse_added_tokens(tok, &cur)) { ok = 0; break; }
            } else if (!strcmp(rkey, "pre_tokenizer")) {
                if (!parse_pre_tokenizer_hints(tok, &cur)) { ok = 0; break; }
            } else if (!strcmp(rkey, "model")) {
                if (!parse_model_object(tok, &cur, &raw_vocab, &num_vocab, &raw_merges, &num_merges)) {
                    ok = 0;
                    break;
                }
            } else {
                if (!js_skip_val(&cur, 1)) { ok = 0; break; }
            }

            js_skip_ws(&cur);
            if (cur.p >= cur.end) { ok = 0; break; }
            if (*cur.p == '}') { cur.p++; break; }
            if (*cur.p != ',') { ok = 0; break; }
            cur.p++;
        }
    }
    free(cur.scratch);

    if (!ok || (num_vocab == 0 && tok->num_added == 0)) {
        free(raw_vocab);
        free(raw_merges);
        tkm_tokenizer_free(tok);
        return NULL;
    }

    if (!vocab_ht_init(tok, num_vocab + tok->num_added + 256)) {
        free(raw_vocab);
        free(raw_merges);
        tkm_tokenizer_free(tok);
        return NULL;
    }

    /* Register base ByteLevel vocabulary */
    for (size_t i = 0; i < num_vocab; i++) {
        /* Copy string before pool_append may reallocate tok->str_pool.buf */
        uint32_t slen = raw_vocab[i].str_len;
        char *tmp = (char*)malloc(slen + 1);
        if (!tmp) { ok = 0; break; }
        memcpy(tmp, tok->str_pool.buf + raw_vocab[i].str_off, slen);
        tmp[slen] = '\0';
        ok = register_vocab_token(tok, tmp, slen, raw_vocab[i].id, 0);
        free(tmp);
        if (!ok) break;
    }

    /* Register added/special tokens (literal UTF-8) */
    for (size_t i = 0; ok && i < tok->num_added; i++) {
        uint32_t slen = tok->added[i].str_len;
        char *tmp = (char*)malloc(slen + 1);
        if (!tmp) { ok = 0; break; }
        memcpy(tmp, tok->str_pool.buf + tok->added[i].str_off, slen);
        tmp[slen] = '\0';
        if (!ensure_id_capacity(tok, tok->added[i].id)) { free(tmp); ok = 0; break; }
        vocab_ht_put(tok, tok->added[i].str_off, slen, tok->added[i].id);
        size_t roff = pool_append(&tok->raw_pool, tmp, slen);
        free(tmp);
        if (roff == SIZE_MAX) { ok = 0; break; }
        tok->id_table[tok->added[i].id].raw_off    = roff;
        tok->id_table[tok->added[i].id].raw_len    = slen;
        tok->id_table[tok->added[i].id].present    = 1;
        tok->id_table[tok->added[i].id].is_special = tok->added[i].special;
    }

    /* Populate single-byte GPT-2 ByteLevel token IDs */
    for (int b = 0; b < 256; b++) {
        char bl[8];
        size_t bl_len = utf8_encode_cp(tok->byte_to_cp[b], bl);
        int32_t id = vocab_ht_get(tok, bl, bl_len);
        if (id >= 0) tok->byte_tok_id[b] = id;
    }

    /* Build ranked merge pair hash table */
    if (ok && num_merges > 0) {
        if (!merge_ht_init(tok, num_merges)) ok = 0;
        char *cat_buf = NULL;
        size_t cat_cap = 0;
        for (size_t r = 0; ok && r < num_merges; r++) {
            const char *ls = tok->str_pool.buf + raw_merges[r].left_off;
            const char *rs = tok->str_pool.buf + raw_merges[r].right_off;
            uint32_t llen = raw_merges[r].left_len;
            uint32_t rlen = raw_merges[r].right_len;
            int32_t lid = vocab_ht_get(tok, ls, llen);
            int32_t rid = vocab_ht_get(tok, rs, rlen);
            if (lid < 0 || rid < 0) continue;

            size_t tot = (size_t)llen + rlen;
            if (tot + 1 > cat_cap) {
                cat_cap = (tot + 64) * 2;
                char *nc = (char*)realloc(cat_buf, cat_cap);
                if (!nc) { ok = 0; break; }
                cat_buf = nc;
            }
            memcpy(cat_buf, ls, llen);
            memcpy(cat_buf + llen, rs, rlen);
            int32_t mid = vocab_ht_get(tok, cat_buf, tot);
            if (mid >= 0) {
                merge_ht_put(tok, lid, rid, (int32_t)r, mid);
                tok->num_merges++;
            }
        }
        free(cat_buf);
    }

    free(raw_vocab);
    free(raw_merges);

    if (!ok) {
        tkm_tokenizer_free(tok);
        return NULL;
    }

    if (tok->num_added > 1) {
        qsort(tok->added, tok->num_added, sizeof(AddedToken), cmp_added_desc);
    }
    for (size_t i = 0; i < tok->num_added; i++) {
        uint8_t fb = (uint8_t)tok->str_pool.buf[tok->added[i].str_off];
        tok->added_first_byte[fb] = 1;
    }
    auto_detect_bos_eos(tok);
    return tok;
}

TkmTokenizer *tkm_tokenizer_load(const char *tokenizer_json_path) {
    if (!tokenizer_json_path) return NULL;
    FILE *f = fopen(tokenizer_json_path, "rb");
    if (!f) return NULL;
    uint8_t hdr[4] = {0};
    if (fread(hdr, 1, 4, f) == 4 && memcmp(hdr, "GGUF", 4) == 0) {
        fclose(f);
        return tkm_tokenizer_load_gguf(tokenizer_json_path);
    }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    char *buf = (char*)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return NULL; }
    buf[sz] = '\0';
    fclose(f);
    TkmTokenizer *tok = tkm_tokenizer_load_buffer(buf, (size_t)sz);
    free(buf);
    return tok;
}

static int sp_parse_byte_token(const char *s, size_t len, uint8_t *out_byte) {
    if (len != 6 || s[0] != '<' || s[1] != '0' || s[2] != 'x' || s[5] != '>') return 0;
    int hi = -1, lo = -1;
    char c1 = s[3], c2 = s[4];
    if (c1 >= '0' && c1 <= '9') hi = c1 - '0';
    else if (c1 >= 'A' && c1 <= 'F') hi = 10 + (c1 - 'A');
    else if (c1 >= 'a' && c1 <= 'f') hi = 10 + (c1 - 'a');
    if (c2 >= '0' && c2 <= '9') lo = c2 - '0';
    else if (c2 >= 'A' && c2 <= 'F') lo = 10 + (c2 - 'A');
    else if (c2 >= 'a' && c2 <= 'f') lo = 10 + (c2 - 'a');
    if (hi < 0 || lo < 0) return 0;
    *out_byte = (uint8_t)((hi << 4) | lo);
    return 1;
}

static size_t sp_decode_token_to_raw(const char *s, size_t len, char *out) {
    uint8_t b = 0;
    if (sp_parse_byte_token(s, len, &b)) {
        out[0] = (char)b;
        return 1;
    }
    size_t w = 0;
    for (size_t i = 0; i < len; ) {
        if (i + 3 <= len && (uint8_t)s[i] == 0xE2u && (uint8_t)s[i + 1] == 0x96u && (uint8_t)s[i + 2] == 0x81u) {
            out[w++] = ' ';
            i += 3;
        } else {
            out[w++] = s[i++];
        }
    }
    return w;
}

static size_t decode_gpt2_token_to_raw(const TkmTokenizer *tok, const char *s, size_t slen, char *out) {
    uint8_t b = 0;
    if (sp_parse_byte_token(s, slen, &b)) {
        out[0] = (char)b;
        return 1;
    }
    size_t pos = 0, rlen = 0;
    int all_bl = 1;
    while (pos < slen) {
        uint32_t cp = 0;
        size_t adv = utf8_decode_cp(s + pos, slen - pos, &cp);
        if (adv == 0 || cp >= 512u || tok->cp_to_byte[cp] < 0) {
            all_bl = 0;
            break;
        }
        out[rlen++] = (char)(uint8_t)tok->cp_to_byte[cp];
        pos += adv;
    }
    if (!all_bl) {
        if (slen > 0) memcpy(out, s, slen);
        return slen;
    }
    return rlen;
}

TkmTokenizer *tkm_tokenizer_from_arrays(
    const char         *tokenizer_model,
    const char         *pre_type,
    const char * const *tokens,
    const size_t       *token_lens,
    const int32_t      *token_types,
    const float        *token_scores,
    size_t              num_tokens,
    const char * const *merges,
    const size_t       *merge_lens,
    size_t              num_merges,
    int32_t             bos_id,
    int32_t             eos_id) {
    if (!tokens || num_tokens == 0) return NULL;
    TkmTokenizer *tok = (TkmTokenizer*)calloc(1, sizeof(TkmTokenizer));
    if (!tok) return NULL;
    init_gpt2_byte_tables(tok);
    for (int i = 0; i < 256; i++) tok->sp_byte_tok_id[i] = -1;
    tok->bos_id = bos_id;
    tok->eos_id = eos_id;
    tok->max_id = -1;
    tok->is_sp_bpe = (tokenizer_model && strcmp(tokenizer_model, "llama") == 0) ? 1 : 0;

    if (pre_type) {
        if (strstr(pre_type, "qwen2") != NULL) {
            tok->individual_digits = 1;
            tok->punct_prefix_let  = 1;
        } else if (strstr(pre_type, "llama3") != NULL || strstr(pre_type, "llama-bpe") != NULL ||
                   strstr(pre_type, "smollm") != NULL) {
            tok->individual_digits = 3;
            tok->punct_prefix_let  = 1;
        }
    }

    if (!vocab_ht_init(tok, num_tokens + 64)) { tkm_tokenizer_free(tok); return NULL; }
    if (!ensure_id_capacity(tok, (int32_t)(num_tokens - 1))) { tkm_tokenizer_free(tok); return NULL; }
    if (token_scores) {
        tok->sp_scores = (float*)calloc(num_tokens, sizeof(float));
        if (!tok->sp_scores) { tkm_tokenizer_free(tok); return NULL; }
        memcpy(tok->sp_scores, token_scores, num_tokens * sizeof(float));
    }

    for (size_t i = 0; i < num_tokens; i++) {
        const char *ts = tokens[i] ? tokens[i] : "";
        size_t tlen = token_lens ? token_lens[i] : strlen(ts);
        size_t soff = pool_append(&tok->str_pool, ts, tlen);
        if (soff == SIZE_MAX) { tkm_tokenizer_free(tok); return NULL; }
        vocab_ht_put(tok, soff, (uint32_t)tlen, (int32_t)i);

        char *raw = (char*)malloc(tlen * 4 + 8);
        if (!raw) { tkm_tokenizer_free(tok); return NULL; }
        size_t rlen = 0;
        if (tok->is_sp_bpe) {
            rlen = sp_decode_token_to_raw(ts, tlen, raw);
            uint8_t sb = 0;
            if ((token_types && token_types[i] == 6) || sp_parse_byte_token(ts, tlen, &sb)) {
                if (sp_parse_byte_token(ts, tlen, &sb)) tok->sp_byte_tok_id[sb] = (int32_t)i;
            }
        } else {
            rlen = decode_gpt2_token_to_raw(tok, ts, tlen, raw);
        }
        size_t roff = pool_append(&tok->raw_pool, raw, rlen);
        free(raw);
        if (roff == SIZE_MAX) { tkm_tokenizer_free(tok); return NULL; }

        tok->id_table[i].raw_off = roff;
        tok->id_table[i].raw_len = (uint32_t)rlen;
        tok->id_table[i].str_off = soff;
        tok->id_table[i].str_len = (uint32_t)tlen;
        tok->id_table[i].present = 1;
        int is_spec = (token_types && (token_types[i] == 3 || token_types[i] == 4)) ? 1 : 0;
        tok->id_table[i].is_special = (uint8_t)is_spec;
        if ((int)i > tok->max_id) tok->max_id = (int)i;

        if (is_spec && tlen > 0) {
            AddedToken *na = (AddedToken*)realloc(tok->added, (tok->num_added + 1) * sizeof(AddedToken));
            if (!na) { tkm_tokenizer_free(tok); return NULL; }
            tok->added = na;
            tok->added[tok->num_added].str_off = soff;
            tok->added[tok->num_added].str_len = (uint32_t)tlen;
            tok->added[tok->num_added].id      = (int32_t)i;
            tok->added[tok->num_added].special = 1;
            tok->num_added++;
        }
    }

    if (!tok->is_sp_bpe) {
        for (int b = 0; b < 256; b++) {
            char bl[8];
            size_t bl_len = utf8_encode_cp(tok->byte_to_cp[b], bl);
            int32_t id = vocab_ht_get(tok, bl, bl_len);
            if (id >= 0) tok->byte_tok_id[b] = id;
        }
    }

    if (merges && num_merges > 0) {
        if (!merge_ht_init(tok, num_merges)) { tkm_tokenizer_free(tok); return NULL; }
        char *cat_buf = NULL;
        size_t cat_cap = 0;
        for (size_t r = 0; r < num_merges; r++) {
            const char *ms = merges[r];
            size_t mlen = merge_lens ? merge_lens[r] : (ms ? strlen(ms) : 0);
            if (!ms || mlen == 0) continue;
            const char *sp = (const char*)memchr(ms, ' ', mlen);
            if (!sp || sp == ms || sp + 1 >= ms + mlen) continue;
            size_t llen = (size_t)(sp - ms);
            size_t rlen = mlen - llen - 1;
            int32_t lid = vocab_ht_get(tok, ms, llen);
            int32_t rid = vocab_ht_get(tok, sp + 1, rlen);
            if (lid < 0 || rid < 0) continue;
            size_t tot = llen + rlen;
            if (tot + 1 > cat_cap) {
                cat_cap = (tot + 64) * 2;
                char *nc = (char*)realloc(cat_buf, cat_cap);
                if (!nc) { free(cat_buf); tkm_tokenizer_free(tok); return NULL; }
                cat_buf = nc;
            }
            memcpy(cat_buf, ms, llen);
            memcpy(cat_buf + llen, sp + 1, rlen);
            int32_t mid = vocab_ht_get(tok, cat_buf, tot);
            if (mid >= 0) {
                merge_ht_put(tok, lid, rid, (int32_t)r, mid);
                tok->num_merges++;
            }
        }
        free(cat_buf);
    }

    if (tok->num_added > 1) {
        qsort(tok->added, tok->num_added, sizeof(AddedToken), cmp_added_desc);
    }
    for (size_t i = 0; i < tok->num_added; i++) {
        uint8_t fb = (uint8_t)tok->str_pool.buf[tok->added[i].str_off];
        tok->added_first_byte[fb] = 1;
    }
    auto_detect_bos_eos(tok);
    return tok;
}

/* Self-contained GGUF metadata reader for standalone tokenizer loading */
static int gguf_tok_rd_u32(FILE *f, uint32_t *out) { return fread(out, 4, 1, f) == 1; }
static int gguf_tok_rd_u64(FILE *f, uint64_t *out) { return fread(out, 8, 1, f) == 1; }
static int gguf_tok_rd_str(FILE *f, char **out_s, size_t *out_l) {
    uint64_t l = 0;
    if (!gguf_tok_rd_u64(f, &l) || l > (16u << 20)) return 0;
    char *s = (char*)malloc((size_t)l + 1);
    if (!s) return 0;
    if (l > 0 && fread(s, 1, (size_t)l, f) != (size_t)l) { free(s); return 0; }
    s[l] = '\0';
    *out_s = s;
    if (out_l) *out_l = (size_t)l;
    return 1;
}
static size_t gguf_tok_scalar_sz(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3:         return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}
static int gguf_tok_skip_val(FILE *f, uint32_t t) {
    if (t == 8) {
        uint64_t l = 0;
        if (!gguf_tok_rd_u64(f, &l)) return 0;
        return fseek(f, (long)l, SEEK_CUR) == 0;
    }
    if (t == 9) {
        uint32_t et = 0; uint64_t cnt = 0;
        if (!gguf_tok_rd_u32(f, &et) || !gguf_tok_rd_u64(f, &cnt)) return 0;
        size_t ssz = gguf_tok_scalar_sz(et);
        if (ssz > 0) return fseek(f, (long)(cnt * ssz), SEEK_CUR) == 0;
        if (et == 8) {
            for (uint64_t i = 0; i < cnt; i++) {
                uint64_t l = 0;
                if (!gguf_tok_rd_u64(f, &l) || fseek(f, (long)l, SEEK_CUR) != 0) return 0;
            }
            return 1;
        }
        return 0;
    }
    size_t ssz = gguf_tok_scalar_sz(t);
    return (ssz > 0 && fseek(f, (long)ssz, SEEK_CUR) == 0);
}

TkmTokenizer *tkm_tokenizer_load_gguf(const char *gguf_path) {
    if (!gguf_path) return NULL;
    FILE *f = fopen(gguf_path, "rb");
    if (!f) return NULL;
    char magic[4] = {0};
    uint32_t ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "GGUF", 4) != 0 ||
        !gguf_tok_rd_u32(f, &ver) || (ver != 2 && ver != 3) ||
        !gguf_tok_rd_u64(f, &n_tensors) || !gguf_tok_rd_u64(f, &n_kv)) {
        fclose(f);
        return NULL;
    }
    (void)n_tensors;

    char *model_str = NULL, *pre_str = NULL;
    char **tokens = NULL, **merges = NULL;
    size_t *token_lens = NULL, *merge_lens = NULL;
    int32_t *token_types = NULL;
    float *token_scores = NULL;
    size_t num_tokens = 0, num_merges = 0;
    size_t num_token_types = 0, num_token_scores = 0;
    int32_t bos_id = -1, eos_id = -1;
    int ok = 1;

    for (uint64_t i = 0; i < n_kv && ok; i++) {
        char *key = NULL; size_t kl = 0;
        uint32_t vt = 0;
        if (!gguf_tok_rd_str(f, &key, &kl) || !gguf_tok_rd_u32(f, &vt)) { free(key); ok = 0; break; }
        if (strcmp(key, "tokenizer.ggml.model") == 0 && vt == 8) {
            free(model_str);
            ok = gguf_tok_rd_str(f, &model_str, NULL);
        } else if (strcmp(key, "tokenizer.ggml.pre") == 0 && vt == 8) {
            free(pre_str);
            ok = gguf_tok_rd_str(f, &pre_str, NULL);
        } else if (strcmp(key, "tokenizer.ggml.bos_token_id") == 0 && (vt == 4 || vt == 5)) {
            uint32_t v = 0; ok = gguf_tok_rd_u32(f, &v); bos_id = (int32_t)v;
        } else if (strcmp(key, "tokenizer.ggml.eos_token_id") == 0 && (vt == 4 || vt == 5)) {
            uint32_t v = 0; ok = gguf_tok_rd_u32(f, &v); eos_id = (int32_t)v;
        } else if (strcmp(key, "tokenizer.ggml.tokens") == 0 && vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!gguf_tok_rd_u32(f, &et) || !gguf_tok_rd_u64(f, &cnt) || et != 8 || cnt == 0 || cnt > 2000000ULL) {
                ok = 0;
            } else {
                num_tokens = (size_t)cnt;
                tokens = (char**)calloc(num_tokens, sizeof(char*));
                token_lens = (size_t*)calloc(num_tokens, sizeof(size_t));
                if (!tokens || !token_lens) ok = 0;
                for (size_t j = 0; j < num_tokens && ok; j++) {
                    ok = gguf_tok_rd_str(f, &tokens[j], &token_lens[j]);
                }
            }
        } else if (strcmp(key, "tokenizer.ggml.merges") == 0 && vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!gguf_tok_rd_u32(f, &et) || !gguf_tok_rd_u64(f, &cnt) || et != 8 || cnt > 2000000ULL) {
                ok = 0;
            } else if (cnt > 0) {
                num_merges = (size_t)cnt;
                merges = (char**)calloc(num_merges, sizeof(char*));
                merge_lens = (size_t*)calloc(num_merges, sizeof(size_t));
                if (!merges || !merge_lens) ok = 0;
                for (size_t j = 0; j < num_merges && ok; j++) {
                    ok = gguf_tok_rd_str(f, &merges[j], &merge_lens[j]);
                }
            }
        } else if (strcmp(key, "tokenizer.ggml.token_type") == 0 && vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!gguf_tok_rd_u32(f, &et) || !gguf_tok_rd_u64(f, &cnt) || (et != 4 && et != 5) || cnt > 2000000ULL) {
                ok = 0;
            } else if (cnt > 0) {
                free(token_types);
                token_types = (int32_t*)malloc((size_t)cnt * sizeof(int32_t));
                if (!token_types || fread(token_types, sizeof(int32_t), (size_t)cnt, f) != (size_t)cnt) ok = 0;
                else if (num_tokens > 0 && (size_t)cnt != num_tokens) ok = 0;
                else num_token_types = (size_t)cnt;
            }
        } else if (strcmp(key, "tokenizer.ggml.scores") == 0 && vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!gguf_tok_rd_u32(f, &et) || !gguf_tok_rd_u64(f, &cnt) || et != 6 || cnt > 2000000ULL) {
                ok = 0;
            } else if (cnt > 0) {
                free(token_scores);
                token_scores = (float*)malloc((size_t)cnt * sizeof(float));
                if (!token_scores || fread(token_scores, sizeof(float), (size_t)cnt, f) != (size_t)cnt) ok = 0;
                else if (num_tokens > 0 && (size_t)cnt != num_tokens) ok = 0;
                else num_token_scores = (size_t)cnt;
            }
        } else {
            ok = gguf_tok_skip_val(f, vt);
        }
        free(key);
    }
    fclose(f);

    if (ok && ((token_types && num_token_types != num_tokens) ||
               (token_scores && num_token_scores != num_tokens))) {
        ok = 0;
    }

    TkmTokenizer *tok = NULL;
    if (ok && tokens && num_tokens > 0) {
        tok = tkm_tokenizer_from_arrays(
            model_str ? model_str : "gpt2", pre_str,
            (const char * const *)tokens, token_lens, token_types, token_scores, num_tokens,
            (const char * const *)merges, merge_lens, num_merges, bos_id, eos_id);
    }
    free(model_str);
    free(pre_str);
    if (tokens) { for (size_t j = 0; j < num_tokens; j++) free(tokens[j]); free(tokens); }
    free(token_lens);
    if (merges) { for (size_t j = 0; j < num_merges; j++) free(merges[j]); free(merges); }
    free(merge_lens);
    free(token_types);
    free(token_scores);
    return tok;
}

void tkm_tokenizer_free(TkmTokenizer *tok) {
    if (!tok) return;
    free(tok->str_pool.buf);
    free(tok->raw_pool.buf);
    free(tok->id_table);
    free(tok->vocab_ht);
    free(tok->merge_ht);
    free(tok->added);
    free(tok->sp_scores);
    free(tok);
}

int tkm_tokenizer_vocab_size(const TkmTokenizer *tok) {
    return tok ? (tok->max_id + 1) : 0;
}

int32_t tkm_tokenizer_bos_id(const TkmTokenizer *tok) {
    return tok ? tok->bos_id : -1;
}

int32_t tkm_tokenizer_eos_id(const TkmTokenizer *tok) {
    return tok ? tok->eos_id : -1;
}

int32_t tkm_tokenizer_token_to_id(const TkmTokenizer *tok, const char *literal_str) {
    if (!tok || !literal_str) return -1;
    return vocab_ht_get(tok, literal_str, strlen(literal_str));
}

int tkm_tokenizer_is_special(const TkmTokenizer *tok, int32_t id) {
    if (!tok || id < 0 || id > tok->max_id) return 0;
    return tok->id_table[id].is_special ? 1 : 0;
}

TkmChatTemplate tkm_tokenizer_detect_chat_template(const TkmTokenizer *tok) {
    if (!tok) return TKM_CHAT_RAW;
    if (tkm_tokenizer_token_to_id(tok, "<end_of_utterance>") >= 0 &&
        tkm_tokenizer_token_to_id(tok, "<|im_start|>") >= 0) {
        return TKM_CHAT_IDEFICS3;
    }
    if (tkm_tokenizer_token_to_id(tok, "<|im_start|>") >= 0 &&
        tkm_tokenizer_token_to_id(tok, "<|im_end|>") >= 0) {
        return TKM_CHAT_CHATML;
    }
    if (tkm_tokenizer_token_to_id(tok, "<|start_header_id|>") >= 0 &&
        tkm_tokenizer_token_to_id(tok, "<|eot_id|>") >= 0) {
        return TKM_CHAT_LLAMA3;
    }
    return TKM_CHAT_RAW;
}

/* =========================================================================
   Unicode Character Classification & Pre-Tokenization + BPE Merge
   ========================================================================= */
static int cp_is_ws(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' ||
           cp == '\v' || cp == '\f' || cp == 0x00A0u || cp == 0x3000u;
}

static int cp_is_newline(uint32_t cp) {
    return cp == '\n' || cp == '\r';
}

static int cp_is_digit(uint32_t cp) {
    return (cp >= '0' && cp <= '9');
}

static int cp_is_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return 1;
    if (cp >= 0x00C0u && cp <= 0x02AFu && cp != 0x00D7u && cp != 0x00F7u) return 1;
    if (cp >= 0x0370u && cp <= 0x1FFFu) return 1;
    if (cp >= 0x3040u && cp <= 0x30FFu) return 1;
    if (cp >= 0x3400u && cp <= 0x9FFFu) return 1;
    if (cp >= 0xAC00u && cp <= 0xD7AFu) return 1;
    if (cp >= 0xF900u && cp <= 0xFAFFu) return 1;
    if (cp >= 0x20000u && cp <= 0x2FA1Fu) return 1;
    return 0;
}

static size_t match_contraction_len(const char *s, size_t rem) {
    if (rem < 2 || s[0] != '\'') return 0;
    char c1 = (char)tolower((unsigned char)s[1]);
    if (rem >= 3) {
        char c2 = (char)tolower((unsigned char)s[2]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            if (rem == 3 || !isalpha((unsigned char)s[3])) return 3;
        }
    }
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
        if (rem == 2 || !isalpha((unsigned char)s[2])) return 2;
    }
    return 0;
}

static size_t next_pretoken_len(const TkmTokenizer *tok, const char *s, size_t len) {
    if (len == 0) return 0;

    size_t clen = match_contraction_len(s, len);
    if (clen > 0) return clen;

    uint32_t cp0 = 0;
    size_t adv0 = utf8_decode_cp(s, len, &cp0);

    /* Optional single non-newline prefix before letters (space in GPT-2; space/punct in Llama-3/Qwen2) */
    if (!cp_is_newline(cp0) && !cp_is_letter(cp0) && !cp_is_digit(cp0) && adv0 < len) {
        if (cp0 == ' ' || tok->punct_prefix_let) {
            uint32_t cp1 = 0;
            size_t adv1 = utf8_decode_cp(s + adv0, len - adv0, &cp1);
            if (cp_is_letter(cp1)) {
                size_t pos = adv0 + adv1;
                while (pos < len) {
                    uint32_t cpn = 0;
                    size_t an = utf8_decode_cp(s + pos, len - pos, &cpn);
                    if (!cp_is_letter(cpn)) break;
                    pos += an;
                }
                return pos;
            }
        }
    }

    /* Letters: \p{L}+ */
    if (cp_is_letter(cp0)) {
        size_t pos = adv0;
        while (pos < len) {
            uint32_t cpn = 0;
            size_t an = utf8_decode_cp(s + pos, len - pos, &cpn);
            if (!cp_is_letter(cpn)) break;
            pos += an;
        }
        return pos;
    }

    /* Optional leading space before digits in classic GPT-2 mode */
    if (cp0 == ' ' && !tok->punct_prefix_let && adv0 < len && cp_is_digit((uint8_t)s[adv0])) {
        size_t pos = adv0 + 1;
        int dcnt = 1;
        int dlim = tok->individual_digits > 0 ? tok->individual_digits : INT_MAX;
        while (pos < len && dcnt < dlim && cp_is_digit((uint8_t)s[pos])) {
            pos++;
            dcnt++;
        }
        return pos;
    }

    /* Digits: \p{N}, \p{N}{1,3}, or \p{N}+ */
    if (cp_is_digit(cp0)) {
        size_t pos = adv0;
        int dcnt = 1;
        int dlim = tok->individual_digits > 0 ? tok->individual_digits : INT_MAX;
        while (pos < len && dcnt < dlim && cp_is_digit((uint8_t)s[pos])) {
            pos++;
            dcnt++;
        }
        return pos;
    }

    /* Optional single space + punctuation/symbols + optional trailing [\r\n]* */
    if ((cp0 == ' ' && adv0 < len) || !cp_is_ws(cp0)) {
        size_t pos = 0;
        if (cp0 == ' ') {
            uint32_t cp1 = 0;
            size_t adv1 = utf8_decode_cp(s + adv0, len - adv0, &cp1);
            if (!cp_is_ws(cp1) && !cp_is_letter(cp1) && !cp_is_digit(cp1)) {
                pos = adv0 + adv1;
            }
        } else {
            pos = adv0;
        }
        if (pos > 0) {
            while (pos < len) {
                uint32_t cpn = 0;
                size_t an = utf8_decode_cp(s + pos, len - pos, &cpn);
                if (cp_is_ws(cpn) || cp_is_letter(cpn) || cp_is_digit(cpn)) break;
                pos += an;
            }
            while (pos < len && cp_is_newline((uint8_t)s[pos])) pos++;
            return pos;
        }
    }

    /* Whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+ */
    if (cp_is_ws(cp0)) {
        size_t pos = adv0;
        int saw_nl = cp_is_newline(cp0);
        while (pos < len) {
            uint32_t cpn = 0;
            size_t an = utf8_decode_cp(s + pos, len - pos, &cpn);
            if (!cp_is_ws(cpn)) break;
            if (cp_is_newline(cpn)) saw_nl = 1;
            else if (saw_nl) break;
            pos += an;
        }
        if (!saw_nl && pos < len && pos > adv0) {
            /* Leave the last space attached to the upcoming non-whitespace token (GPT-2 \s+(?!\S)) */
            uint32_t next_cp = 0;
            utf8_decode_cp(s + pos, len - pos, &next_cp);
            if (!cp_is_ws(next_cp) && s[pos - 1] == ' ') {
                pos--;
            }
        }
        return pos;
    }

    return adv0;
}

#define BPE_MAX_CHUNK_BYTES 256

static size_t bpe_encode_word(const TkmTokenizer *tok, const uint8_t *bytes, size_t nbytes,
                              int32_t *out_ids, size_t max_ids) {
    size_t written = 0;
    for (size_t off = 0; off < nbytes; off += BPE_MAX_CHUNK_BYTES) {
        size_t clen = (nbytes - off > BPE_MAX_CHUNK_BYTES) ? BPE_MAX_CHUNK_BYTES : (nbytes - off);

        /* Fast direct lookup if the entire pre-token is already in vocab */
        char bl_fast[BPE_MAX_CHUNK_BYTES * 2 + 4];
        size_t bl_len = 0;
        for (size_t i = 0; i < clen; i++) {
            bl_len += utf8_encode_cp(tok->byte_to_cp[bytes[off + i]], bl_fast + bl_len);
        }
        int32_t direct_id = vocab_ht_get(tok, bl_fast, bl_len);
        if (direct_id >= 0) {
            if (out_ids && written < max_ids) out_ids[written] = direct_id;
            written++;
            continue;
        }

        int32_t seq[BPE_MAX_CHUNK_BYTES];
        size_t n = 0;
        for (size_t i = 0; i < clen; i++) {
            int32_t bid = tok->byte_tok_id[bytes[off + i]];
            if (bid >= 0) seq[n++] = bid;
        }

        while (n >= 2) {
            int32_t best_rank = INT_MAX;
            int32_t best_new  = -1;
            size_t  best_pos  = 0;
            for (size_t i = 0; i + 1 < n; i++) {
                const MergeHashSlot *ms = merge_ht_get(tok, seq[i], seq[i + 1]);
                if (ms && ms->rank < best_rank) {
                    best_rank = ms->rank;
                    best_new  = ms->merged_id;
                    best_pos  = i;
                }
            }
            if (best_new < 0) break;
            seq[best_pos] = best_new;
            for (size_t j = best_pos + 1; j + 1 < n; j++) seq[j] = seq[j + 1];
            n--;
        }

        for (size_t i = 0; i < n; i++) {
            if (out_ids && written < max_ids) out_ids[written] = seq[i];
            written++;
        }
    }
    return written;
}

static size_t sp_bpe_encode_segment(const TkmTokenizer *tok, const char *seg, size_t seg_len,
                                    int32_t *out_ids, size_t max_ids) {
    if (seg_len == 0) return 0;
    size_t sp_cap = seg_len * 3 + 8;
    char *sp = (char*)malloc(sp_cap);
    if (!sp) return 0;
    size_t sp_len = 0;
    /* SentencePiece prepends U+2581 (\xE2\x96\x81) unless segment starts with newline/control */
    if ((uint8_t)seg[0] != '\n' && (uint8_t)seg[0] != '\r') {
        sp[sp_len++] = (char)0xE2;
        sp[sp_len++] = (char)0x96;
        sp[sp_len++] = (char)0x81;
    }
    for (size_t i = 0; i < seg_len; i++) {
        if (seg[i] == ' ') {
            sp[sp_len++] = (char)0xE2;
            sp[sp_len++] = (char)0x96;
            sp[sp_len++] = (char)0x81;
        } else {
            sp[sp_len++] = seg[i];
        }
    }

    int32_t *seq = (int32_t*)malloc((sp_len + 4) * sizeof(int32_t));
    if (!seq) { free(sp); return 0; }
    size_t n = 0;
    for (size_t pos = 0; pos < sp_len; ) {
        uint32_t cp = 0;
        size_t clen = utf8_decode_cp(sp + pos, sp_len - pos, &cp);
        int32_t id = vocab_ht_get(tok, sp + pos, clen);
        if (id >= 0) {
            seq[n++] = id;
        } else {
            for (size_t k = 0; k < clen; k++) {
                int32_t bid = tok->sp_byte_tok_id[(uint8_t)sp[pos + k]];
                if (bid >= 0) seq[n++] = bid;
            }
        }
        pos += clen;
    }
    free(sp);

    char *cat = NULL;
    size_t cat_cap = 0;
    while (n >= 2) {
        size_t best_pos = 0;
        int32_t best_new = -1;
        if (tok->num_merges > 0) {
            int32_t best_rank = INT_MAX;
            for (size_t i = 0; i + 1 < n; i++) {
                const MergeHashSlot *ms = merge_ht_get(tok, seq[i], seq[i + 1]);
                if (ms && ms->rank < best_rank) {
                    best_rank = ms->rank;
                    best_new  = ms->merged_id;
                    best_pos  = i;
                }
            }
        } else if (tok->sp_scores) {
            float best_score = -1e30f;
            for (size_t i = 0; i + 1 < n; i++) {
                const TokenEntry *a = &tok->id_table[seq[i]];
                const TokenEntry *b = &tok->id_table[seq[i + 1]];
                size_t tot = (size_t)a->str_len + b->str_len;
                if (tot + 1 > cat_cap) {
                    cat_cap = (tot + 64) * 2;
                    char *nc = (char*)realloc(cat, cat_cap);
                    if (!nc) break;
                    cat = nc;
                }
                memcpy(cat, tok->str_pool.buf + a->str_off, a->str_len);
                memcpy(cat + a->str_len, tok->str_pool.buf + b->str_off, b->str_len);
                int32_t mid = vocab_ht_get(tok, cat, tot);
                if (mid >= 0 && tok->sp_scores[mid] > best_score) {
                    best_score = tok->sp_scores[mid];
                    best_new   = mid;
                    best_pos   = i;
                }
            }
        }
        if (best_new < 0) break;
        seq[best_pos] = best_new;
        for (size_t j = best_pos + 1; j + 1 < n; j++) seq[j] = seq[j + 1];
        n--;
    }
    free(cat);

    for (size_t i = 0; i < n; i++) {
        if (out_ids && i < max_ids) out_ids[i] = seq[i];
    }
    free(seq);
    return n;
}

static size_t encode_plain_segment(const TkmTokenizer *tok, const char *seg, size_t seg_len,
                                   int32_t *out_ids, size_t max_ids) {
    if (tok->is_sp_bpe) {
        return sp_bpe_encode_segment(tok, seg, seg_len, out_ids, max_ids);
    }
    size_t total = 0;
    size_t pos = 0;
    while (pos < seg_len) {
        size_t plen = next_pretoken_len(tok, seg + pos, seg_len - pos);
        if (plen == 0) plen = 1;
        size_t rem_cap = (out_ids && total < max_ids) ? (max_ids - total) : 0;
        int32_t *dst   = (out_ids && total < max_ids) ? (out_ids + total) : NULL;
        total += bpe_encode_word(tok, (const uint8_t*)(seg + pos), plen, dst, rem_cap);
        pos += plen;
    }
    return total;
}

size_t tkm_tokenizer_encode(const TkmTokenizer *tok, const char *text,
                            int add_bos, int parse_special,
                            int32_t *out_ids, size_t max_ids) {
    if (!tok || !text) return 0;
    size_t total = 0;
    if (add_bos && tok->bos_id >= 0) {
        if (out_ids && total < max_ids) out_ids[total] = tok->bos_id;
        total++;
    }

    size_t len = strlen(text);
    if (!parse_special || tok->num_added == 0) {
        size_t rem_cap = (out_ids && total < max_ids) ? (max_ids - total) : 0;
        int32_t *dst   = (out_ids && total < max_ids) ? (out_ids + total) : NULL;
        return total + encode_plain_segment(tok, text, len, dst, rem_cap);
    }

    size_t seg_start = 0;
    size_t pos = 0;
    while (pos < len) {
        int matched = 0;
        if (tok->added_first_byte[(uint8_t)text[pos]]) {
            for (size_t a = 0; a < tok->num_added; a++) {
                uint32_t alen = tok->added[a].str_len;
                if (pos + alen <= len &&
                    !memcmp(text + pos, tok->str_pool.buf + tok->added[a].str_off, alen)) {
                    if (pos > seg_start) {
                        size_t rem_cap = (out_ids && total < max_ids) ? (max_ids - total) : 0;
                        int32_t *dst   = (out_ids && total < max_ids) ? (out_ids + total) : NULL;
                        total += encode_plain_segment(tok, text + seg_start, pos - seg_start, dst, rem_cap);
                    }
                    if (out_ids && total < max_ids) out_ids[total] = tok->added[a].id;
                    total++;
                    pos += alen;
                    seg_start = pos;
                    matched = 1;
                    break;
                }
            }
        }
        if (!matched) pos++;
    }
    if (seg_start < len) {
        size_t rem_cap = (out_ids && total < max_ids) ? (max_ids - total) : 0;
        int32_t *dst   = (out_ids && total < max_ids) ? (out_ids + total) : NULL;
        total += encode_plain_segment(tok, text + seg_start, len - seg_start, dst, rem_cap);
    }
    return total;
}

/* =========================================================================
   Batch & Stateful Streaming UTF-8 Decoding
   ========================================================================= */
size_t tkm_tokenizer_decode(const TkmTokenizer *tok, const int32_t *ids, size_t num_ids,
                            int skip_special, char *out_utf8, size_t out_cap) {
    if (!tok || (!ids && num_ids > 0)) {
        if (out_utf8 && out_cap > 0) out_utf8[0] = '\0';
        return 0;
    }
    size_t written = 0;
    for (size_t i = 0; i < num_ids; i++) {
        int32_t id = ids[i];
        if (id < 0 || id > tok->max_id || !tok->id_table[id].present) continue;
        if (skip_special && tok->id_table[id].is_special) continue;
        const char *r = tok->raw_pool.buf + tok->id_table[id].raw_off;
        uint32_t rlen = tok->id_table[id].raw_len;
        if (out_utf8 && out_cap > 0) {
            for (uint32_t k = 0; k < rlen; k++) {
                if (written + 1 < out_cap) out_utf8[written] = r[k];
                written++;
            }
        } else {
            written += rlen;
        }
    }
    if (out_utf8 && out_cap > 0) {
        size_t term = (written < out_cap) ? written : (out_cap - 1);
        out_utf8[term] = '\0';
    }
    return written;
}

const uint8_t *tkm_tokenizer_token_bytes(const TkmTokenizer *tok, int32_t id, size_t *out_len) {
    if (out_len) *out_len = 0;
    if (!tok || id < 0 || id > tok->max_id || !tok->id_table[id].present) return NULL;
    if (out_len) *out_len = (size_t)tok->id_table[id].raw_len;
    return (const uint8_t*)(tok->raw_pool.buf + tok->id_table[id].raw_off);
}

void tkm_utf8_stream_init(TkmUtf8Stream *st) {
    if (!st) return;
    memset(st, 0, sizeof(*st));
}

static int utf8_expected_seq_len(uint8_t b0) {
    if (b0 < 0x80u) return 1;
    if ((b0 & 0xE0u) == 0xC0u) return 2;
    if ((b0 & 0xF0u) == 0xE0u) return 3;
    if ((b0 & 0xF8u) == 0xF0u) return 4;
    return 1;
}

size_t tkm_tokenizer_decode_stream(const TkmTokenizer *tok, TkmUtf8Stream *st,
                                   int32_t id, int skip_special,
                                   char *out_utf8, size_t out_cap) {
    if (out_utf8 && out_cap > 0) out_utf8[0] = '\0';
    if (!tok || !st || id < 0 || id > tok->max_id || !tok->id_table[id].present) return 0;
    if (skip_special && tok->id_table[id].is_special) return 0;

    const uint8_t *src = (const uint8_t*)(tok->raw_pool.buf + tok->id_table[id].raw_off);
    uint32_t rlen = tok->id_table[id].raw_len;

    size_t combined_len = (size_t)st->pending_len + rlen;
    uint8_t *buf = (uint8_t*)malloc(combined_len + 1);
    if (!buf) return 0;
    if (st->pending_len > 0) memcpy(buf, st->pending, (size_t)st->pending_len);
    if (rlen > 0) memcpy(buf + st->pending_len, src, rlen);
    st->pending_len = 0;

    size_t emit_end = combined_len;
    /* Check if the tail holds an incomplete multi-byte UTF-8 sequence (at most 3 bytes) */
    for (int back = 1; back <= 3 && (size_t)back <= combined_len; back++) {
        size_t idx = combined_len - (size_t)back;
        uint8_t b = buf[idx];
        if ((b & 0xC0u) != 0x80u) {
            int need = utf8_expected_seq_len(b);
            if (need > back) {
                emit_end = idx;
                st->pending_len = back;
                memcpy(st->pending, buf + idx, (size_t)back);
            }
            break;
        }
    }

    if (out_utf8 && out_cap > 0) {
        size_t cp_len = (emit_end < out_cap - 1) ? emit_end : (out_cap - 1);
        if (cp_len > 0) memcpy(out_utf8, buf, cp_len);
        out_utf8[cp_len] = '\0';
    }
    free(buf);
    return emit_end;
}

size_t tkm_utf8_stream_flush(TkmUtf8Stream *st, char *out_utf8, size_t out_cap) {
    if (out_utf8 && out_cap > 0) out_utf8[0] = '\0';
    if (!st || st->pending_len <= 0) return 0;
    size_t n = (size_t)st->pending_len;
    if (out_utf8 && out_cap > 0) {
        size_t cp = (n < out_cap - 1) ? n : (out_cap - 1);
        memcpy(out_utf8, st->pending, cp);
        out_utf8[cp] = '\0';
    }
    st->pending_len = 0;
    return n;
}

/* =========================================================================
   Chat Template Prompt Formatter
   ========================================================================= */
size_t tkm_chat_format_turn(const TkmTokenizer *tok, TkmChatTemplate tmpl,
                            const char *system_prompt, const char *user_prompt,
                            int is_first_turn, char *out_buf, size_t out_cap) {
    if (!user_prompt) user_prompt = "";
    if (tmpl == TKM_CHAT_AUTO) tmpl = tkm_tokenizer_detect_chat_template(tok);

    int written = 0;
    if (tmpl == TKM_CHAT_CHATML) {
        if (is_first_turn && system_prompt && system_prompt[0]) {
            written = snprintf(out_buf, out_cap,
                               "<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n",
                               system_prompt, user_prompt);
        } else {
            written = snprintf(out_buf, out_cap,
                               "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n",
                               user_prompt);
        }
    } else if (tmpl == TKM_CHAT_IDEFICS3) {
        int starts_img = (!strncmp(user_prompt, "<fake_token_around_image>", 25) ||
                          !strncmp(user_prompt, "<image>", 7));
        const char *sep = starts_img ? "" : " ";
        if (is_first_turn && system_prompt && system_prompt[0]) {
            written = snprintf(out_buf, out_cap,
                               "<|im_start|>System: %s<end_of_utterance>\nUser:%s%s<end_of_utterance>\nAssistant:",
                               system_prompt, sep, user_prompt);
        } else if (is_first_turn) {
            written = snprintf(out_buf, out_cap,
                               "<|im_start|>User:%s%s<end_of_utterance>\nAssistant:",
                               sep, user_prompt);
        } else {
            written = snprintf(out_buf, out_cap,
                               "\nUser:%s%s<end_of_utterance>\nAssistant:",
                               sep, user_prompt);
        }
    } else if (tmpl == TKM_CHAT_LLAMA3) {
        if (is_first_turn && system_prompt && system_prompt[0]) {
            written = snprintf(out_buf, out_cap,
                               "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n%s<|eot_id|>"
                               "<|start_header_id|>user<|end_header_id|>\n\n%s<|eot_id|>"
                               "<|start_header_id|>assistant<|end_header_id|>\n\n",
                               system_prompt, user_prompt);
        } else if (is_first_turn) {
            written = snprintf(out_buf, out_cap,
                               "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n%s<|eot_id|>"
                               "<|start_header_id|>assistant<|end_header_id|>\n\n",
                               user_prompt);
        } else {
            written = snprintf(out_buf, out_cap,
                               "<|start_header_id|>user<|end_header_id|>\n\n%s<|eot_id|>"
                               "<|start_header_id|>assistant<|end_header_id|>\n\n",
                               user_prompt);
        }
    } else {
        if (is_first_turn && system_prompt && system_prompt[0]) {
            written = snprintf(out_buf, out_cap, "%s\n%s", system_prompt, user_prompt);
        } else {
            written = snprintf(out_buf, out_cap, "%s", user_prompt);
        }
    }
    return (written > 0) ? (size_t)written : 0;
}
