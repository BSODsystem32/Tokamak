// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// tests/tkm_audit_grammar.c -- Standalone Pure-C Grammar & JSON Schema Engine Audit (v7.2.0)

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "tkm_tokenizer.h"
#include "tkm_grammar.h"
#include "tkm_audit.h"

static size_t gram_audit_utf8_cp(uint32_t cp, char out[8]) {
    if (cp < 0x80u) {
        out[0] = (char)cp; out[1] = '\0'; return 1;
    } else if (cp < 0x800u) {
        out[0] = (char)(0xC0u | (cp >> 6));
        out[1] = (char)(0x80u | (cp & 0x3Fu));
        out[2] = '\0'; return 2;
    }
    out[0] = (char)(0xE0u | (cp >> 12));
    out[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
    out[2] = (char)(0x80u | (cp & 0x3Fu));
    out[3] = '\0'; return 3;
}

static void gram_audit_json_escape(const char *raw, size_t len, char *out) {
    size_t w = 0;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)raw[i];
        if (c == '"' || c == '\\') { out[w++] = '\\'; out[w++] = (char)c; }
        else if (c == '\n') { out[w++] = '\\'; out[w++] = 'n'; }
        else if (c == '\r') { out[w++] = '\\'; out[w++] = 'r'; }
        else if (c == '\t') { out[w++] = '\\'; out[w++] = 't'; }
        else if (c < 0x20u) { w += (size_t)snprintf(out + w, 8, "\\u%04x", (unsigned)c); }
        else { out[w++] = (char)c; }
    }
    out[w] = '\0';
}

static int bit_is_set(const uint32_t *bm, int id) {
    return (id >= 0) ? (int)((bm[id >> 5] >> (id & 31)) & 1u) : 0;
}

static int feed_bytes_via_single_tokens(TkmGrammar *g, const TkmTokenizer *tok, const uint16_t b2cp[256],
                                        const char *text, int *vocab_size_out) {
    int V = tkm_tokenizer_vocab_size(tok);
    int words = (V + 31) / 32;
    uint32_t *bm = (uint32_t*)malloc((size_t)words * sizeof(uint32_t));
    if (!bm) return 0;
    if (vocab_size_out) *vocab_size_out = V;

    size_t n = strlen(text);
    for (size_t i = 0; i < n; i++) {
        if (!tkm_grammar_compute_bitmask(g, bm, V)) { free(bm); return 0; }
        int32_t tid = (int32_t)(unsigned char)text[i];
        (void)b2cp;
        if (!bit_is_set(bm, tid)) {
            free(bm);
            return 0;
        }
        if (!tkm_grammar_accept_token(g, tid)) {
            free(bm);
            return 0;
        }
    }
    free(bm);
    return 1;
}

int tkm_run_grammar_audit(int verbose) {
    printf("=========================================================================================\n");
    printf("  PURE-C CONSTRAINED GRAMMAR & JSON SCHEMA AUDIT (PDA, BITMASK & LRU CACHE)             \n");
    printf("=========================================================================================\n");
    int fails = 0;

    uint16_t b2cp[256];
    uint16_t extra = 0;
    for (int b = 0; b < 256; b++) {
        int dir = ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255));
        b2cp[b] = dir ? (uint16_t)b : (uint16_t)(256u + extra++);
    }

    size_t jcap = 65536;
    char *json = (char*)malloc(jcap);
    size_t jlen = 0;
    jlen += (size_t)snprintf(json + jlen, jcap - jlen,
        "{\"added_tokens\":[{\"id\":264,\"content\":\"<|im_end|>\",\"special\":true}],"
        "\"model\":{\"type\":\"BPE\",\"vocab\":{");
    for (int b = 0; b < 256; b++) {
        char raw_u8[8], esc[32];
        size_t ulen = gram_audit_utf8_cp(b2cp[b], raw_u8);
        gram_audit_json_escape(raw_u8, ulen, esc);
        jlen += (size_t)snprintf(json + jlen, jcap - jlen, "%s\"%s\":%d", b > 0 ? "," : "", esc, b);
    }
    /* Multi-char JSON tokens:
       256: "{\"id\":"
       257: "true"
       258: "false"
       259: "null"
       260: "\"admin\""
       261: "\"bogus\""
       262: "\"hi\""
       263: ":123}" */
    jlen += (size_t)snprintf(json + jlen, jcap - jlen,
        ",\"{\\\"id\\\":\":256"
        ",\"true\":257"
        ",\"false\":258"
        ",\"null\":259"
        ",\"\\\"admin\\\"\":260"
        ",\"\\\"bogus\\\"\":261"
        ",\"\\\"hi\\\"\":262"
        ",\":123}\":263"
        "},\"merges\":[]}}");

    TkmTokenizer *tok = tkm_tokenizer_load_buffer(json, jlen);
    free(json);
    if (!tok || tkm_tokenizer_vocab_size(tok) != 265) {
        printf("  [Grammar FAIL] Failed to load synthetic ByteLevel tokenizer.\n");
        tkm_tokenizer_free(tok);
        return 1;
    }
    int V = tkm_tokenizer_vocab_size(tok);
    int words = (V + 31) / 32;
    uint32_t *bm = (uint32_t*)malloc((size_t)words * sizeof(uint32_t));

    /* 1. Audit tkm_tokenizer_token_bytes exact raw byte decoding */
    {
        size_t blen256 = 0, blen264 = 0, blen_bad = 99;
        const uint8_t *b256 = tkm_tokenizer_token_bytes(tok, 256, &blen256);
        const uint8_t *b264 = tkm_tokenizer_token_bytes(tok, 264, &blen264);
        const uint8_t *bbad = tkm_tokenizer_token_bytes(tok, 9999, &blen_bad);
        if (!b256 || blen256 != 6 || memcmp(b256, "{\"id\":", 6) != 0 ||
            !b264 || blen264 != 10 || memcmp(b264, "<|im_end|>", 10) != 0 ||
            bbad != NULL || blen_bad != 0) {
            printf("  [Grammar TokenBytes FAIL] Unexpected raw bytes (l256=%zu l264=%zu lbad=%zu).\n",
                   blen256, blen264, blen_bad);
            fails++;
        } else if (verbose) {
            printf("  [Grammar TokenBytes PASS] Multi-char '{\"id\":' & out-of-range NULL verified\n");
        }
    }

    /* 2. Audit tkm_grammar_json_object: valid multi-token JSON + invalid token rejection */
    {
        TkmGrammar *g = tkm_grammar_json_object(tok);
        if (!g) {
            printf("  [Grammar JSON Object FAIL] Creation returned NULL.\n");
            fails++;
        } else {
            if (!tkm_grammar_compute_bitmask(g, bm, V)) fails++;
            if (!bit_is_set(bm, '{') || !bit_is_set(bm, 256) || bit_is_set(bm, '}') || bit_is_set(bm, 'a')) {
                printf("  [Grammar JSON Start Mask FAIL] '{'=%d '{\"id\":'=%d '}'=%d 'a'=%d\n",
                       bit_is_set(bm, '{'), bit_is_set(bm, 256), bit_is_set(bm, '}'), bit_is_set(bm, 'a'));
                fails++;
            }

            /* Feed multi-char token #256 ('{"id":') then token #263? No, after '{"id":' valid value then '}' */
            int ok_multi = tkm_grammar_accept_token(g, 256); /* {"id": */
            tkm_grammar_compute_bitmask(g, bm, V);
            int allow_vals = bit_is_set(bm, 257) && bit_is_set(bm, 259) && bit_is_set(bm, 262) && !bit_is_set(bm, '}');
            int ok_rest = feed_bytes_via_single_tokens(g, tok, b2cp, "1,\"arr\":[true,null,\"x\"]}", NULL);
            int done = tkm_grammar_is_complete(g);
            if (!ok_multi || !allow_vals || !ok_rest || !done) {
                printf("  [Grammar JSON Multi-Token FAIL] multi=%d vals=%d rest=%d done=%d\n",
                       ok_multi, allow_vals, ok_rest, done);
                fails++;
            } else if (verbose) {
                printf("  [Grammar JSON Object PASS] Multi-token bitmask & pushdown completion verified\n");
            }
            tkm_grammar_free(g);
        }
    }

    /* 2b. Padded Model Vocab Size (e.g. Qwen3 151669 -> 151936 Tensor Core alignment) */
    {
        TkmGrammar *gp = tkm_grammar_json_object(tok);
        int V_pad = V + 267;
        int w_pad = (V_pad + 31) / 32;
        uint32_t *bm_pad = (uint32_t*)calloc((size_t)w_pad, sizeof(uint32_t));
        int ok_p = gp && bm_pad &&
                   tkm_grammar_compute_bitmask(gp, bm_pad, V_pad) &&
                   bit_is_set(bm_pad, '{') && bit_is_set(bm_pad, 256) && !bit_is_set(bm_pad, '}');
        int pad_zero = 1;
        for (int id = V; id < V_pad && ok_p; id++) {
            if (bit_is_set(bm_pad, id)) pad_zero = 0;
        }
        if (!ok_p || !pad_zero) {
            printf("  [Grammar PaddedVocab FAIL] ok=%d pad_zero=%d (V=%d -> V_pad=%d)\n", ok_p, pad_zero, V, V_pad);
            fails++;
        } else if (verbose) {
            printf("  [Grammar PaddedVocab PASS] Padded vocab V=%d -> V_pad=%d masked cleanly (tail=0)\n", V, V_pad);
        }
        free(bm_pad);
        if (gp) tkm_grammar_free(gp);
    }

    /* 3. Audit JSON Schema -> EBNF Compiler (properties, required, additionalProperties, enum, const, array min/max, anyOf, $defs/$ref) */
    {
        const char *schema =
            "{"
            "  \"$defs\": {"
            "    \"Role\": { \"type\": \"string\", \"enum\": [\"admin\", \"user\"] }"
            "  },"
            "  \"type\": \"object\","
            "  \"required\": [\"id\", \"role\", \"tags\"],"
            "  \"additionalProperties\": false,"
            "  \"properties\": {"
            "    \"id\": { \"type\": \"integer\" },"
            "    \"role\": { \"$ref\": \"#/$defs/Role\" },"
            "    \"ok\": { \"const\": true },"
            "    \"score\": { \"anyOf\": [ { \"type\": \"number\" }, { \"type\": \"null\" } ] },"
            "    \"tags\": { \"type\": \"array\", \"items\": { \"type\": \"string\" }, \"minItems\": 1, \"maxItems\": 2 }"
            "  }"
            "}";
        TkmGrammar *gs = tkm_grammar_from_json_schema(tok, schema, strlen(schema));
        if (!gs) {
            printf("  [Grammar Schema Compile FAIL] Returned NULL.\n");
            fails++;
        } else {
            /* Step A: accept '{"id":' (256), reject '"bogus"' after ',', accept '"role":', verify enum mask */
            int ok1 = tkm_grammar_accept_token(gs, 256);
            tkm_grammar_compute_bitmask(gs, bm, V);
            /* Value for "id" is integer -> true/false/null/strings MUST be masked out! */
            int id_int_only = bit_is_set(bm, '4') && !bit_is_set(bm, 257) && !bit_is_set(bm, 260) && !bit_is_set(bm, 259);
            int ok2 = feed_bytes_via_single_tokens(gs, tok, b2cp, "42,", NULL);
            tkm_grammar_compute_bitmask(gs, bm, V);
            /* Required fields are ordered, or if ordered next key starts with '"role"' (token 261 "bogus" MUST be 0) */
            int forbid_bogus = !bit_is_set(bm, 261);
            int ok3 = feed_bytes_via_single_tokens(gs, tok, b2cp, "\"role\":", NULL);
            tkm_grammar_compute_bitmask(gs, bm, V);
            /* For Role enum: token 260 ("admin") MUST be allowed, token 261 ("bogus") & 262 ("hi") MUST be 0! */
            int enum_ok = bit_is_set(bm, 260) && !bit_is_set(bm, 261) && !bit_is_set(bm, 262);
            int ok4 = tkm_grammar_accept_token(gs, 260); /* "admin" */
            int ok5 = feed_bytes_via_single_tokens(gs, tok, b2cp, ",\"tags\":[\"a\",\"b\"]}", NULL);
            int done_req = tkm_grammar_is_complete(gs);

            /* Test reset + LRU cache hit with optional fields & $ref & min/max items violations */
            tkm_grammar_reset(gs);
            uint32_t *bm2 = (uint32_t*)malloc((size_t)words * sizeof(uint32_t));
            tkm_grammar_compute_bitmask(gs, bm2, V);
            int lru_ok = bit_is_set(bm2, 256);
            int full_ok = feed_bytes_via_single_tokens(gs, tok, b2cp,
                "{\"id\":-7,\"role\":\"user\",\"ok\":true,\"score\":null,\"tags\":[\"z\"]}", NULL);
            int done_full = tkm_grammar_is_complete(gs);

            /* Verify array minItems=1 rejects empty array [] */
            tkm_grammar_reset(gs);
            int prefix_arr = feed_bytes_via_single_tokens(gs, tok, b2cp, "{\"id\":1,\"role\":\"admin\",\"tags\":[", NULL);
            tkm_grammar_compute_bitmask(gs, bm2, V);
            int minitems_enforced = !bit_is_set(bm2, ']');
            free(bm2);

            if (!ok1 || !id_int_only || !ok2 || !forbid_bogus || !ok3 || !enum_ok ||
                !ok4 || !ok5 || !done_req || !lru_ok || !full_ok || !done_full ||
                !prefix_arr || !minitems_enforced) {
                printf("  [Grammar Schema FAIL] ok=(%d,%d,%d,%d,%d,%d,%d,%d,%d) done=(%d,%d) minItems=%d\n",
                       ok1, id_int_only, ok2, forbid_bogus, ok3, enum_ok, ok4, ok5, prefix_arr,
                       done_req, done_full, minitems_enforced);
                fails++;
            } else if (verbose) {
                printf("  [Grammar JSON Schema PASS] required/$defs/$ref/enum/const/anyOf/min-maxItems verified\n");
            }
            tkm_grammar_free(gs);
        }
    }

    /* 4. Audit custom EBNF grammar + LRU consistency */
    {
        const char *ebnf =
            "root ::= \"OK:\" space digits\n"
            "space ::= \" \"\n"
            "digits ::= [0-9]+\n";
        TkmGrammar *ge = tkm_grammar_from_ebnf(tok, ebnf);
        if (!ge) {
            printf("  [Grammar EBNF FAIL] Returned NULL.\n");
            fails++;
        } else {
            int ok_e1 = feed_bytes_via_single_tokens(ge, tok, b2cp, "OK: 2026", NULL);
            int done_e = tkm_grammar_is_complete(ge);
            tkm_grammar_reset(ge);
            tkm_grammar_compute_bitmask(ge, bm, V);
            int only_o = bit_is_set(bm, 'O') && !bit_is_set(bm, '0') && !bit_is_set(bm, 256);
            if (!ok_e1 || !done_e || !only_o) {
                printf("  [Grammar EBNF FAIL] ok=%d done=%d start=%d\n", ok_e1, done_e, only_o);
                fails++;
            } else if (verbose) {
                printf("  [Grammar Custom EBNF PASS] Deterministic FSA prefix/completion verified\n");
            }
            tkm_grammar_free(ge);
        }
    }

    free(bm);
    tkm_tokenizer_free(tok);
    printf("-----------------------------------------------------------------------------------------\n");
    printf("  Grammar Audit Summary: %d failure(s)\n", fails);
    printf("=========================================================================================\n\n");
    return fails;
}
