// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32
//
// tests/tkm_audit_security.c -- Negative / Malformed Input & HTTP/JSON Security Regression Audit
//   Runs in both Headless CI (including Linux ASan+UBSan) and Full GPU modes.
//   Covers:
//     S1. GGUF parser malformed/truncated/overflow inputs
//     S2. Image decoder (PNG/BMP/JPEG/PPM/Base64) malformed/overflow/bad-DEFLATE inputs
//     S3. Tokenizer malformed JSON, invalid UTF-8, out-of-range IDs, zero-cap buffers
//     S4. Grammar EBNF & JSON Schema malformed/deeply-nested/invalid-token inputs
//     S5. Core DSL parser & shape inference malformed/overflow inputs
//     S6. Studio HTTP/JSON API auth, payload limit, path traversal, method & JSON escaping

#include "tkm_audit.h"
#include "tkm_tokenizer.h"
#include "tkm_grammar.h"
#include "tkm_image.h"
#include "../src/tkm_studio.h"

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int write_temp_bytes_impl(const char *path, const uint8_t *data, size_t len) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return 0;
    if (len > 0 && fwrite(data, 1, len, fp) != len) {
        fclose(fp);
        remove(path);
        return 0;
    }
    if (fclose(fp) != 0) {
        remove(path);
        return 0;
    }
    return 1;
}

static int write_temp_bytes(const char *path, const uint8_t *data, size_t len) {
    double start = tkm_audit_start_stage();
    int ok = write_temp_bytes_impl(path, data, len);
    tkm_audit_elapsed(STAGE_IO, start);
    return ok;
}

static void put_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void put_u64_le(uint8_t *p, uint64_t v) {
    put_u32_le(p, (uint32_t)(v & 0xFFFFFFFFu));
    put_u32_le(p + 4, (uint32_t)(v >> 32));
}

static void put_u32_be(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)((v >> 24) & 0xFFu);
    p[1] = (uint8_t)((v >> 16) & 0xFFu);
    p[2] = (uint8_t)((v >> 8) & 0xFFu);
    p[3] = (uint8_t)(v & 0xFFu);
}

/* =========================================================================
 * S1: GGUF Negative / Malformed Parser Tests
 * ========================================================================= */
static int test_gguf_negative(int verbose) {
    int fails = 0;
    /* Keep the required open failure reproducible inside a private run. */
    const char *fault = getenv("TKM_AUDIT_FAIL_FIXTURE");
    const char *tmp = fault && !strcmp(fault, "gguf")
        ? "missing-directory/tkm_sec_test_bad.gguf" : "tkm_sec_test_bad.gguf";

    /* 1a. Empty file */
    TKM_AUDIT_REQUIRE(write_temp_bytes(tmp, NULL, 0));
    {
        TkmGgufFile *gf = tkm_gguf_open(tmp);
        if (gf) { tkm_gguf_close(gf); fails++; fprintf(stderr, "  [FAIL][S1] Accepted empty GGUF\n"); }
        remove(tmp);
    }

    /* 1b. Wrong magic */
    {
        uint8_t buf[32];
        memset(buf, 0, sizeof(buf));
        memcpy(buf, "XXXX", 4);
        TKM_AUDIT_REQUIRE(write_temp_bytes(tmp, buf, sizeof(buf)));
        {
            TkmGgufFile *gf = tkm_gguf_open(tmp);
            if (gf) { tkm_gguf_close(gf); fails++; fprintf(stderr, "  [FAIL][S1] Accepted bad magic GGUF\n"); }
            remove(tmp);
        }
    }

    /* 1c. Truncated header (magic + version only) */
    {
        uint8_t buf[8] = { 'G', 'G', 'U', 'F', 3, 0, 0, 0 };
        TKM_AUDIT_REQUIRE(write_temp_bytes(tmp, buf, sizeof(buf)));
        {
            TkmGgufFile *gf = tkm_gguf_open(tmp);
            if (gf) { tkm_gguf_close(gf); fails++; fprintf(stderr, "  [FAIL][S1] Accepted truncated GGUF header\n"); }
            remove(tmp);
        }
    }

    /* 1d. Huge n_tensors / n_kv overflow */
    {
        uint8_t buf[24];
        memcpy(buf, "GGUF", 4);
        put_u32_le(buf + 4, 3u);
        put_u64_le(buf + 8, 0xFFFFFFFFFFFFFFFFULL);
        put_u64_le(buf + 16, 0x7FFFFFFFULL);
        TKM_AUDIT_REQUIRE(write_temp_bytes(tmp, buf, sizeof(buf)));
        {
            TkmGgufFile *gf = tkm_gguf_open(tmp);
            if (gf) { tkm_gguf_close(gf); fails++; fprintf(stderr, "  [FAIL][S1] Accepted overflow tensor/kv count\n"); }
            remove(tmp);
        }
    }

    /* 1e. Malicious KV key length exceeding file size */
    {
        uint8_t buf[40];
        memset(buf, 0, sizeof(buf));
        memcpy(buf, "GGUF", 4);
        put_u32_le(buf + 4, 3u);
        put_u64_le(buf + 8, 0ULL);   /* n_tensors = 0 */
        put_u64_le(buf + 16, 1ULL);  /* n_kv = 1 */
        put_u64_le(buf + 24, 0x0000000010000000ULL); /* key len = 256MB in 40B file */
        TKM_AUDIT_REQUIRE(write_temp_bytes(tmp, buf, sizeof(buf)));
        {
            TkmGgufFile *gf = tkm_gguf_open(tmp);
            if (gf) { tkm_gguf_close(gf); fails++; fprintf(stderr, "  [FAIL][S1] Accepted OOB KV key length\n"); }
            remove(tmp);
        }
    }

    /* 1f. Unknown/invalid KV value type + truncated array */
    {
        uint8_t buf[48];
        memset(buf, 0, sizeof(buf));
        memcpy(buf, "GGUF", 4);
        put_u32_le(buf + 4, 3u);
        put_u64_le(buf + 8, 0ULL);
        put_u64_le(buf + 16, 1ULL);
        put_u64_le(buf + 24, 1ULL);  /* key len = 1 */
        buf[32] = 'k';
        put_u32_le(buf + 33, 999u);  /* invalid vtype */
        TKM_AUDIT_REQUIRE(write_temp_bytes(tmp, buf, sizeof(buf)));
        {
            TkmGgufFile *gf = tkm_gguf_open(tmp);
            if (gf) { tkm_gguf_close(gf); fails++; fprintf(stderr, "  [FAIL][S1] Accepted invalid KV vtype\n"); }
            remove(tmp);
        }
    }

    /* 1g. Truncated ARRAY metadata with huge element count */
    {
        uint8_t buf[56];
        memset(buf, 0, sizeof(buf));
        memcpy(buf, "GGUF", 4);
        put_u32_le(buf + 4, 3u);
        put_u64_le(buf + 8, 0ULL);
        put_u64_le(buf + 16, 1ULL);
        put_u64_le(buf + 24, 1ULL);
        buf[32] = 'a';
        put_u32_le(buf + 33, 9u);    /* GGUF_TYPE_ARRAY */
        put_u32_le(buf + 37, 8u);    /* elem type = STRING */
        put_u64_le(buf + 41, 1000000ULL);
        TKM_AUDIT_REQUIRE(write_temp_bytes(tmp, buf, sizeof(buf)));
        {
            TkmGgufFile *gf = tkm_gguf_open(tmp);
            if (gf) { tkm_gguf_close(gf); fails++; fprintf(stderr, "  [FAIL][S1] Accepted truncated GGUF array\n"); }
            TkmTokenizer *tok = tkm_tokenizer_load_gguf(tmp);
            if (tok) { tkm_tokenizer_free(tok); fails++; fprintf(stderr, "  [FAIL][S1] Tokenizer loaded truncated GGUF\n"); }
            remove(tmp);
        }
    }

    /* 1h. Tensor with absurd rank n_dims = 99 */
    {
        uint8_t buf[64];
        memset(buf, 0, sizeof(buf));
        memcpy(buf, "GGUF", 4);
        put_u32_le(buf + 4, 3u);
        put_u64_le(buf + 8, 1ULL);   /* n_tensors = 1 */
        put_u64_le(buf + 16, 0ULL);  /* n_kv = 0 */
        put_u64_le(buf + 24, 1ULL);  /* name len = 1 */
        buf[32] = 'w';
        put_u32_le(buf + 33, 99u);   /* n_dims = 99 (> max rank) */
        TKM_AUDIT_REQUIRE(write_temp_bytes(tmp, buf, sizeof(buf)));
        {
            TkmGgufFile *gf = tkm_gguf_open(tmp);
            if (gf) { tkm_gguf_close(gf); fails++; fprintf(stderr, "  [FAIL][S1] Accepted absurd tensor rank\n"); }
            remove(tmp);
        }
    }

    if (verbose) printf("  [S1] GGUF negative parser checks: %d failure(s)\n", fails);
    return fails;
}

/* =========================================================================
 * S2: Image Decoder Negative / Malformed / Overflow Tests
 * ========================================================================= */
static int test_image_negative(int verbose) {
    int fails = 0;
    TkmImage img;
    memset(&img, 0, sizeof(img));

    /* 2a. NULL / empty / garbage */
    if (tkm_image_load_memory(NULL, 0, &img) != 0) { fails++; tkm_image_free(&img); }
    {
        const uint8_t junk[8] = { 0xDE, 0xAD, 0xBE, 0xEF, 0x00, 0x11, 0x22, 0x33 };
        if (tkm_image_load_memory(junk, sizeof(junk), &img) != 0) { fails++; tkm_image_free(&img); }
    }

    /* 2b. PNG with 0x7FFFFFFF x 0x7FFFFFFF IHDR (dimension overflow) */
    {
        uint8_t png[33];
        const uint8_t sig[8] = { 137, 80, 78, 71, 13, 10, 26, 10 };
        memcpy(png, sig, 8);
        put_u32_be(png + 8, 13u);
        memcpy(png + 12, "IHDR", 4);
        put_u32_be(png + 16, 0x7FFFFFFFu);
        put_u32_be(png + 20, 0x7FFFFFFFu);
        png[24] = 8; /* bit depth */
        png[25] = 2; /* RGB */
        png[26] = 0; png[27] = 0; png[28] = 0;
        put_u32_be(png + 29, 0u);
        if (tkm_image_load_memory(png, sizeof(png), &img) != 0) {
            fails++; tkm_image_free(&img);
            fprintf(stderr, "  [FAIL][S2] Accepted overflow PNG IHDR\n");
        }
    }

    /* 2c. PNG with valid 2x2 IHDR but malformed/truncated IDAT DEFLATE stream */
    {
        uint8_t png[64];
        const uint8_t sig[8] = { 137, 80, 78, 71, 13, 10, 26, 10 };
        memcpy(png, sig, 8);
        put_u32_be(png + 8, 13u);
        memcpy(png + 12, "IHDR", 4);
        put_u32_be(png + 16, 2u);
        put_u32_be(png + 20, 2u);
        png[24] = 8; png[25] = 2; png[26] = 0; png[27] = 0; png[28] = 0;
        put_u32_be(png + 29, 0u);
        /* IDAT with bogus zlib header + truncated stored block (LEN != ~NLEN) */
        put_u32_be(png + 33, 8u);
        memcpy(png + 37, "IDAT", 4);
        png[41] = 0x78; png[42] = 0x9C; /* valid zlib hdr */
        png[43] = 0x01; /* final stored block */
        png[44] = 0xFF; png[45] = 0x00; /* LEN = 255 */
        png[46] = 0x00; png[47] = 0x00; /* NLEN mismatch */
        png[48] = 0x00;
        put_u32_be(png + 49, 0u);
        if (tkm_image_load_memory(png, 53, &img) != 0) {
            fails++; tkm_image_free(&img);
            fprintf(stderr, "  [FAIL][S2] Accepted corrupt PNG IDAT\n");
        }
    }

    /* 2d. BMP with INT32_MIN height (UBSan abs overflow check) and OOB pixel offset */
    {
        uint8_t bmp[64];
        memset(bmp, 0, sizeof(bmp));
        bmp[0] = 'B'; bmp[1] = 'M';
        put_u32_le(bmp + 2, 64u);
        put_u32_le(bmp + 10, 54u);
        put_u32_le(bmp + 14, 40u);
        put_u32_le(bmp + 18, 4u);          /* width = 4 */
        put_u32_le(bmp + 22, 0x80000000u); /* height = INT32_MIN */
        bmp[26] = 1; bmp[28] = 24;
        if (tkm_image_load_memory(bmp, sizeof(bmp), &img) != 0) {
            fails++; tkm_image_free(&img);
            fprintf(stderr, "  [FAIL][S2] Accepted INT32_MIN height BMP\n");
        }
    }

    /* 2e. Truncated JPEG (SOI + invalid SOF0 length < 2) */
    {
        const uint8_t jpg[6] = { 0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x01 };
        if (tkm_image_load_memory(jpg, sizeof(jpg), &img) != 0) {
            fails++; tkm_image_free(&img);
            fprintf(stderr, "  [FAIL][S2] Accepted malformed JPEG marker\n");
        }
    }

    /* 2f. Malformed PPM (huge dims, zero dims, maxval=0) */
    {
        const char *bad_ppms[] = {
            "P6\n99999999 99999999\n255\nabc",
            "P6\n0 10\n255\n",
            "P6\n2 2\n0\n123456789012"
        };
        for (size_t i = 0; i < sizeof(bad_ppms) / sizeof(bad_ppms[0]); i++) {
            if (tkm_image_load_memory((const uint8_t *)bad_ppms[i], strlen(bad_ppms[i]), &img) != 0) {
                fails++; tkm_image_free(&img);
                fprintf(stderr, "  [FAIL][S2] Accepted malformed PPM #%zu\n", i);
            }
        }
    }

    /* 2g. Malformed Base64 / Data URI */
    {
        const char *bad_b64[] = {
            "",
            "data:image/png;base64,",
            "====",
            "data:image/png;base64,@@@@"
        };
        for (size_t i = 0; i < sizeof(bad_b64) / sizeof(bad_b64[0]); i++) {
            if (tkm_image_load_base64(bad_b64[i], strlen(bad_b64[i]), &img) != 0) {
                fails++; tkm_image_free(&img);
                fprintf(stderr, "  [FAIL][S2] Accepted malformed base64 #%zu\n", i);
            }
        }
    }

    if (verbose) printf("  [S2] Image negative decoder checks: %d failure(s)\n", fails);
    return fails;
}

/* =========================================================================
 * S3: Tokenizer Negative / Malformed JSON / Invalid UTF-8 / OOB ID Tests
 * ========================================================================= */
static int test_tokenizer_negative(int verbose) {
    int fails = 0;

    /* 3a. Malformed JSON buffers */
    const char *bad_jsons[] = {
        "",
        "{}",
        "{invalid",
        "{\"model\": \"unclosed",
        "{\"model\":{\"vocab\":123}}",
        "{\"model\":{\"vocab\":{\"a\":-5},\"merges\":[]}}"
    };
    for (size_t i = 0; i < sizeof(bad_jsons) / sizeof(bad_jsons[0]); i++) {
        TkmTokenizer *t = tkm_tokenizer_load_buffer(bad_jsons[i], strlen(bad_jsons[i]));
        if (t) {
            /* If a forgiving parser ever accepts an empty/negative vocab, ensure vocab_size >= 0 and free cleanly */
            if (tkm_tokenizer_vocab_size(t) < 0) fails++;
            tkm_tokenizer_free(t);
        }
    }

    /* 3b. Minimal valid tokenizer: test invalid UTF-8, OOB token IDs, and zero-capacity buffers */
    const char *toks[4] = { "a", "b", "ab", "<|endoftext|>" };
    const size_t tlens[4] = { 1, 1, 2, 13 };
    const int32_t ttypes[4] = { 1, 1, 1, 3 };
    const char *merges[1] = { "a b" };
    const size_t mlens[1] = { 3 };
    TkmTokenizer *tok = tkm_tokenizer_from_arrays("gpt2", NULL, toks, tlens, ttypes, NULL,
                                                  4, merges, mlens, 1, 3, 3);
    if (!tok) {
        fails++;
        fprintf(stderr, "  [FAIL][S3] Failed to create minimal tokenizer for negative tests\n");
        return fails;
    }

    /* Invalid UTF-8 byte sequences (lone continuation, overlong, surrogate, >U+10FFFF) */
    const char bad_utf8[] = "\x80\xFF\xC0\xAF\xED\xA0\x80\xF4\x90\x80\x80" "ab";
    int32_t ids[32];
    (void)tkm_tokenizer_encode(tok, bad_utf8, 0, 1, ids, 32);
    /* Zero-capacity encode & decode must not write OOB */
    (void)tkm_tokenizer_encode(tok, "abab", 1, 1, NULL, 0);
    (void)tkm_tokenizer_encode(tok, "abab", 1, 1, ids, 0);

    /* Out-of-range token IDs */
    const int32_t oob_ids[5] = { -1, INT32_MIN, 4, 999999, INT32_MAX };
    char out_buf[64];
    (void)tkm_tokenizer_decode(tok, oob_ids, 5, 0, out_buf, sizeof(out_buf));
    (void)tkm_tokenizer_decode(tok, oob_ids, 5, 0, NULL, 0);

    TkmUtf8Stream st;
    tkm_utf8_stream_init(&st);
    for (int i = 0; i < 5; i++) {
        (void)tkm_tokenizer_decode_stream(tok, &st, oob_ids[i], 0, out_buf, sizeof(out_buf));
    }
    (void)tkm_utf8_stream_flush(&st, out_buf, sizeof(out_buf));

    tkm_tokenizer_free(tok);
    if (verbose) printf("  [S3] Tokenizer negative & OOB checks: %d failure(s)\n", fails);
    return fails;
}

/* =========================================================================
 * S4: Grammar EBNF & JSON Schema Negative / Deep Nesting Tests
 * ========================================================================= */
static int test_grammar_negative(int verbose) {
    int fails = 0;
    const char *toks[4] = { "{", "}", "\"a\"", "1" };
    const size_t tlens[4] = { 1, 1, 3, 1 };
    TkmTokenizer *tok = tkm_tokenizer_from_arrays("gpt2", NULL, toks, tlens, NULL, NULL,
                                                  4, NULL, NULL, 0, -1, -1);
    if (!tok) {
        fails++;
        fprintf(stderr, "  [FAIL][S4] Failed to create tokenizer for grammar negative tests\n");
        return fails;
    }

    /* 4a. Malformed EBNF strings */
    const char *bad_ebnfs[] = {
        "",
        "root ::= (\"a\"",
        "root ::= \"unclosed",
        "root ::= undefined_nonterminal",
        "::= \"no_lhs\""
    };
    for (size_t i = 0; i < sizeof(bad_ebnfs) / sizeof(bad_ebnfs[0]); i++) {
        TkmGrammar *g = tkm_grammar_from_ebnf(tok, bad_ebnfs[i]);
        if (g) {
            tkm_grammar_free(g);
            fails++;
            fprintf(stderr, "  [FAIL][S4] Accepted malformed EBNF #%zu\n", i);
        }
    }

    /* 4b. Malformed & deeply nested JSON Schemas */
    const char *bad_schemas[] = {
        "",
        "{",
        "{\"type\":\"nonexistent_type_xyz\"}"
    };
    for (size_t i = 0; i < sizeof(bad_schemas) / sizeof(bad_schemas[0]); i++) {
        TkmGrammar *g = tkm_grammar_from_json_schema(tok, bad_schemas[i], strlen(bad_schemas[i]));
        if (g) tkm_grammar_free(g); /* Must not crash/leak even if fallback grammar is produced */
    }

    /* Deeply nested JSON schema (80 levels) -- must not stack overflow */
    char deep_schema[8192];
    size_t pos = 0;
    for (int d = 0; d < 80 && pos + 64 < sizeof(deep_schema); d++) {
        int n = snprintf(deep_schema + pos, sizeof(deep_schema) - pos,
                         "{\"type\":\"object\",\"properties\":{\"a\":");
        if (n > 0) pos += (size_t)n;
    }
    pos += (size_t)snprintf(deep_schema + pos, sizeof(deep_schema) - pos, "{\"type\":\"integer\"}");
    for (int d = 0; d < 80 && pos + 4 < sizeof(deep_schema); d++) {
        deep_schema[pos++] = '}';
        deep_schema[pos++] = '}';
    }
    deep_schema[pos] = '\0';
    {
        TkmGrammar *g = tkm_grammar_from_json_schema(tok, deep_schema, pos);
        if (g) tkm_grammar_free(g);
    }

    /* 4c. Valid JSON object grammar with out-of-range token_id in accept_token */
    {
        TkmGrammar *g = tkm_grammar_json_object(tok);
        if (!g) {
            fails++;
            fprintf(stderr, "  [FAIL][S4] Failed to build json_object grammar\n");
        } else {
            if (tkm_grammar_accept_token(g, -1) != 0) fails++;
            if (tkm_grammar_accept_token(g, 4) != 0) fails++;
            if (tkm_grammar_accept_token(g, INT32_MAX) != 0) fails++;
            tkm_grammar_free(g);
        }
    }

    tkm_tokenizer_free(tok);
    if (verbose) printf("  [S4] Grammar negative & nesting checks: %d failure(s)\n", fails);
    return fails;
}

/* =========================================================================
 * S5: Core DSL Parser & Shape Inference Negative / Overflow Tests
 * ========================================================================= */
static int test_dsl_negative(int verbose) {
    int fails = 0;
    TkmGraph g;
    char err[256];

    const char *bad_dsls[] = {
        "",
        "x = Input(shape=[0, 16])\n",
        "x = Input(shape=[-4, 16])\n",
        "x = Input(shape=[1000000, 1000000])\n",
        "x = Input(shape=[16])\ny = NonExistentOp(x, out=16)\n",
        "y = Linear(missing_node, out=16)\n",
        "x = Input(shape=[16])\ny = Linear(x, out=0)\n",
        "x = Input(shape=[16])\ny = Linear(x, out=-8)\n"
    };
    for (size_t i = 0; i < sizeof(bad_dsls) / sizeof(bad_dsls[0]); i++) {
        memset(&g, 0, sizeof(g));
        err[0] = '\0';
        int ok = tkm_parse_dsl_safe(&g, bad_dsls[i], 2, err, sizeof(err));
        if (ok) {
            fails++;
            fprintf(stderr, "  [FAIL][S5] Accepted malformed DSL #%zu: %s\n", i, bad_dsls[i]);
        }
    }

    /* Negative / zero batch size */
    memset(&g, 0, sizeof(g));
    if (tkm_parse_dsl_safe(&g, "x = Input(shape=[16])\ny = Linear(x, out=16)\n", -1, err, sizeof(err))) {
        fails++;
        fprintf(stderr, "  [FAIL][S5] Accepted batch=-1\n");
    }

    if (verbose) printf("  [S5] Core DSL negative & overflow checks: %d failure(s)\n", fails);
    return fails;
}

/* =========================================================================
 * S6: Studio HTTP / JSON API Security & Regression Tests
 * ========================================================================= */
static int test_studio_security(int verbose) {
    int fails = 0;
    const char *ct = NULL;
    char *body = NULL;
    size_t blen = 0;

    /* 6a. Constant-time token auth on /api/* (missing, empty, prefix, suffix) */
    const char *bad_tokens[] = { NULL, "", "tok-secret", "tok-secret-420", "TOK-SECRET-42" };
    for (size_t i = 0; i < sizeof(bad_tokens) / sizeof(bad_tokens[0]); i++) {
        int st = tkm_studio_dispatch_api_ex("GET", "/api/info", NULL, 0,
                                            bad_tokens[i], "tok-secret-42", &ct, &body, &blen);
        if (st != 401) {
            fails++;
            fprintf(stderr, "  [FAIL][S6] Expected 401 for bad token #%zu, got %d\n", i, st);
        }
        free(body); body = NULL;
    }

    /* Valid token must succeed */
    {
        int st = tkm_studio_dispatch_api_ex("GET", "/api/info?v=1", NULL, 0,
                                            "tok-secret-42", "tok-secret-42", &ct, &body, &blen);
        if (st != 200 || !body || strstr(body, "\"ok\":true") == NULL) {
            fails++;
            fprintf(stderr, "  [FAIL][S6] Valid token /api/info failed (status=%d)\n", st);
        }
        free(body); body = NULL;
    }

    /* 6b. Path traversal & unknown routes must return 404 */
    const char *bad_paths[] = {
        "/../../etc/passwd",
        "/api/../etc/passwd",
        "/api/info/extra",
        "/%2e%2e/secret"
    };
    for (size_t i = 0; i < sizeof(bad_paths) / sizeof(bad_paths[0]); i++) {
        int st = tkm_studio_dispatch_api("GET", bad_paths[i], NULL, 0, &ct, &body, &blen);
        if (st != 404) {
            fails++;
            fprintf(stderr, "  [FAIL][S6] Expected 404 for '%s', got %d\n", bad_paths[i], st);
        }
        free(body); body = NULL;
    }

    /* 6c. Disallowed methods (DELETE/PUT) -> 405; OPTIONS -> 204 */
    {
        int st = tkm_studio_dispatch_api("PUT", "/api/ops", "{}", 2, &ct, &body, &blen);
        if (st != 405) { fails++; fprintf(stderr, "  [FAIL][S6] Expected 405 for PUT, got %d\n", st); }
        free(body); body = NULL;

        st = tkm_studio_dispatch_api("OPTIONS", "/api/info", NULL, 0, &ct, &body, &blen);
        if (st != 204) { fails++; fprintf(stderr, "  [FAIL][S6] Expected 204 for OPTIONS, got %d\n", st); }
        free(body); body = NULL;
    }

    /* 6d. Oversized body (> 256 KB) -> 413 */
    {
        int st = tkm_studio_dispatch_api("POST", "/api/graph/compile", "{}", 300u * 1024u,
                                         &ct, &body, &blen);
        if (st != 413) { fails++; fprintf(stderr, "  [FAIL][S6] Expected 413 for oversized body, got %d\n", st); }
        free(body); body = NULL;
    }

    /* 6e. Malformed JSON -> 400; invalid DSL/formula with quotes & control chars -> ok:false JSON */
    const char *bad_json_bodies[] = {
        "",
        "{"
    };
    for (size_t i = 0; i < sizeof(bad_json_bodies) / sizeof(bad_json_bodies[0]); i++) {
        int st = tkm_studio_dispatch_api("POST", "/api/graph/compile",
                                         bad_json_bodies[i], strlen(bad_json_bodies[i]),
                                         &ct, &body, &blen);
        if (st != 400 || !body || blen == 0 || body[0] != '{' || body[blen - 1] != '}') {
            fails++;
            fprintf(stderr, "  [FAIL][S6] Bad compile JSON #%zu returned status=%d\n", i, st);
        }
        free(body); body = NULL;
    }

    {
        const char *bad_dsl_req = "{\"dsl\": \"x = Input(shape=[16])\\ny = BadOp(x, \\\"quote\\\")\", \"batch\": 1}";
        int st = tkm_studio_dispatch_api("POST", "/api/graph/compile",
                                         bad_dsl_req, strlen(bad_dsl_req),
                                         &ct, &body, &blen);
        if ((st != 200 && st != 400) || !body || blen == 0 ||
            body[0] != '{' || body[blen - 1] != '}' || strstr(body, "\"ok\":false") == NULL) {
            fails++;
            fprintf(stderr, "  [FAIL][S6] Bad DSL compile returned unexpected status=%d\n", st);
        }
        free(body); body = NULL;
    }

    {
        const char *bad_formula = "{\"formula\":\"invalid \\\"formula\\\" \\\\ \x01\"}";
        int st = tkm_studio_dispatch_api("POST", "/api/formula/analyze",
                                         bad_formula, strlen(bad_formula),
                                         &ct, &body, &blen);
        if ((st != 200 && st != 400) || !body || blen == 0 ||
            body[0] != '{' || body[blen - 1] != '}' || strstr(body, "\"ok\":false") == NULL) {
            fails++;
            fprintf(stderr, "  [FAIL][S6] Bad formula JSON returned status=%d\n", st);
        }
        free(body); body = NULL;
    }

    if (verbose) printf("  [S6] Studio HTTP/JSON security checks: %d failure(s)\n", fails);
    return fails;
}

int tkm_run_security_audit(int verbose) {
    int fails = 0;
    fails += test_gguf_negative(verbose);
    fails += test_image_negative(verbose);
    fails += test_tokenizer_negative(verbose);
    fails += test_grammar_negative(verbose);
    fails += test_dsl_negative(verbose);
    fails += test_studio_security(verbose);
    return fails;
}
