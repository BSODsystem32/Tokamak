// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/*
 * src/tkm_safetensors.c -- Zero-Dependency Pure-C .safetensors Loader & Exporter
 *   1. Native OS File Mapping (CreateFileMappingA / MapViewOfFile on Win32, mmap on POSIX)
 *   2. Strict Bounds-Checked Header JSON Parser (rejects truncated/malformed/OOB headers)
 *   3. Exact F32 / IEEE-754 F16 / BF16 Decoding
 *   4. Automatic Fused Packing & Unpacking (FC_Twin2x, FC_QKV3x, Fused QKV-Prep Bias & QKNorm)
 *   5. Optional HuggingFace Layout Transforms (2D Transpose & Split-Half -> Interleaved RoPE)
 */
#include "tkm.h"
#include <ctype.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif

/* Internal runtime hooks exported by src/tkm_lora_moe_audit.cu */
const TkmGraph *tkm_runtime_get_graph(const TkmRuntime *rt);
int tkm_audit_get_node_dims(const TkmRuntime *rt, int nid, int *in_dim, int *out_dim);
int tkm_audit_get_node_bias_elems(const TkmRuntime *rt, int nid);
int tkm_audit_read_node_weights(TkmRuntime *rt, int nid, float *h_W, float *h_bias,
                                float *h_w_vec, float *h_beta, int from_fp16_w);
int tkm_audit_write_node_weights(TkmRuntime *rt, int nid, const float *h_W, const float *h_bias,
                                 const float *h_w_vec, const float *h_beta);
int tkm_st_node_has_params(const TkmRuntime *rt, int nid,
                           int *has_W, int *has_bias, int *has_w_vec, int *has_beta, int *is_aliased_W);
int tkm_st_node_quant_info(const TkmRuntime *rt, int nid,
                           int *quant_type, int *group_size, int *in_dim, int *out_dim);
int tkm_st_node_hook_w_info(const TkmRuntime *rt, int nid, int *w1_len, int *w2_len);
int tkm_st_read_hook_weights(TkmRuntime *rt, int nid, float *h_w1, float *h_w2);
int tkm_st_write_hook_weights(TkmRuntime *rt, int nid, const float *h_w1, const float *h_w2);
int tkm_st_read_w4a16_node(TkmRuntime *rt, int nid,
                           uint32_t *h_q4, uint16_t *h_scales, uint8_t *h_zeros);
int tkm_st_write_w4a16_node(TkmRuntime *rt, int nid,
                            const uint32_t *h_q4, const uint16_t *h_scales, const uint8_t *h_zeros);
int tkm_st_write_w4a16_slice(TkmRuntime *rt, int nid, int col_offset, int col_count,
                             const uint32_t *h_q4_slice, const uint16_t *h_scales_slice, const uint8_t *h_zeros_slice);
int tkm_st_read_w8a16_node(TkmRuntime *rt, int nid, int8_t *h_q8, uint16_t *h_scales);
int tkm_st_write_w8a16_node(TkmRuntime *rt, int nid, const int8_t *h_q8, const uint16_t *h_scales);
int tkm_st_write_w8a16_slice(TkmRuntime *rt, int nid, int col_offset, int col_count,
                             const int8_t *h_q8_slice, const uint16_t *h_scales_slice);
int tkm_audit_dequant_w4a16_to_f32(TkmRuntime *rt, int nid, float *h_W_kn);
int tkm_audit_dequant_w8a16_to_f32(TkmRuntime *rt, int nid, float *h_W_kn);
int tkm_st_node_lora_info(const TkmRuntime *rt, int nid,
                          int *lora_r, float *lora_alpha, int *num_slices, int *slice_n, int *in_dim);
int tkm_st_read_lora_eff_scale(const TkmRuntime *rt, int nid, float *out_scale);
int tkm_st_read_lora_slice(TkmRuntime *rt, int nid, int slice_idx, float *h_A, float *h_B);
int tkm_st_write_lora_slice(TkmRuntime *rt, int nid, int slice_idx, const float *h_A, const float *h_B);
int tkm_st_node_moe_info(const TkmRuntime *rt, int nid,
                         int *experts, int *top_k, int *interm, int *norm_topk,
                         int *in_dim, int *quant_type, int *group_size);
int tkm_st_read_moe_fp32(TkmRuntime *rt, int nid,
                         float *h_router_ce, float *h_gu_ecd2, float *h_down_edc);
int tkm_st_write_moe_router(TkmRuntime *rt, int nid, const float *h_router_ce);
int tkm_st_write_moe_expert_fp32(TkmRuntime *rt, int nid, int expert_idx,
                                 const float *h_gu_cd2, const float *h_down_dc);
int tkm_st_write_moe_expert_w4a16(TkmRuntime *rt, int nid, int expert_idx,
                                  const uint32_t *h_gu_q4, const uint16_t *h_gu_sc, const uint8_t *h_gu_zp,
                                  const uint32_t *h_dn_q4, const uint16_t *h_dn_sc, const uint8_t *h_dn_zp);
int tkm_st_write_moe_expert_w8a16(TkmRuntime *rt, int nid, int expert_idx,
                                  const int8_t *h_gu_q8, const uint16_t *h_gu_sc,
                                  const int8_t *h_dn_q8, const uint16_t *h_dn_sc);
int tkm_st_node_moe_shared_info(const TkmRuntime *rt, int nid, int *shared_interm, int *shared_gate);
int tkm_st_read_moe_shared_fp32(TkmRuntime *rt, int nid,
                                float *h_sh_gu_cs2, float *h_sh_dn_sc, float *h_sh_gate_c);
int tkm_st_write_moe_shared_fp32(TkmRuntime *rt, int nid,
                                 const float *h_sh_gu_cs2, const float *h_sh_dn_sc, const float *h_sh_gate_c);
int tkm_st_write_moe_shared_w4a16(TkmRuntime *rt, int nid,
                                  const uint32_t *h_gu_q4, const uint16_t *h_gu_sc, const uint8_t *h_gu_zp,
                                  const uint32_t *h_dn_q4, const uint16_t *h_dn_sc, const uint8_t *h_dn_zp,
                                  const float *h_sh_gate_c);
int tkm_st_write_moe_shared_w8a16(TkmRuntime *rt, int nid,
                                  const int8_t *h_gu_q8, const uint16_t *h_gu_sc,
                                  const int8_t *h_dn_q8, const uint16_t *h_dn_sc,
                                  const float *h_sh_gate_c);

/* =========================================================================
   Cross-Platform Read-Only Memory Mapped File
   ========================================================================= */
typedef struct {
    const uint8_t *data;
    size_t         size;
#ifdef _WIN32
    HANDLE         hFile;
    HANDLE         hMap;
#else
    int            fd;
#endif
} TkmMappedFile;

static int tkm_mmap_open(const char *path, TkmMappedFile *mf) {
    memset(mf, 0, sizeof(*mf));
    if (!path) return 0;
#ifdef _WIN32
    mf->hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (mf->hFile == INVALID_HANDLE_VALUE) return 0;
    LARGE_INTEGER li;
    if (!GetFileSizeEx(mf->hFile, &li) || li.QuadPart < 8) {
        CloseHandle(mf->hFile);
        mf->hFile = INVALID_HANDLE_VALUE;
        return 0;
    }
    mf->size = (size_t)li.QuadPart;
    mf->hMap = CreateFileMappingA(mf->hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!mf->hMap) {
        CloseHandle(mf->hFile);
        mf->hFile = INVALID_HANDLE_VALUE;
        return 0;
    }
    mf->data = (const uint8_t*)MapViewOfFile(mf->hMap, FILE_MAP_READ, 0, 0, 0);
    if (!mf->data) {
        CloseHandle(mf->hMap);
        CloseHandle(mf->hFile);
        mf->hMap = NULL;
        mf->hFile = INVALID_HANDLE_VALUE;
        return 0;
    }
    return 1;
#else
    mf->fd = open(path, O_RDONLY);
    if (mf->fd < 0) return 0;
    struct stat st;
    if (fstat(mf->fd, &st) != 0 || st.st_size < 8) {
        close(mf->fd);
        mf->fd = -1;
        return 0;
    }
    mf->size = (size_t)st.st_size;
    void *p = mmap(NULL, mf->size, PROT_READ, MAP_PRIVATE, mf->fd, 0);
    if (p == MAP_FAILED) {
        close(mf->fd);
        mf->fd = -1;
        return 0;
    }
    mf->data = (const uint8_t*)p;
    return 1;
#endif
}

static void tkm_mmap_close(TkmMappedFile *mf) {
    if (!mf) return;
#ifdef _WIN32
    if (mf->data) UnmapViewOfFile(mf->data);
    if (mf->hMap) CloseHandle(mf->hMap);
    if (mf->hFile && mf->hFile != INVALID_HANDLE_VALUE) CloseHandle(mf->hFile);
#else
    if (mf->data && mf->size > 0) munmap((void*)mf->data, mf->size);
    if (mf->fd >= 0) close(mf->fd);
#endif
    memset(mf, 0, sizeof(*mf));
}

/* =========================================================================
   Strict .safetensors Header Parser & Validator
   ========================================================================= */
typedef enum {
    ST_DTYPE_UNKNOWN = 0,
    ST_DTYPE_F32     = 1,
    ST_DTYPE_F16     = 2,
    ST_DTYPE_BF16    = 3,
    ST_DTYPE_I32     = 4,
    ST_DTYPE_U8      = 5,
    ST_DTYPE_I8      = 6
} StDtype;

typedef struct {
    char     name[192];
    StDtype  dtype;
    int      ndims;
    int64_t  shape[8];
    uint64_t data_begin;
    uint64_t data_end;
    size_t   numel;
} StTensorEntry;

typedef struct {
    const char *p;
    const char *end;
} JsonCur;

static void j_skip_ws(JsonCur *c) {
    while (c->p < c->end && (*c->p == ' ' || *c->p == '\t' || *c->p == '\r' || *c->p == '\n'))
        c->p++;
}

static int j_parse_string(JsonCur *c, char *out, size_t cap) {
    j_skip_ws(c);
    if (c->p >= c->end || *c->p != '"') return 0;
    c->p++;
    size_t len = 0;
    while (c->p < c->end) {
        char ch = *c->p++;
        if (ch == '"') {
            if (out && cap > 0) {
                if (len >= cap) return 0;
                out[len] = '\0';
            }
            return 1;
        }
        if ((unsigned char)ch < 0x20) return 0;
        if (ch == '\\') {
            if (c->p >= c->end) return 0;
            char esc = *c->p++;
            switch (esc) {
                case '"': case '\\': case '/': ch = esc; break;
                case 'b': ch = '\b'; break;
                case 'f': ch = '\f'; break;
                case 'n': ch = '\n'; break;
                case 'r': ch = '\r'; break;
                case 't': ch = '\t'; break;
                case 'u':
                    if (c->end - c->p < 4) return 0;
                    for (int k = 0; k < 4; k++) {
                        if (!isxdigit((unsigned char)c->p[k])) return 0;
                    }
                    c->p += 4;
                    ch = '?';
                    break;
                default: return 0;
            }
        }
        if (out && len + 1 < cap) out[len] = ch;
        len++;
    }
    return 0;
}

static int j_parse_u64(JsonCur *c, uint64_t *out) {
    j_skip_ws(c);
    if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return 0;
    uint64_t val = 0;
    while (c->p < c->end && isdigit((unsigned char)*c->p)) {
        uint64_t d = (uint64_t)(*c->p - '0');
        if (val > (UINT64_MAX - d) / 10u) return 0;
        val = val * 10u + d;
        c->p++;
    }
    *out = val;
    return 1;
}

static int j_skip_value(JsonCur *c, int depth) {
    if (depth > 16) return 0;
    j_skip_ws(c);
    if (c->p >= c->end) return 0;
    char ch = *c->p;
    if (ch == '"') {
        return j_parse_string(c, NULL, 0);
    } else if (ch == '{') {
        c->p++;
        j_skip_ws(c);
        if (c->p < c->end && *c->p == '}') { c->p++; return 1; }
        for (;;) {
            if (!j_parse_string(c, NULL, 0)) return 0;
            j_skip_ws(c);
            if (c->p >= c->end || *c->p != ':') return 0;
            c->p++;
            if (!j_skip_value(c, depth + 1)) return 0;
            j_skip_ws(c);
            if (c->p >= c->end) return 0;
            if (*c->p == '}') { c->p++; return 1; }
            if (*c->p != ',') return 0;
            c->p++;
        }
    } else if (ch == '[') {
        c->p++;
        j_skip_ws(c);
        if (c->p < c->end && *c->p == ']') { c->p++; return 1; }
        for (;;) {
            if (!j_skip_value(c, depth + 1)) return 0;
            j_skip_ws(c);
            if (c->p >= c->end) return 0;
            if (*c->p == ']') { c->p++; return 1; }
            if (*c->p != ',') return 0;
            c->p++;
        }
    } else if (ch == '-' || isdigit((unsigned char)ch)) {
        if (ch == '-') c->p++;
        if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return 0;
        while (c->p < c->end && (isdigit((unsigned char)*c->p) || *c->p == '.' ||
               *c->p == 'e' || *c->p == 'E' || *c->p == '+' || *c->p == '-')) {
            c->p++;
        }
        return 1;
    } else if ((c->end - c->p) >= 4 && !memcmp(c->p, "true", 4)) {
        c->p += 4; return 1;
    } else if ((c->end - c->p) >= 5 && !memcmp(c->p, "false", 5)) {
        c->p += 5; return 1;
    } else if ((c->end - c->p) >= 4 && !memcmp(c->p, "null", 4)) {
        c->p += 4; return 1;
    }
    return 0;
}

static size_t st_dtype_bytes(StDtype dt) {
    switch (dt) {
        case ST_DTYPE_F32:  return 4;
        case ST_DTYPE_F16:  return 2;
        case ST_DTYPE_BF16: return 2;
        case ST_DTYPE_I32:  return 4;
        case ST_DTYPE_U8:   return 1;
        case ST_DTYPE_I8:   return 1;
        default:            return 0;
    }
}

static int parse_safetensors_header(const uint8_t *file_bytes, size_t file_size,
                                    StTensorEntry **out_entries, size_t *out_count,
                                    const uint8_t **out_data_base, size_t *out_data_len) {
    *out_entries = NULL;
    *out_count = 0;
    if (!file_bytes || file_size < 8) return 0;

    uint64_t hdr_len = 0;
    for (int b = 0; b < 8; b++)
        hdr_len |= ((uint64_t)file_bytes[b]) << (b * 8);

    if (hdr_len == 0 || hdr_len > (uint64_t)(100u * 1024u * 1024u) || hdr_len > (uint64_t)(file_size - 8))
        return 0;

    *out_data_base = file_bytes + 8 + (size_t)hdr_len;
    *out_data_len  = file_size - 8 - (size_t)hdr_len;

    JsonCur cur = { (const char*)(file_bytes + 8), (const char*)(file_bytes + 8 + (size_t)hdr_len) };
    j_skip_ws(&cur);
    if (cur.p >= cur.end || *cur.p != '{') return 0;
    cur.p++;

    size_t cap = 64, cnt = 0;
    StTensorEntry *arr = (StTensorEntry*)calloc(cap, sizeof(StTensorEntry));
    if (!arr) return 0;

    j_skip_ws(&cur);
    if (cur.p < cur.end && *cur.p == '}') {
        cur.p++;
        j_skip_ws(&cur);
        if (cur.p != cur.end) { free(arr); return 0; }
        *out_entries = arr;
        *out_count = 0;
        return 1;
    }

    for (;;) {
        char key[192];
        if (!j_parse_string(&cur, key, sizeof(key))) { free(arr); return 0; }
        j_skip_ws(&cur);
        if (cur.p >= cur.end || *cur.p != ':') { free(arr); return 0; }
        cur.p++;

        if (!strcmp(key, "__metadata__")) {
            j_skip_ws(&cur);
            if (cur.p >= cur.end || *cur.p != '{') { free(arr); return 0; }
            if (!j_skip_value(&cur, 1)) { free(arr); return 0; }
        } else {
            j_skip_ws(&cur);
            if (cur.p >= cur.end || *cur.p != '{') { free(arr); return 0; }
            cur.p++;

            StTensorEntry ent;
            memset(&ent, 0, sizeof(ent));
            snprintf(ent.name, sizeof(ent.name), "%s", key);
            int seen_dtype = 0, seen_shape = 0, seen_offsets = 0;

            j_skip_ws(&cur);
            if (cur.p >= cur.end || *cur.p == '}') { free(arr); return 0; }

            for (;;) {
                char fkey[64];
                if (!j_parse_string(&cur, fkey, sizeof(fkey))) { free(arr); return 0; }
                j_skip_ws(&cur);
                if (cur.p >= cur.end || *cur.p != ':') { free(arr); return 0; }
                cur.p++;

                if (!strcmp(fkey, "dtype")) {
                    char dstr[32];
                    if (!j_parse_string(&cur, dstr, sizeof(dstr))) { free(arr); return 0; }
                    if (!strcmp(dstr, "F32"))       ent.dtype = ST_DTYPE_F32;
                    else if (!strcmp(dstr, "F16"))  ent.dtype = ST_DTYPE_F16;
                    else if (!strcmp(dstr, "BF16")) ent.dtype = ST_DTYPE_BF16;
                    else if (!strcmp(dstr, "I32"))  ent.dtype = ST_DTYPE_I32;
                    else if (!strcmp(dstr, "U8"))   ent.dtype = ST_DTYPE_U8;
                    else if (!strcmp(dstr, "I8"))   ent.dtype = ST_DTYPE_I8;
                    else                            ent.dtype = ST_DTYPE_UNKNOWN;
                    seen_dtype = 1;
                } else if (!strcmp(fkey, "shape")) {
                    j_skip_ws(&cur);
                    if (cur.p >= cur.end || *cur.p != '[') { free(arr); return 0; }
                    cur.p++;
                    ent.ndims = 0;
                    j_skip_ws(&cur);
                    if (cur.p < cur.end && *cur.p == ']') {
                        cur.p++;
                    } else {
                        for (;;) {
                            uint64_t dim = 0;
                            if (ent.ndims >= 8 || !j_parse_u64(&cur, &dim) || dim > (uint64_t)INT_MAX) {
                                free(arr); return 0;
                            }
                            ent.shape[ent.ndims++] = (int64_t)dim;
                            j_skip_ws(&cur);
                            if (cur.p >= cur.end) { free(arr); return 0; }
                            if (*cur.p == ']') { cur.p++; break; }
                            if (*cur.p != ',') { free(arr); return 0; }
                            cur.p++;
                        }
                    }
                    seen_shape = 1;
                } else if (!strcmp(fkey, "data_offsets")) {
                    j_skip_ws(&cur);
                    if (cur.p >= cur.end || *cur.p != '[') { free(arr); return 0; }
                    cur.p++;
                    if (!j_parse_u64(&cur, &ent.data_begin)) { free(arr); return 0; }
                    j_skip_ws(&cur);
                    if (cur.p >= cur.end || *cur.p != ',') { free(arr); return 0; }
                    cur.p++;
                    if (!j_parse_u64(&cur, &ent.data_end)) { free(arr); return 0; }
                    j_skip_ws(&cur);
                    if (cur.p >= cur.end || *cur.p != ']') { free(arr); return 0; }
                    cur.p++;
                    seen_offsets = 1;
                } else {
                    if (!j_skip_value(&cur, 2)) { free(arr); return 0; }
                }

                j_skip_ws(&cur);
                if (cur.p >= cur.end) { free(arr); return 0; }
                if (*cur.p == '}') { cur.p++; break; }
                if (*cur.p != ',') { free(arr); return 0; }
                cur.p++;
            }

            if (!seen_dtype || !seen_shape || !seen_offsets) { free(arr); return 0; }
            if (ent.data_end < ent.data_begin || ent.data_end > (uint64_t)(*out_data_len)) {
                free(arr); return 0;
            }
            size_t numel = 1;
            for (int d = 0; d < ent.ndims; d++) {
                size_t sd = (size_t)ent.shape[d];
                if (sd > 0 && numel > SIZE_MAX / sd) { free(arr); return 0; }
                numel *= sd;
            }
            ent.numel = numel;
            size_t ebytes = st_dtype_bytes(ent.dtype);
            if (ebytes > 0) {
                if (numel > SIZE_MAX / ebytes || (uint64_t)(numel * ebytes) != (ent.data_end - ent.data_begin)) {
                    free(arr); return 0;
                }
            }

            if (cnt >= cap) {
                cap *= 2;
                StTensorEntry *narr = (StTensorEntry*)realloc(arr, cap * sizeof(StTensorEntry));
                if (!narr) { free(arr); return 0; }
                arr = narr;
            }
            arr[cnt++] = ent;
        }

        j_skip_ws(&cur);
        if (cur.p >= cur.end) { free(arr); return 0; }
        if (*cur.p == '}') { cur.p++; break; }
        if (*cur.p != ',') { free(arr); return 0; }
        cur.p++;
    }

    j_skip_ws(&cur);
    if (cur.p != cur.end) { free(arr); return 0; }

    *out_entries = arr;
    *out_count = cnt;
    return 1;
}

/* =========================================================================
   IEEE-754 F16 / BF16 / F32 Decoding & Layout Transformations
   ========================================================================= */
static float fp16_bits_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e = -14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                e--;
            }
            mant &= 0x03FFu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(float));
    return out;
}

static float bf16_bits_to_f32(uint16_t b) {
    uint32_t bits = ((uint32_t)b) << 16;
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(float));
    return out;
}

static uint16_t f32_to_fp16_bits(float v) {
    uint32_t bits = 0;
    memcpy(&bits, &v, sizeof(float));
    uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t exp  = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp == 0xFFu) {
        return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    int new_exp = (int)exp - 127 + 15;
    if (new_exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) return (uint16_t)sign;
        uint32_t m = mant | 0x800000u;
        int shift = 14 - new_exp;
        uint32_t r = (m >> shift);
        uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (r & 1u))) r++;
        return (uint16_t)(sign | r);
    }
    uint32_t r = (mant >> 13);
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) {
        r++;
        if (r == 0x0400u) {
            r = 0;
            new_exp++;
            if (new_exp >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)new_exp << 10) | r);
}

static uint32_t st_read_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static float st_read_scalar_f32(const StTensorEntry *ent, const uint8_t *data_base, size_t idx) {
    const uint8_t *p = data_base + ent->data_begin;
    if (ent->dtype == ST_DTYPE_F32) {
        float v = 0.0f; memcpy(&v, p + idx * 4, 4); return v;
    } else if (ent->dtype == ST_DTYPE_F16) {
        uint16_t h = (uint16_t)p[idx * 2] | ((uint16_t)p[idx * 2 + 1] << 8);
        return fp16_bits_to_f32(h);
    } else if (ent->dtype == ST_DTYPE_BF16) {
        uint16_t b = (uint16_t)p[idx * 2] | ((uint16_t)p[idx * 2 + 1] << 8);
        return bf16_bits_to_f32(b);
    }
    return 0.0f;
}

static uint16_t st_read_scalar_f16_bits(const StTensorEntry *ent, const uint8_t *data_base, size_t idx) {
    const uint8_t *p = data_base + ent->data_begin;
    if (ent->dtype == ST_DTYPE_F16) {
        return (uint16_t)p[idx * 2] | ((uint16_t)p[idx * 2 + 1] << 8);
    }
    return f32_to_fp16_bits(st_read_scalar_f32(ent, data_base, idx));
}

static int st_map_out_col(int col_hf, int out_dim, int rope_hd, uint32_t flags) {
    if ((flags & TKM_ST_PERMUTE_ROPE_SPLIT_HALF) &&
        rope_hd >= 2 && (rope_hd % 2 == 0) && (out_dim % rope_hd == 0)) {
        int h = col_hf / rope_hd;
        int j = col_hf % rope_hd;
        int half_d = rope_hd / 2;
        int mapped_j = (j < half_d) ? (2 * j) : (2 * (j - half_d) + 1);
        return h * rope_hd + mapped_j;
    }
    return col_hf;
}

static void quantize_f32_row_w4a16(const float *row_k, int K, int G,
                                   uint32_t *q4_row, uint16_t *sc_row, uint8_t *zp_row) {
    int K8 = K / 8;
    int ng = K / G;
    memset(q4_row, 0, (size_t)K8 * sizeof(uint32_t));
    for (int g = 0; g < ng; g++) {
        float vmin = 0.0f, vmax = 0.0f;
        int k0 = g * G;
        for (int ki = 0; ki < G; ki++) {
            float v = row_k[k0 + ki];
            if (v < vmin) vmin = v;
            if (v > vmax) vmax = v;
        }
        float span = vmax - vmin;
        if (span < 1e-12f) {
            sc_row[g] = 0x3C00u; /* 1.0f */
            zp_row[g] = 8u;
            for (int ki = 0; ki < G; ki++) {
                int k = k0 + ki;
                q4_row[k >> 3] |= (8u << (4 * (k & 7)));
            }
            continue;
        }
        uint16_t hs = f32_to_fp16_bits(span / 15.0f);
        float s_act = fp16_bits_to_f32(hs);
        if (s_act <= 0.0f) {
            hs = 0x3C00u;
            s_act = 1.0f;
        }
        int z = (int)lrintf(-vmin / s_act);
        if (z < 0) z = 0;
        if (z > 15) z = 15;
        sc_row[g] = hs;
        zp_row[g] = (uint8_t)z;
        for (int ki = 0; ki < G; ki++) {
            int k = k0 + ki;
            float v = row_k[k];
            int q = (int)lrintf(v / s_act) + z;
            if (q < 0) q = 0;
            if (q > 15) q = 15;
            q4_row[k >> 3] |= (((uint32_t)q & 0xFu) << (4 * (k & 7)));
        }
    }
}

static void quantize_f32_kn_to_w4a16(const float *w_kn, int K, int Ns, int G,
                                     uint32_t *q4_out, uint16_t *sc_out, uint8_t *zp_out) {
    int K8 = K / 8;
    int ng = K / G;
    float *row_buf = (float*)malloc((size_t)K * sizeof(float));
    if (!row_buf) return;
    for (int n = 0; n < Ns; n++) {
        for (int k = 0; k < K; k++) row_buf[k] = w_kn[(size_t)k * (size_t)Ns + (size_t)n];
        quantize_f32_row_w4a16(row_buf, K, G,
                               q4_out + (size_t)n * (size_t)K8,
                               sc_out + (size_t)n * (size_t)ng,
                               zp_out + (size_t)n * (size_t)ng);
    }
    free(row_buf);
}

static void quantize_f32_row_w8a16(const float *row_k, int K, int G,
                                   int8_t *q8_row, uint16_t *sc_row) {
    int ng = K / G;
    for (int g = 0; g < ng; g++) {
        float amax = 0.0f;
        int k0 = g * G;
        for (int ki = 0; ki < G; ki++) {
            float av = fabsf(row_k[k0 + ki]);
            if (av > amax) amax = av;
        }
        if (amax < 1e-12f) {
            sc_row[g] = 0x3C00u;
            memset(q8_row + k0, 0, (size_t)G);
            continue;
        }
        uint16_t hs = f32_to_fp16_bits(amax / 127.0f);
        float s_act = fp16_bits_to_f32(hs);
        if (s_act <= 0.0f) {
            hs = 0x3C00u;
            s_act = 1.0f;
        }
        sc_row[g] = hs;
        for (int ki = 0; ki < G; ki++) {
            int q = (int)lrintf(row_k[k0 + ki] / s_act);
            if (q < -127) q = -127;
            if (q >  127) q =  127;
            q8_row[k0 + ki] = (int8_t)q;
        }
    }
}

static void quantize_f32_kn_to_w8a16(const float *w_kn, int K, int Ns, int G,
                                     int8_t *q8_out, uint16_t *sc_out) {
    int ng = K / G;
    float *row_buf = (float*)malloc((size_t)K * sizeof(float));
    if (!row_buf) return;
    for (int n = 0; n < Ns; n++) {
        for (int k = 0; k < K; k++) row_buf[k] = w_kn[(size_t)k * (size_t)Ns + (size_t)n];
        quantize_f32_row_w8a16(row_buf, K, G,
                               q8_out + (size_t)n * (size_t)K,
                               sc_out + (size_t)n * (size_t)ng);
    }
    free(row_buf);
}

static int infer_rope_head_dim(const TkmGraph *g, int nid, int out_dim) {
    for (int i = nid; i < g->num_nodes; i++) {
        const TkmNode *n = &g->nodes[i];
        if (n->dead) continue;
        if ((n->op == OP_GQA_ATTN || n->op == OP_QKNORM || n->op == OP_ROPE) && n->head_dim > 0) {
            if (out_dim % n->head_dim == 0) return n->head_dim;
        }
    }
    if (out_dim % 64 == 0) return 64;
    if (out_dim % 128 == 0) return 128;
    return out_dim;
}

static int parse_tensor_slice_spec(const char *spec, char *base_name, size_t cap,
                                   int *has_slice, int *row0, int *row1) {
    if (has_slice) *has_slice = 0;
    if (row0) *row0 = 0;
    if (row1) *row1 = 0;
    if (!spec) return 0;
    size_t len = strlen(spec);
    if (len >= 5 && spec[len - 1] == ']') {
        const char *lb = strrchr(spec, '[');
        if (lb && lb > spec) {
            const char *colon = strchr(lb + 1, ':');
            if (colon && colon > lb + 1 && colon + 1 < spec + len - 1) {
                int valid = 1;
                int64_t a = 0, b = 0;
                for (const char *q = lb + 1; q < colon; q++) {
                    if (!isdigit((unsigned char)*q)) { valid = 0; break; }
                    int d = *q - '0';
                    if (a > ((int64_t)INT_MAX - d) / 10) { valid = 0; break; }
                    a = a * 10 + d;
                }
                for (const char *q = colon + 1; q < spec + len - 1; q++) {
                    if (!isdigit((unsigned char)*q)) { valid = 0; break; }
                    int d = *q - '0';
                    if (b > ((int64_t)INT_MAX - d) / 10) { valid = 0; break; }
                    b = b * 10 + d;
                }
                if (valid && a >= 0 && b > a && b <= (int64_t)INT_MAX) {
                    size_t blen = (size_t)(lb - spec);
                    if (blen >= cap) blen = cap - 1;
                    memcpy(base_name, spec, blen);
                    base_name[blen] = '\0';
                    if (has_slice) *has_slice = 1;
                    if (row0) *row0 = (int)a;
                    if (row1) *row1 = (int)b;
                    return 1;
                }
            }
        }
    }
    snprintf(base_name, cap, "%s", spec);
    return 1;
}

static void decode_raw_slice_f32(const StTensorEntry *ent, const uint8_t *data_base,
                                 size_t elem_offset, size_t count, float *out) {
    const uint8_t *src = data_base + (size_t)ent->data_begin;
    if (ent->dtype == ST_DTYPE_F32) {
        memcpy(out, src + elem_offset * 4, count * sizeof(float));
    } else if (ent->dtype == ST_DTYPE_F16) {
        src += elem_offset * 2;
        for (size_t i = 0; i < count; i++) {
            uint16_t u = (uint16_t)src[2 * i] | ((uint16_t)src[2 * i + 1] << 8);
            out[i] = fp16_bits_to_f32(u);
        }
    } else if (ent->dtype == ST_DTYPE_BF16) {
        src += elem_offset * 2;
        for (size_t i = 0; i < count; i++) {
            uint16_t u = (uint16_t)src[2 * i] | ((uint16_t)src[2 * i + 1] << 8);
            out[i] = bf16_bits_to_f32(u);
        }
    }
}

static int decode_tensor_to_f32_slice(const StTensorEntry *ent, const uint8_t *data_base,
                                      int expected_rows, int expected_cols, int is_2d,
                                      uint32_t flags, int rope_hd,
                                      int has_slice, int slice_r0, int slice_r1, float *dst) {
    if (!ent || (ent->dtype != ST_DTYPE_F32 && ent->dtype != ST_DTYPE_F16 && ent->dtype != ST_DTYPE_BF16))
        return 0;

    if (!is_2d && (flags & TKM_ST_TILE_HEADS) && expected_rows == 1) {
        if (has_slice || ent->numel == 0 || (expected_cols % (int)ent->numel) != 0) return 0;
        int tile_d = (int)ent->numel;
        float *raw = (float*)malloc((size_t)tile_d * sizeof(float));
        float *head_buf = (float*)malloc((size_t)tile_d * sizeof(float));
        if (!raw || !head_buf) { free(raw); free(head_buf); return 0; }
        decode_raw_slice_f32(ent, data_base, 0, (size_t)tile_d, raw);
        if (flags & TKM_ST_ADD_ONE) {
            for (int k = 0; k < tile_d; k++) raw[k] += 1.0f;
        }
        if (flags & TKM_ST_PERMUTE_ROPE_SPLIT_HALF) {
            if ((tile_d % 2) != 0) { free(raw); free(head_buf); return 0; }
            int half_d = tile_d / 2;
            for (int j = 0; j < half_d; j++) {
                head_buf[2 * j]     = raw[j];
                head_buf[2 * j + 1] = raw[half_d + j];
            }
        } else {
            memcpy(head_buf, raw, (size_t)tile_d * sizeof(float));
        }
        int reps = expected_cols / tile_d;
        for (int h = 0; h < reps; h++) {
            memcpy(dst + (size_t)h * (size_t)tile_d, head_buf, (size_t)tile_d * sizeof(float));
        }
        free(raw);
        free(head_buf);
        return 1;
    }

    size_t expected_numel = (size_t)expected_rows * (size_t)expected_cols;
    if (!is_2d && (flags & TKM_ST_SUM_TEMPORAL_PAIR) && ent->ndims == 5 && ent->shape[2] == 2) {
        int C_out = (int)ent->shape[0];
        int C_in  = (int)ent->shape[1];
        int kH    = (int)ent->shape[3];
        int kW    = (int)ent->shape[4];
        if (has_slice || C_out != expected_cols ||
            (size_t)C_in * (size_t)kH * (size_t)kW != (size_t)expected_rows) {
            return 0;
        }
        size_t raw_numel = expected_numel * 2u;
        float *raw = (float*)malloc(raw_numel * sizeof(float));
        if (raw_numel > 0 && !raw) return 0;
        decode_raw_slice_f32(ent, data_base, 0, raw_numel, raw);
        for (int co = 0; co < C_out; co++) {
            for (int ci = 0; ci < C_in; ci++) {
                for (int ky = 0; ky < kH; ky++) {
                    for (int kx = 0; kx < kW; kx++) {
                        size_t s0 = ((((size_t)co * (size_t)C_in + (size_t)ci) * 2u + 0u) * (size_t)kH + (size_t)ky) * (size_t)kW + (size_t)kx;
                        size_t s1 = ((((size_t)co * (size_t)C_in + (size_t)ci) * 2u + 1u) * (size_t)kH + (size_t)ky) * (size_t)kW + (size_t)kx;
                        float val = raw[s0] + raw[s1];
                        size_t dst_idx = (flags & TKM_ST_PERMUTE_CONV_OIHW)
                            ? (((size_t)(ky * kW + kx) * (size_t)C_in + (size_t)ci) * (size_t)C_out + (size_t)co)
                            : ((((size_t)co * (size_t)C_in + (size_t)ci) * (size_t)kH + (size_t)ky) * (size_t)kW + (size_t)kx);
                        dst[dst_idx] = val;
                    }
                }
            }
        }
        free(raw);
        return 1;
    }
    if (!is_2d && (flags & TKM_ST_PERMUTE_CONV_OIHW) && ent->ndims == 4) {
        int C_out = (int)ent->shape[0];
        int C_in  = (int)ent->shape[1];
        int kH    = (int)ent->shape[2];
        int kW    = (int)ent->shape[3];
        if (has_slice || C_out != expected_cols ||
            (size_t)C_in * (size_t)kH * (size_t)kW != (size_t)expected_rows) {
            return 0;
        }
        float *raw = (float*)malloc(expected_numel * sizeof(float));
        if (expected_numel > 0 && !raw) return 0;
        decode_raw_slice_f32(ent, data_base, 0, expected_numel, raw);
        for (int co = 0; co < C_out; co++) {
            for (int ci = 0; ci < C_in; ci++) {
                for (int ky = 0; ky < kH; ky++) {
                    for (int kx = 0; kx < kW; kx++) {
                        size_t src_idx = (((size_t)co * (size_t)C_in + (size_t)ci) * (size_t)kH + (size_t)ky) * (size_t)kW + (size_t)kx;
                        size_t dst_idx = ((size_t)(ky * kW + kx) * (size_t)C_in + (size_t)ci) * (size_t)C_out + (size_t)co;
                        dst[dst_idx] = raw[src_idx];
                    }
                }
            }
        }
        free(raw);
        return 1;
    }
    if (!is_2d && (flags & TKM_ST_PERMUTE_CONV1D_OIK) && ent->ndims == 3) {
        int C_out = (int)ent->shape[0];
        int Cin_g = (int)ent->shape[1];
        int kW    = (int)ent->shape[2];
        if (has_slice || C_out != expected_cols ||
            (size_t)Cin_g * (size_t)kW != (size_t)expected_rows) {
            return 0;
        }
        float *raw = (float*)malloc(expected_numel * sizeof(float));
        if (expected_numel > 0 && !raw) return 0;
        decode_raw_slice_f32(ent, data_base, 0, expected_numel, raw);
        for (int co = 0; co < C_out; co++) {
            for (int ci = 0; ci < Cin_g; ci++) {
                for (int kx = 0; kx < kW; kx++) {
                    size_t src_idx = ((size_t)co * (size_t)Cin_g + (size_t)ci) * (size_t)kW + (size_t)kx;
                    size_t dst_idx = ((size_t)kx * (size_t)Cin_g + (size_t)ci) * (size_t)C_out + (size_t)co;
                    dst[dst_idx] = raw[src_idx];
                }
            }
        }
        free(raw);
        return 1;
    }

    if (!is_2d && (flags & TKM_ST_PERMUTE_CONV_OIHW) && ent->ndims == 2) {
        int C_out = (int)ent->shape[0];
        int C_in  = (int)ent->shape[1];
        if (has_slice || C_out != expected_cols || C_in != expected_rows) return 0;
        float *raw = (float*)malloc(expected_numel * sizeof(float));
        if (expected_numel > 0 && !raw) return 0;
        decode_raw_slice_f32(ent, data_base, 0, expected_numel, raw);
        for (int co = 0; co < C_out; co++) {
            for (int ci = 0; ci < C_in; ci++) {
                dst[(size_t)ci * (size_t)C_out + (size_t)co] = raw[(size_t)co * (size_t)C_in + (size_t)ci];
            }
        }
        free(raw);
        return 1;
    }

    size_t elem_offset = 0;
    if (has_slice) {
        if (!is_2d && ent->ndims == 1) {
            if (slice_r0 < 0 || slice_r1 <= slice_r0 || slice_r1 > ent->shape[0]) return 0;
            if ((size_t)(slice_r1 - slice_r0) != expected_numel) return 0;
            elem_offset = (size_t)slice_r0;
        } else {
            if (!is_2d || ent->ndims != 2 || slice_r0 < 0 || slice_r1 <= slice_r0 || slice_r1 > ent->shape[0])
                return 0;
            int slice_rows = slice_r1 - slice_r0;
            if (flags & TKM_ST_TRANSPOSE_2D) {
                if (slice_rows != expected_cols || ent->shape[1] != expected_rows) return 0;
            } else {
                if (slice_rows != expected_rows || ent->shape[1] != expected_cols) return 0;
            }
            elem_offset = (size_t)slice_r0 * (size_t)ent->shape[1];
        }
    } else {
        if (ent->numel != expected_numel) return 0;
        if (is_2d && (ent->ndims == 2 || (ent->ndims == 4 && ent->shape[2] == 1 && ent->shape[3] == 1))) {
            if (flags & TKM_ST_TRANSPOSE_2D) {
                if (ent->shape[0] != expected_cols || ent->shape[1] != expected_rows) return 0;
            } else {
                if (ent->shape[0] != expected_rows || ent->shape[1] != expected_cols) return 0;
            }
        }
    }

    float *raw = (float*)malloc(expected_numel * sizeof(float));
    if (expected_numel > 0 && !raw) return 0;
    decode_raw_slice_f32(ent, data_base, elem_offset, expected_numel, raw);

    if (is_2d && (flags & TKM_ST_TRANSPOSE_2D)) {
        for (int r = 0; r < expected_rows; r++) {
            for (int c = 0; c < expected_cols; c++) {
                dst[(size_t)r * expected_cols + c] = raw[(size_t)c * expected_rows + r];
            }
        }
    } else if (expected_numel > 0) {
        memcpy(dst, raw, expected_numel * sizeof(float));
    }

    if (flags & TKM_ST_PERMUTE_ROPE_SPLIT_HALF) {
        if (rope_hd <= 0 || (rope_hd % 2 != 0) || (expected_cols % rope_hd != 0)) {
            free(raw);
            return 0;
        }
        int num_heads = expected_cols / rope_hd;
        int half_d = rope_hd / 2;
        memcpy(raw, dst, expected_numel * sizeof(float));
        for (int r = 0; r < expected_rows; r++) {
            const float *srow = raw + (size_t)r * expected_cols;
            float *drow = dst + (size_t)r * expected_cols;
            for (int h = 0; h < num_heads; h++) {
                const float *sh = srow + h * rope_hd;
                float *dh = drow + h * rope_hd;
                for (int j = 0; j < half_d; j++) {
                    dh[2 * j]     = sh[j];
                    dh[2 * j + 1] = sh[half_d + j];
                }
            }
        }
    }

    if (flags & TKM_ST_ADD_ONE) {
        for (size_t i = 0; i < expected_numel; i++) dst[i] += 1.0f;
    }

    free(raw);
    return 1;
}

static int decode_tensor_to_f32(const StTensorEntry *ent, const uint8_t *data_base,
                                int expected_rows, int expected_cols, int is_2d,
                                uint32_t flags, int rope_hd, float *dst) {
    return decode_tensor_to_f32_slice(ent, data_base, expected_rows, expected_cols,
                                      is_2d, flags, rope_hd, 0, 0, 0, dst);
}

static const StTensorEntry *find_st_entry_by_name(const StTensorEntry *entries, size_t count, const char *name) {
    for (size_t i = 0; i < count; i++) {
        if (!strcmp(entries[i].name, name)) return &entries[i];
    }
    return NULL;
}

static const StTensorEntry *resolve_tkm_tensor_slice(const StTensorEntry *entries, size_t count,
                                                     const TkmSafetensorMapEntry *custom_map, size_t num_map,
                                                     const char *canonical_name, uint32_t *out_flags,
                                                     int *has_slice, int *slice_r0, int *slice_r1) {
    if (out_flags) *out_flags = TKM_ST_NONE;
    if (has_slice) *has_slice = 0;
    if (slice_r0)  *slice_r0  = 0;
    if (slice_r1)  *slice_r1  = 0;
    if (custom_map && num_map > 0) {
        for (size_t m = 0; m < num_map; m++) {
            if (custom_map[m].target_param_name && custom_map[m].file_tensor_name &&
                !strcmp(custom_map[m].target_param_name, canonical_name)) {
                char base_name[224];
                parse_tensor_slice_spec(custom_map[m].file_tensor_name, base_name, sizeof(base_name),
                                        has_slice, slice_r0, slice_r1);
                if (out_flags) *out_flags = custom_map[m].flags;
                return find_st_entry_by_name(entries, count, base_name);
            }
        }
    }
    return find_st_entry_by_name(entries, count, canonical_name);
}

static const StTensorEntry *resolve_tkm_tensor(const StTensorEntry *entries, size_t count,
                                               const TkmSafetensorMapEntry *custom_map, size_t num_map,
                                               const char *canonical_name, uint32_t *out_flags) {
    return resolve_tkm_tensor_slice(entries, count, custom_map, num_map,
                                    canonical_name, out_flags, NULL, NULL, NULL);
}

static const char *node_effective_scope(const TkmGraph *g, int nid) {
    if (nid >= 0 && nid < g->num_nodes && g->nodes[nid].scope_name[0])
        return g->nodes[nid].scope_name;
    if (nid >= 0 && nid < g->num_nodes)
        return g->nodes[nid].tag;
    return "param";
}

static int strip_weight_suffix(const char *name, char *prefix, size_t cap) {
    if (!name) return 0;
    size_t len = strlen(name);
    const char *suf = ".weight";
    size_t slen = 7;
    if (len > slen && !strcmp(name + len - slen, suf)) {
        size_t plen = len - slen;
        if (plen >= cap) plen = cap - 1;
        memcpy(prefix, name, plen);
        prefix[plen] = '\0';
        return 1;
    }
    return 0;
}

static const char *find_custom_hf_weight_name(const TkmSafetensorMapEntry *custom_map, size_t num_map,
                                             const char *canon_scope, uint32_t *out_flags) {
    if (out_flags) *out_flags = TKM_ST_NONE;
    if (!custom_map || num_map == 0 || !canon_scope) return NULL;
    char wkey[192];
    snprintf(wkey, sizeof(wkey), "%s.weight", canon_scope);
    for (size_t m = 0; m < num_map; m++) {
        if (custom_map[m].target_param_name && custom_map[m].file_tensor_name &&
            !strcmp(custom_map[m].target_param_name, wkey)) {
            if (out_flags) *out_flags = custom_map[m].flags;
            return custom_map[m].file_tensor_name;
        }
    }
    return NULL;
}

static const StTensorEntry *resolve_quant_subtensor(const StTensorEntry *entries, size_t count,
                                                    const TkmSafetensorMapEntry *custom_map, size_t num_map,
                                                    const char *canon_scope, const char *suffix,
                                                    uint32_t *out_flags) {
    uint32_t wflags = TKM_ST_NONE;
    const char *hf_w = find_custom_hf_weight_name(custom_map, num_map, canon_scope, &wflags);
    char sub_key[192];
    snprintf(sub_key, sizeof(sub_key), "%s.%s", canon_scope, suffix);
    uint32_t explicit_flags = TKM_ST_NONE;
    const StTensorEntry *direct_map = resolve_tkm_tensor(entries, count, custom_map, num_map, sub_key, &explicit_flags);
    if (direct_map) {
        if (out_flags) *out_flags = (explicit_flags != TKM_ST_NONE) ? explicit_flags : wflags;
        return direct_map;
    }
    if (hf_w) {
        char prefix[192], hf_sub[224];
        if (strip_weight_suffix(hf_w, prefix, sizeof(prefix))) {
            snprintf(hf_sub, sizeof(hf_sub), "%s.%s", prefix, suffix);
            const StTensorEntry *hf_e = find_st_entry_by_name(entries, count, hf_sub);
            if (hf_e) {
                if (out_flags) *out_flags = wflags;
                return hf_e;
            }
        }
    }
    if (out_flags) *out_flags = wflags;
    return NULL;
}

static int gather_fc_slices(const TkmGraph *g, int nid, int out_dim,
                            const char *scopes[3], int widths[3], int col_offs[3]) {
    const TkmNode *n = &g->nodes[nid];
    if (n->op == OP_FC_TWIN_FUSED && n->orig_fc_ids[0] >= 0 && n->orig_fc_ids[1] >= 0) {
        int half_c = out_dim / 2;
        scopes[0] = node_effective_scope(g, n->orig_fc_ids[0]);
        scopes[1] = node_effective_scope(g, n->orig_fc_ids[1]);
        widths[0] = half_c;
        widths[1] = out_dim - half_c;
        col_offs[0] = 0;
        col_offs[1] = half_c;
        return 2;
    }
    if (n->op == OP_FC_QKV_FUSED && n->orig_fc_ids[0] >= 0 &&
        n->orig_fc_ids[1] >= 0 && n->orig_fc_ids[2] >= 0) {
        int off = 0;
        int ws[3] = { n->q_c, n->k_c, n->v_c };
        for (int s = 0; s < 3; s++) {
            scopes[s]   = node_effective_scope(g, n->orig_fc_ids[s]);
            widths[s]   = ws[s];
            col_offs[s] = off;
            off += ws[s];
        }
        return 3;
    }
    scopes[0]   = node_effective_scope(g, nid);
    widths[0]   = out_dim;
    col_offs[0] = 0;
    return 1;
}

/* =========================================================================
   Lossless Generic .safetensors Exporter (F32 / F16 / I32 / I8 / U8)
   ========================================================================= */
typedef struct {
    char     name[224];
    char     dtype_str[8];
    size_t   elem_bytes;
    int      ndims;
    int64_t  shape[4];
    void    *data;
    size_t   numel;
    size_t   byte_begin;
    size_t   byte_end;
} ExportTensor;

static int append_export_typed(ExportTensor **arr, size_t *cnt, size_t *cap,
                               const char *name, const char *dtype_str, size_t elem_bytes,
                               int ndims, const int64_t *shape, const void *src, size_t numel) {
    if (*cnt >= *cap) {
        size_t ncap = (*cap == 0) ? 64 : (*cap * 2);
        ExportTensor *n = (ExportTensor*)realloc(*arr, ncap * sizeof(ExportTensor));
        if (!n) return 0;
        *arr = n;
        *cap = ncap;
    }
    ExportTensor *e = &(*arr)[(*cnt)++];
    memset(e, 0, sizeof(*e));
    snprintf(e->name, sizeof(e->name), "%s", name);
    snprintf(e->dtype_str, sizeof(e->dtype_str), "%s", dtype_str);
    e->elem_bytes = elem_bytes;
    e->ndims = ndims;
    for (int d = 0; d < ndims; d++) e->shape[d] = shape[d];
    e->numel = numel;
    if (elem_bytes > 0 && numel > SIZE_MAX / elem_bytes) return 0;
    size_t bytes = numel * elem_bytes;
    e->data = malloc(bytes > 0 ? bytes : 1);
    if (!e->data) return 0;
    if (bytes > 0 && src) memcpy(e->data, src, bytes);
    return 1;
}

static int append_export(ExportTensor **arr, size_t *cnt, size_t *cap,
                         const char *name, int ndims, const int64_t *shape, const float *src, size_t numel) {
    return append_export_typed(arr, cnt, cap, name, "F32", sizeof(float), ndims, shape, src, numel);
}

static void free_exports(ExportTensor *arr, size_t cnt) {
    if (!arr) return;
    for (size_t i = 0; i < cnt; i++) free(arr[i].data);
    free(arr);
}

static int write_export_safetensors(const char *path, ExportTensor *exports, size_t cnt, const char *fmt) {
    size_t cur_byte = 0;
    size_t hdr_cap = 1024 + cnt * 280;
    char *hdr = (char*)malloc(hdr_cap);
    if (!hdr) return 0;
    int wn = snprintf(hdr, hdr_cap, "{\"__metadata__\":{\"format\":\"%s\"}", fmt ? fmt : "tokamak_v7");
    size_t hlen = (wn > 0 && (size_t)wn < hdr_cap) ? (size_t)wn : (hdr_cap - 1);

    for (size_t i = 0; i < cnt; i++) {
        ExportTensor *e = &exports[i];
        size_t bytes = e->numel * e->elem_bytes;
        e->byte_begin = cur_byte;
        e->byte_end   = cur_byte + bytes;
        cur_byte      = e->byte_end;

        char shape_buf[128];
        size_t slen = 0;
        shape_buf[slen++] = '[';
        for (int d = 0; d < e->ndims; d++) {
            int sn = snprintf(shape_buf + slen, sizeof(shape_buf) - slen,
                              "%s%lld", d > 0 ? "," : "", (long long)e->shape[d]);
            if (sn > 0) {
                size_t rem = sizeof(shape_buf) - 1 - slen;
                slen += ((size_t)sn < rem) ? (size_t)sn : rem;
            }
        }
        if (slen + 1 < sizeof(shape_buf)) shape_buf[slen++] = ']';
        shape_buf[slen] = '\0';

        if (hlen + 512 > hdr_cap) {
            hdr_cap *= 2;
            char *nh = (char*)realloc(hdr, hdr_cap);
            if (!nh) { free(hdr); return 0; }
            hdr = nh;
        }
        int en = snprintf(hdr + hlen, hdr_cap - hlen,
                          ",\"%s\":{\"dtype\":\"%s\",\"shape\":%s,\"data_offsets\":[%llu,%llu]}",
                          e->name, e->dtype_str, shape_buf,
                          (unsigned long long)e->byte_begin,
                          (unsigned long long)e->byte_end);
        if (en > 0) {
            size_t rem = hdr_cap - 1 - hlen;
            hlen += ((size_t)en < rem) ? (size_t)en : rem;
        }
    }
    if (hlen + 16 > hdr_cap) {
        hdr_cap += 32;
        char *nh = (char*)realloc(hdr, hdr_cap);
        if (!nh) { free(hdr); return 0; }
        hdr = nh;
    }
    hdr[hlen++] = '}';
    while ((hlen & 7u) != 0) hdr[hlen++] = ' ';

    FILE *f = fopen(path, "wb");
    if (!f) {
        perror(path);
        free(hdr);
        return 0;
    }

    uint8_t sz_le[8];
    uint64_t h64 = (uint64_t)hlen;
    for (int b = 0; b < 8; b++) sz_le[b] = (uint8_t)((h64 >> (b * 8)) & 0xFFu);

    int ok = (fwrite(sz_le, 1, 8, f) == 8) && (fwrite(hdr, 1, hlen, f) == hlen);
    for (size_t i = 0; ok && i < cnt; i++) {
        size_t bytes = exports[i].numel * exports[i].elem_bytes;
        if (bytes > 0 && fwrite(exports[i].data, 1, bytes, f) != bytes) ok = 0;
    }
    fclose(f);
    free(hdr);
    return ok;
}

static void extract_col_slice(const float *src, int rows, int total_cols,
                              int col_off, int slice_cols, float *dst) {
    for (int r = 0; r < rows; r++) {
        memcpy(dst + (size_t)r * slice_cols,
               src + (size_t)r * total_cols + col_off,
               (size_t)slice_cols * sizeof(float));
    }
}

static void insert_col_slice(float *dst, int rows, int total_cols,
                             int col_off, int slice_cols, const float *src) {
    for (int r = 0; r < rows; r++) {
        memcpy(dst + (size_t)r * total_cols + col_off,
               src + (size_t)r * slice_cols,
               (size_t)slice_cols * sizeof(float));
    }
}

static int merge_lora_slices_into_f32(TkmRuntime *rt, int nid, float *h_W, int K, int N,
                                      int lora_r, float lora_alpha, int num_slices, const int *slice_n) {
    if (!h_W || lora_r <= 0 || num_slices <= 0) return 1;
    float eff_scale = lora_alpha / (float)lora_r;
    tkm_st_read_lora_eff_scale(rt, nid, &eff_scale);
    int col_off = 0;
    for (int s = 0; s < num_slices; s++) {
        int Ns = slice_n[s];
        if (Ns <= 0 || col_off + Ns > N) { col_off += Ns; continue; }
        float *h_A = (float*)malloc((size_t)K * (size_t)lora_r * sizeof(float));
        float *h_B = (float*)malloc((size_t)lora_r * (size_t)Ns * sizeof(float));
        if (!h_A || !h_B || !tkm_st_read_lora_slice(rt, nid, s, h_A, h_B)) {
            free(h_A);
            free(h_B);
            return 0;
        }
        for (int k = 0; k < K; k++) {
            float *w_row = h_W + (size_t)k * (size_t)N + (size_t)col_off;
            const float *a_row = h_A + (size_t)k * (size_t)lora_r;
            for (int j = 0; j < lora_r; j++) {
                float a = a_row[j] * eff_scale;
                if (a == 0.0f) continue;
                const float *b_row = h_B + (size_t)j * (size_t)Ns;
                for (int c = 0; c < Ns; c++) w_row[c] += a * b_row[c];
            }
        }
        free(h_A);
        free(h_B);
        col_off += Ns;
    }
    return 1;
}

int tkm_save_safetensors_ex(TkmRuntime *rt, const char *path,
                            TkmQuantType export_quant, int group_size, int merge_lora) {
    if (!rt || !path) return 0;
    const TkmGraph *g = tkm_runtime_get_graph(rt);
    if (!g) return 0;

    int req_gs = group_size > 0 ? group_size : 128;
    ExportTensor *exports = NULL;
    size_t cnt = 0, cap = 0;
    char key[224];

    for (int nid = 1; nid < g->num_nodes; nid++) {
        int has_W = 0, has_bias = 0, has_w_vec = 0, has_beta = 0, is_aliased_W = 0;
        if (!tkm_st_node_has_params(rt, nid, &has_W, &has_bias, &has_w_vec, &has_beta, &is_aliased_W))
            continue;
        int quant_type = 0, rt_gs = 0, q_in = 0, q_out = 0;
        tkm_st_node_quant_info(rt, nid, &quant_type, &rt_gs, &q_in, &q_out);
        int lora_r = 0, num_slices_lora = 0, lora_slice_n[3] = {0, 0, 0}, l_in = 0;
        float lora_alpha = 0.0f;
        tkm_st_node_lora_info(rt, nid, &lora_r, &lora_alpha, &num_slices_lora, lora_slice_n, &l_in);
        int hw1_len = 0, hw2_len = 0;
        tkm_st_node_hook_w_info(rt, nid, &hw1_len, &hw2_len);

        if (!has_W && !has_bias && !has_w_vec && !has_beta && lora_r <= 0 && hw1_len <= 0 && hw2_len <= 0) continue;

        const TkmNode *n = &g->nodes[nid];
        int in_dim = 0, out_dim = 0;
        tkm_audit_get_node_dims(rt, nid, &in_dim, &out_dim);
        int C = n->C;

        int is_2d_proj = (n->op == OP_FC || n->op == OP_FC_TWIN_FUSED ||
                          n->op == OP_FC_QKV_FUSED);
        int is_emb = (n->op == OP_EMBEDDING);
        int q_K = is_emb ? out_dim : in_dim;
        int q_N = is_emb ? in_dim : out_dim;

        /* Determine target quantization for this node */
        int target_qt = quant_type;
        int target_gs = rt_gs > 0 ? rt_gs : req_gs;
        if (export_quant == TKM_QUANT_W4A16 && is_2d_proj && q_K > 0 && (q_K % 8 == 0) && (q_K % req_gs == 0)) {
            target_qt = TKM_QUANT_W4A16;
            target_gs = req_gs;
        } else if (export_quant == TKM_QUANT_W8A16 && is_2d_proj && q_K > 0 && (q_K % req_gs == 0)) {
            target_qt = TKM_QUANT_W8A16;
            target_gs = req_gs;
        }

        int need_f32_path = (merge_lora && lora_r > 0) || (target_qt != quant_type) ||
                            (target_qt != TKM_QUANT_NONE && target_gs != rt_gs);

        /* Fast native copy when runtime is already in the desired quantized format and no LoRA merge needed */
        int w_exported = 0;
        if (has_W && !is_aliased_W && !need_f32_path &&
            n->op != OP_MOE_FFN && n->op != OP_GATED_DELTANET &&
            (quant_type == TKM_QUANT_W4A16 || quant_type == TKM_QUANT_W8A16) &&
            in_dim > 0 && out_dim > 0) {
            const char *scopes[3];
            int widths[3], col_offs[3];
            int ns = is_emb ? 1 : gather_fc_slices(g, nid, q_N, scopes, widths, col_offs);
            if (is_emb) {
                scopes[0] = node_effective_scope(g, nid);
                widths[0] = q_N;
                col_offs[0] = 0;
            }
            if (quant_type == TKM_QUANT_W4A16) {
                int K8 = q_K / 8;
                int ng = q_K / rt_gs;
                uint32_t *h_q4 = (uint32_t*)malloc((size_t)q_N * (size_t)K8 * sizeof(uint32_t));
                uint16_t *h_sc = (uint16_t*)malloc((size_t)q_N * (size_t)ng * sizeof(uint16_t));
                uint8_t  *h_zp = (uint8_t*)malloc((size_t)q_N * (size_t)ng * sizeof(uint8_t));
                if (h_q4 && h_sc && h_zp && tkm_st_read_w4a16_node(rt, nid, h_q4, h_sc, h_zp)) {
                    for (int s = 0; s < ns; s++) {
                        int Ns = widths[s];
                        int off = col_offs[s];
                        int64_t sh_q[2] = { Ns, K8 };
                        int64_t sh_g[2] = { Ns, ng };
                        snprintf(key, sizeof(key), "%s.qweight", scopes[s]);
                        append_export_typed(&exports, &cnt, &cap, key, "I32", 4, 2, sh_q,
                                            h_q4 + (size_t)off * (size_t)K8, (size_t)Ns * (size_t)K8);
                        snprintf(key, sizeof(key), "%s.scales", scopes[s]);
                        append_export_typed(&exports, &cnt, &cap, key, "F16", 2, 2, sh_g,
                                            h_sc + (size_t)off * (size_t)ng, (size_t)Ns * (size_t)ng);
                        snprintf(key, sizeof(key), "%s.qzeros", scopes[s]);
                        append_export_typed(&exports, &cnt, &cap, key, "U8",  1, 2, sh_g,
                                            h_zp + (size_t)off * (size_t)ng, (size_t)Ns * (size_t)ng);
                    }
                    w_exported = 1;
                }
                free(h_q4); free(h_sc); free(h_zp);
            } else {
                int ng = q_K / rt_gs;
                int8_t   *h_q8 = (int8_t*)malloc((size_t)q_N * (size_t)q_K * sizeof(int8_t));
                uint16_t *h_sc = (uint16_t*)malloc((size_t)q_N * (size_t)ng * sizeof(uint16_t));
                if (h_q8 && h_sc && tkm_st_read_w8a16_node(rt, nid, h_q8, h_sc)) {
                    for (int s = 0; s < ns; s++) {
                        int Ns = widths[s];
                        int off = col_offs[s];
                        int64_t sh_q[2] = { Ns, q_K };
                        int64_t sh_g[2] = { Ns, ng };
                        snprintf(key, sizeof(key), "%s.qweight", scopes[s]);
                        append_export_typed(&exports, &cnt, &cap, key, "I8", 1, 2, sh_q,
                                            h_q8 + (size_t)off * (size_t)q_K, (size_t)Ns * (size_t)q_K);
                        snprintf(key, sizeof(key), "%s.scales", scopes[s]);
                        append_export_typed(&exports, &cnt, &cap, key, "F16", 2, 2, sh_g,
                                            h_sc + (size_t)off * (size_t)ng, (size_t)Ns * (size_t)ng);
                    }
                    w_exported = 1;
                }
                free(h_q8); free(h_sc);
            }
        }

        if (!merge_lora && lora_r > 0 && num_slices_lora > 0 && in_dim > 0) {
            const char *scopes[3];
            int widths[3], col_offs[3];
            int ns = gather_fc_slices(g, nid, out_dim, scopes, widths, col_offs);
            for (int s = 0; s < ns && s < num_slices_lora; s++) {
                int Ns = lora_slice_n[s];
                float *h_A = (float*)malloc((size_t)in_dim * (size_t)lora_r * sizeof(float));
                float *h_B = (float*)malloc((size_t)lora_r * (size_t)Ns * sizeof(float));
                if (tkm_st_read_lora_slice(rt, nid, s, h_A, h_B)) {
                    int64_t sh_a[2] = { in_dim, lora_r };
                    int64_t sh_b[2] = { lora_r, Ns };
                    snprintf(key, sizeof(key), "%s.lora_A.weight", scopes[s]);
                    append_export(&exports, &cnt, &cap, key, 2, sh_a, h_A, (size_t)in_dim * (size_t)lora_r);
                    snprintf(key, sizeof(key), "%s.lora_B.weight", scopes[s]);
                    append_export(&exports, &cnt, &cap, key, 2, sh_b, h_B, (size_t)lora_r * (size_t)Ns);
                }
                free(h_A);
                free(h_B);
            }
        }

        if (n->op == OP_MOE_FFN) {
            int E = 0, K_top = 0, D = 0, norm_topk = 0, mC = 0, mqt = 0, mgs = 0;
            if (tkm_st_node_moe_info(rt, nid, &E, &K_top, &D, &norm_topk, &mC, &mqt, &mgs) &&
                mqt == TKM_QUANT_NONE) {
                float *mr = (float*)malloc((size_t)mC * (size_t)E * sizeof(float));
                float *mg = (float*)malloc((size_t)E * (size_t)mC * (size_t)(2 * D) * sizeof(float));
                float *md = (float*)malloc((size_t)E * (size_t)D * (size_t)mC * sizeof(float));
                if (mr && mg && md && tkm_st_read_moe_fp32(rt, nid, mr, mg, md)) {
                    const char *sc = node_effective_scope(g, nid);
                    int64_t sh_r[2] = { mC, E };
                    snprintf(key, sizeof(key), "%s.router.weight", sc);
                    append_export(&exports, &cnt, &cap, key, 2, sh_r, mr, (size_t)mC * (size_t)E);
                    float *g_sl = (float*)malloc((size_t)mC * (size_t)D * sizeof(float));
                    float *u_sl = (float*)malloc((size_t)mC * (size_t)D * sizeof(float));
                    int64_t sh_gu[2] = { mC, D };
                    int64_t sh_dn[2] = { D, mC };
                    for (int e = 0; e < E && g_sl && u_sl; e++) {
                        const float *ge = mg + (size_t)e * (size_t)mC * (size_t)(2 * D);
                        for (int c = 0; c < mC; c++) {
                            memcpy(g_sl + (size_t)c * (size_t)D, ge + (size_t)c * (size_t)(2 * D), (size_t)D * sizeof(float));
                            memcpy(u_sl + (size_t)c * (size_t)D, ge + (size_t)c * (size_t)(2 * D) + (size_t)D, (size_t)D * sizeof(float));
                        }
                        snprintf(key, sizeof(key), "%s.experts.%d.gate.weight", sc, e);
                        append_export(&exports, &cnt, &cap, key, 2, sh_gu, g_sl, (size_t)mC * (size_t)D);
                        snprintf(key, sizeof(key), "%s.experts.%d.up.weight", sc, e);
                        append_export(&exports, &cnt, &cap, key, 2, sh_gu, u_sl, (size_t)mC * (size_t)D);
                        snprintf(key, sizeof(key), "%s.experts.%d.down.weight", sc, e);
                        append_export(&exports, &cnt, &cap, key, 2, sh_dn, md + (size_t)e * (size_t)D * (size_t)mC, (size_t)D * (size_t)mC);
                    }
                    free(g_sl);
                    free(u_sl);
                    int S = 0, has_sg = 0;
                    if (tkm_st_node_moe_shared_info(rt, nid, &S, &has_sg) && S > 0) {
                        float *sgu = (float*)malloc((size_t)mC * (size_t)(2 * S) * sizeof(float));
                        float *sdn = (float*)malloc((size_t)S * (size_t)mC * sizeof(float));
                        float *sgt = has_sg ? (float*)malloc((size_t)mC * sizeof(float)) : NULL;
                        float *sg_sl = (float*)malloc((size_t)mC * (size_t)S * sizeof(float));
                        float *su_sl = (float*)malloc((size_t)mC * (size_t)S * sizeof(float));
                        if (sgu && sdn && sg_sl && su_sl && (!has_sg || sgt) &&
                            tkm_st_read_moe_shared_fp32(rt, nid, sgu, sdn, sgt)) {
                            int64_t sh_sgu[2] = { mC, S }, sh_sdn[2] = { S, mC }, sh_sgt[2] = { mC, 1 };
                            for (int c = 0; c < mC; c++) {
                                memcpy(sg_sl + (size_t)c * (size_t)S, sgu + (size_t)c * (size_t)(2 * S), (size_t)S * sizeof(float));
                                memcpy(su_sl + (size_t)c * (size_t)S, sgu + (size_t)c * (size_t)(2 * S) + (size_t)S, (size_t)S * sizeof(float));
                            }
                            snprintf(key, sizeof(key), "%s.shared_expert.gate.weight", sc);
                            append_export(&exports, &cnt, &cap, key, 2, sh_sgu, sg_sl, (size_t)mC * (size_t)S);
                            snprintf(key, sizeof(key), "%s.shared_expert.up.weight", sc);
                            append_export(&exports, &cnt, &cap, key, 2, sh_sgu, su_sl, (size_t)mC * (size_t)S);
                            snprintf(key, sizeof(key), "%s.shared_expert.down.weight", sc);
                            append_export(&exports, &cnt, &cap, key, 2, sh_sdn, sdn, (size_t)S * (size_t)mC);
                            if (has_sg && sgt) {
                                snprintf(key, sizeof(key), "%s.shared_expert_gate.weight", sc);
                                append_export(&exports, &cnt, &cap, key, 2, sh_sgt, sgt, (size_t)mC);
                            }
                        }
                        free(sgu); free(sdn); free(sgt); free(sg_sl); free(su_sl);
                    }
                }
                free(mr); free(mg); free(md);
            }
            continue;
        }

        int bn = has_bias ? tkm_audit_get_node_bias_elems(rt, nid) : 0;
        int want_W     = (has_W && !is_aliased_W && !w_exported && in_dim > 0 && out_dim > 0);
        int want_bias  = (has_bias && bn > 0);
        int want_w_vec = (has_w_vec && C > 0);
        int want_beta  = (has_beta && C > 0);
        float *h_W     = want_W     ? (float*)malloc((size_t)in_dim * (size_t)out_dim * sizeof(float)) : NULL;
        float *h_bias  = want_bias  ? (float*)malloc((size_t)bn * sizeof(float)) : NULL;
        float *h_w_vec = want_w_vec ? (float*)malloc((size_t)C * sizeof(float)) : NULL;
        float *h_beta  = want_beta  ? (float*)malloc((size_t)C * sizeof(float)) : NULL;
        if ((want_W && !h_W) || (want_bias && !h_bias) || (want_w_vec && !h_w_vec) || (want_beta && !h_beta)) {
            free(h_W); free(h_bias); free(h_w_vec); free(h_beta);
            free_exports(exports, cnt);
            return 0;
        }

        if (h_W && quant_type == TKM_QUANT_W4A16) {
            tkm_audit_dequant_w4a16_to_f32(rt, nid, h_W);
            tkm_audit_read_node_weights(rt, nid, NULL, h_bias, h_w_vec, h_beta, 0);
        } else if (h_W && quant_type == TKM_QUANT_W8A16) {
            tkm_audit_dequant_w8a16_to_f32(rt, nid, h_W);
            tkm_audit_read_node_weights(rt, nid, NULL, h_bias, h_w_vec, h_beta, 0);
        } else {
            tkm_audit_read_node_weights(rt, nid, h_W, h_bias, h_w_vec, h_beta, 0);
        }

        if (h_W && merge_lora && lora_r > 0 && num_slices_lora > 0) {
            if (!merge_lora_slices_into_f32(rt, nid, h_W, in_dim, out_dim, lora_r, lora_alpha, num_slices_lora, lora_slice_n)) {
                free(h_W); free(h_bias); free(h_w_vec); free(h_beta);
                free_exports(exports, cnt);
                return 0;
            }
        }

        if (h_W && (is_2d_proj || is_emb) && (target_qt == TKM_QUANT_W4A16 || target_qt == TKM_QUANT_W8A16)) {
            const char *scopes[3];
            int widths[3], col_offs[3];
            int ns = is_emb ? 1 : gather_fc_slices(g, nid, q_N, scopes, widths, col_offs);
            if (is_emb) {
                scopes[0] = node_effective_scope(g, nid);
                widths[0] = q_N;
                col_offs[0] = 0;
            }
            if (target_qt == TKM_QUANT_W4A16) {
                int K8 = q_K / 8;
                int ng = q_K / target_gs;
                uint32_t *h_q4 = (uint32_t*)malloc((size_t)q_N * (size_t)K8 * sizeof(uint32_t));
                uint16_t *h_sc = (uint16_t*)malloc((size_t)q_N * (size_t)ng * sizeof(uint16_t));
                uint8_t  *h_zp = (uint8_t*)malloc((size_t)q_N * (size_t)ng * sizeof(uint8_t));
                if (h_q4 && h_sc && h_zp) {
                    if (is_emb) {
                        for (int n_idx = 0; n_idx < q_N; n_idx++) {
                            quantize_f32_row_w4a16(h_W + (size_t)n_idx * (size_t)q_K, q_K, target_gs,
                                                   h_q4 + (size_t)n_idx * (size_t)K8,
                                                   h_sc + (size_t)n_idx * (size_t)ng,
                                                   h_zp + (size_t)n_idx * (size_t)ng);
                        }
                    } else {
                        quantize_f32_kn_to_w4a16(h_W, q_K, q_N, target_gs, h_q4, h_sc, h_zp);
                    }
                    for (int s = 0; s < ns; s++) {
                        int Ns = widths[s], off = col_offs[s];
                        int64_t sh_q[2] = { Ns, K8 }, sh_g[2] = { Ns, ng };
                        snprintf(key, sizeof(key), "%s.qweight", scopes[s]);
                        append_export_typed(&exports, &cnt, &cap, key, "I32", 4, 2, sh_q,
                                            h_q4 + (size_t)off * (size_t)K8, (size_t)Ns * (size_t)K8);
                        snprintf(key, sizeof(key), "%s.scales", scopes[s]);
                        append_export_typed(&exports, &cnt, &cap, key, "F16", 2, 2, sh_g,
                                            h_sc + (size_t)off * (size_t)ng, (size_t)Ns * (size_t)ng);
                        snprintf(key, sizeof(key), "%s.qzeros", scopes[s]);
                        append_export_typed(&exports, &cnt, &cap, key, "U8",  1, 2, sh_g,
                                            h_zp + (size_t)off * (size_t)ng, (size_t)Ns * (size_t)ng);
                    }
                    w_exported = 1;
                }
                free(h_q4); free(h_sc); free(h_zp);
            } else {
                int ng = q_K / target_gs;
                int8_t   *h_q8 = (int8_t*)malloc((size_t)q_N * (size_t)q_K * sizeof(int8_t));
                uint16_t *h_sc = (uint16_t*)malloc((size_t)q_N * (size_t)ng * sizeof(uint16_t));
                if (h_q8 && h_sc) {
                    if (is_emb) {
                        for (int n_idx = 0; n_idx < q_N; n_idx++) {
                            quantize_f32_row_w8a16(h_W + (size_t)n_idx * (size_t)q_K, q_K, target_gs,
                                                   h_q8 + (size_t)n_idx * (size_t)q_K,
                                                   h_sc + (size_t)n_idx * (size_t)ng);
                        }
                    } else {
                        quantize_f32_kn_to_w8a16(h_W, q_K, q_N, target_gs, h_q8, h_sc);
                    }
                    for (int s = 0; s < ns; s++) {
                        int Ns = widths[s], off = col_offs[s];
                        int64_t sh_q[2] = { Ns, q_K }, sh_g[2] = { Ns, ng };
                        snprintf(key, sizeof(key), "%s.qweight", scopes[s]);
                        append_export_typed(&exports, &cnt, &cap, key, "I8", 1, 2, sh_q,
                                            h_q8 + (size_t)off * (size_t)q_K, (size_t)Ns * (size_t)q_K);
                        snprintf(key, sizeof(key), "%s.scales", scopes[s]);
                        append_export_typed(&exports, &cnt, &cap, key, "F16", 2, 2, sh_g,
                                            h_sc + (size_t)off * (size_t)ng, (size_t)Ns * (size_t)ng);
                    }
                    w_exported = 1;
                }
                free(h_q8); free(h_sc);
            }
        }

        if (h_W && !w_exported) {
            if (n->op == OP_FC_TWIN_FUSED && n->orig_fc_ids[0] >= 0 && n->orig_fc_ids[1] >= 0) {
                int half_c = out_dim / 2;
                float *slice = (float*)malloc((size_t)in_dim * half_c * sizeof(float));
                int64_t sh[2] = { in_dim, half_c };
                for (int s = 0; s < 2; s++) {
                    extract_col_slice(h_W, in_dim, out_dim, s * half_c, half_c, slice);
                    snprintf(key, sizeof(key), "%s.weight", node_effective_scope(g, n->orig_fc_ids[s]));
                    append_export(&exports, &cnt, &cap, key, 2, sh, slice, (size_t)in_dim * half_c);
                }
                free(slice);
            } else if (n->op == OP_FC_QKV_FUSED && n->orig_fc_ids[0] >= 0 && n->orig_fc_ids[1] >= 0 && n->orig_fc_ids[2] >= 0) {
                int widths[3] = { n->q_c, n->k_c, n->v_c };
                int col_off = 0;
                for (int s = 0; s < 3; s++) {
                    float *slice = (float*)malloc((size_t)in_dim * widths[s] * sizeof(float));
                    int64_t sh[2] = { in_dim, widths[s] };
                    extract_col_slice(h_W, in_dim, out_dim, col_off, widths[s], slice);
                    snprintf(key, sizeof(key), "%s.weight", node_effective_scope(g, n->orig_fc_ids[s]));
                    append_export(&exports, &cnt, &cap, key, 2, sh, slice, (size_t)in_dim * widths[s]);
                    free(slice);
                    col_off += widths[s];
                }
            } else if (n->op == OP_CONV) {
                int kh = n->k > 0 ? n->k : 3;
                int in_c = g->nodes[n->in0].C;
                int64_t sh[4] = { kh, kh, in_c, out_dim };
                snprintf(key, sizeof(key), "%s.weight", node_effective_scope(g, nid));
                append_export(&exports, &cnt, &cap, key, 4, sh, h_W, (size_t)in_dim * out_dim);
            } else if (n->op == OP_CONV1D) {
                int kw = n->k > 0 ? n->k : 3;
                int grp = n->conv_groups > 0 ? n->conv_groups : 1;
                int cin_g = g->nodes[n->in0].C / grp;
                int64_t sh[3] = { kw, cin_g, out_dim };
                snprintf(key, sizeof(key), "%s.weight", node_effective_scope(g, nid));
                append_export(&exports, &cnt, &cap, key, 3, sh, h_W, (size_t)in_dim * out_dim);
            } else {
                int64_t sh[2] = { in_dim, out_dim };
                snprintf(key, sizeof(key), "%s.weight", node_effective_scope(g, nid));
                append_export(&exports, &cnt, &cap, key, 2, sh, h_W, (size_t)in_dim * out_dim);
            }
        }

        if (h_bias) {
            if (n->op == OP_QKNORM && n->q_c > 0 && n->orig_fc_ids[0] >= 0) {
                int widths[3] = { n->q_c, n->k_c, n->v_c };
                int off = 0;
                for (int s = 0; s < 3; s++) {
                    int b_nid = n->orig_bias_ids[s] >= 0 ? n->orig_bias_ids[s] : n->orig_fc_ids[s];
                    int64_t sh[1] = { widths[s] };
                    snprintf(key, sizeof(key), "%s.bias", node_effective_scope(g, b_nid));
                    append_export(&exports, &cnt, &cap, key, 1, sh, h_bias + off, (size_t)widths[s]);
                    off += widths[s];
                }
            } else {
                int64_t sh[1] = { bn };
                snprintf(key, sizeof(key), "%s.bias", node_effective_scope(g, nid));
                append_export(&exports, &cnt, &cap, key, 1, sh, h_bias, (size_t)bn);
            }
        }

        if (h_w_vec) {
            if (n->op == OP_QKNORM && n->q_c > 0 && n->has_qknorm &&
                n->left_nodes[0] >= 0 && n->right_nodes[0] >= 0) {
                int64_t sh_q[1] = { n->q_c };
                int64_t sh_k[1] = { n->k_c };
                snprintf(key, sizeof(key), "%s.weight", node_effective_scope(g, n->left_nodes[0]));
                append_export(&exports, &cnt, &cap, key, 1, sh_q, h_w_vec, (size_t)n->q_c);
                snprintf(key, sizeof(key), "%s.weight", node_effective_scope(g, n->right_nodes[0]));
                append_export(&exports, &cnt, &cap, key, 1, sh_k, h_w_vec + n->q_c, (size_t)n->k_c);
            } else {
                int64_t sh[1] = { C };
                snprintf(key, sizeof(key), "%s.weight", node_effective_scope(g, nid));
                append_export(&exports, &cnt, &cap, key, 1, sh, h_w_vec, (size_t)C);
            }
        }

        if (h_beta) {
            int64_t sh[1] = { C };
            snprintf(key, sizeof(key), "%s.beta", node_effective_scope(g, nid));
            append_export(&exports, &cnt, &cap, key, 1, sh, h_beta, (size_t)C);
        }

        if (hw1_len > 0) {
            float *h_hw1 = (float*)malloc((size_t)hw1_len * sizeof(float));
            if (h_hw1 && tkm_st_read_hook_weights(rt, nid, h_hw1, NULL)) {
                int64_t sh[1] = { hw1_len };
                snprintf(key, sizeof(key), "%s.hook_w", node_effective_scope(g, nid));
                append_export(&exports, &cnt, &cap, key, 1, sh, h_hw1, (size_t)hw1_len);
            }
            free(h_hw1);
        }
        if (hw2_len > 0) {
            float *h_hw2 = (float*)malloc((size_t)hw2_len * sizeof(float));
            if (h_hw2 && tkm_st_read_hook_weights(rt, nid, NULL, h_hw2)) {
                int64_t sh[1] = { hw2_len };
                snprintf(key, sizeof(key), "%s.hook_w2", node_effective_scope(g, nid));
                append_export(&exports, &cnt, &cap, key, 1, sh, h_hw2, (size_t)hw2_len);
            }
            free(h_hw2);
        }

        free(h_W);
        free(h_bias);
        free(h_w_vec);
        free(h_beta);
    }

    int ok = write_export_safetensors(path, exports, cnt, "tokamak_v12_3");
    free_exports(exports, cnt);
    if (ok) {
        printf("  [TKM Safetensors] Exported %zu tensors to '%s'%s\n", cnt, path,
               merge_lora ? " (LoRA merged)" : "");
    }
    return ok;
}

int tkm_save_safetensors(TkmRuntime *rt, const char *path) {
    return tkm_save_safetensors_ex(rt, path, TKM_QUANT_NONE, 0, 0);
}

/* =========================================================================
   Memory-Mapped .safetensors Loader (Native / AutoAWQ / AutoGPTQ / On-the-Fly)
   ========================================================================= */
/* Returns 1 if loaded from this shard, 0 on format/OOM error, -1 if tensor not present in this shard */
static int load_w4a16_slice(TkmRuntime *rt, const TkmGraph *g, int nid, int is_emb,
                            const char *canon_scope, int col_off, int K, int Ns, int G,
                            const StTensorEntry *entries, size_t num_entries,
                            const uint8_t *data_base,
                            const TkmSafetensorMapEntry *custom_map, size_t num_map_entries,
                            size_t *loaded_count) {
    int K8 = K / 8;
    int ng = K / G;
    uint32_t sflags = TKM_ST_NONE;
    const StTensorEntry *ew = resolve_quant_subtensor(entries, num_entries, custom_map, num_map_entries, canon_scope, "qweight", &sflags);
    const StTensorEntry *es = resolve_quant_subtensor(entries, num_entries, custom_map, num_map_entries, canon_scope, "scales",  NULL);
    const StTensorEntry *ez = resolve_quant_subtensor(entries, num_entries, custom_map, num_map_entries, canon_scope, "qzeros",  NULL);
    const StTensorEntry *eg = resolve_quant_subtensor(entries, num_entries, custom_map, num_map_entries, canon_scope, "g_idx",   NULL);

    char wkey[224];
    uint32_t wflags = TKM_ST_NONE;
    int has_sl = 0, sl_r0 = 0, sl_r1 = 0;
    snprintf(wkey, sizeof(wkey), "%s.weight", canon_scope);
    const StTensorEntry *wf = ew ? NULL : resolve_tkm_tensor_slice(entries, num_entries, custom_map, num_map_entries,
                                                                   wkey, &wflags, &has_sl, &sl_r0, &sl_r1);
    if (!ew && !wf) return -1;

    int r_hd = infer_rope_head_dim(g, nid, Ns);
    uint32_t *q4_s = (uint32_t*)calloc((size_t)Ns * (size_t)K8, sizeof(uint32_t));
    uint16_t *sc_s = (uint16_t*)calloc((size_t)Ns * (size_t)ng, sizeof(uint16_t));
    uint8_t  *zp_s = (uint8_t*)calloc((size_t)Ns * (size_t)ng, sizeof(uint8_t));
    if (!q4_s || !sc_s || !zp_s) {
        free(q4_s); free(sc_s); free(zp_s);
        return 0;
    }

    int ok = 1;
    if (ew && es && ez && ew->dtype == ST_DTYPE_I32 && ew->ndims == 2 &&
        ez->ndims == 2 && es->ndims == 2 &&
        ew->shape[0] == Ns && ew->shape[1] == K8 &&
        ez->dtype == ST_DTYPE_U8 && ez->shape[0] == Ns && ez->shape[1] == ng &&
        es->shape[0] == Ns && es->shape[1] == ng) {
        /* 1. Native Tokamak W4A16 format */
        const uint8_t *qw_p = data_base + ew->data_begin;
        const uint8_t *qz_p = data_base + ez->data_begin;
        for (int n = 0; n < Ns; n++) {
            int col_tkm = is_emb ? n : st_map_out_col(n, Ns, r_hd, sflags);
            for (int k8 = 0; k8 < K8; k8++) {
                q4_s[(size_t)col_tkm * (size_t)K8 + (size_t)k8] = st_read_u32(qw_p + ((size_t)n * (size_t)K8 + (size_t)k8) * 4);
            }
            for (int gg = 0; gg < ng; gg++) {
                sc_s[(size_t)col_tkm * (size_t)ng + (size_t)gg] = st_read_scalar_f16_bits(es, data_base, (size_t)n * (size_t)ng + (size_t)gg);
                zp_s[(size_t)col_tkm * (size_t)ng + (size_t)gg] = qz_p[(size_t)n * (size_t)ng + (size_t)gg];
            }
        }
        *loaded_count += 3;
    } else if (!is_emb && ew && es && ez && (Ns % 8) == 0 && ew->dtype == ST_DTYPE_I32 && ew->ndims == 2 &&
               ez->dtype == ST_DTYPE_I32 && ez->ndims == 2 && es->ndims == 2 &&
               ew->shape[0] == K && ew->shape[1] == (Ns / 8) &&
               ez->shape[0] == ng && ez->shape[1] == (Ns / 8) &&
               es->shape[0] == ng && es->shape[1] == Ns) {
        /* 2. AutoAWQ WQLinear_GEMM format */
        static const int awq_order[8] = { 0, 2, 4, 6, 1, 3, 5, 7 };
        int n_pack = Ns / 8;
        const uint8_t *qw_p = data_base + ew->data_begin;
        const uint8_t *qz_p = data_base + ez->data_begin;
        for (int k8 = 0; k8 < K8; k8++) {
            for (int b8 = 0; b8 < 8; b8++) {
                int k = k8 * 8 + b8;
                const uint8_t *row_p = qw_p + (size_t)k * (size_t)n_pack * 4;
                for (int cp = 0; cp < n_pack; cp++) {
                    uint32_t w = st_read_u32(row_p + (size_t)cp * 4);
                    for (int b = 0; b < 8; b++) {
                        int col_hf  = cp * 8 + awq_order[b];
                        int col_tkm = st_map_out_col(col_hf, Ns, r_hd, sflags);
                        uint32_t nib = (w >> (4 * b)) & 0xFu;
                        q4_s[(size_t)col_tkm * (size_t)K8 + (size_t)k8] |= (nib << (4 * b8));
                    }
                }
            }
        }
        for (int gg = 0; gg < ng; gg++) {
            const uint8_t *zrow_p = qz_p + (size_t)gg * (size_t)n_pack * 4;
            for (int cp = 0; cp < n_pack; cp++) {
                uint32_t zw = st_read_u32(zrow_p + (size_t)cp * 4);
                for (int b = 0; b < 8; b++) {
                    int col_hf  = cp * 8 + awq_order[b];
                    int col_tkm = st_map_out_col(col_hf, Ns, r_hd, sflags);
                    zp_s[(size_t)col_tkm * (size_t)ng + (size_t)gg] = (uint8_t)((zw >> (4 * b)) & 0xFu);
                }
            }
            for (int col_hf = 0; col_hf < Ns; col_hf++) {
                int col_tkm = st_map_out_col(col_hf, Ns, r_hd, sflags);
                sc_s[(size_t)col_tkm * (size_t)ng + (size_t)gg] = st_read_scalar_f16_bits(es, data_base, (size_t)gg * (size_t)Ns + (size_t)col_hf);
            }
        }
        *loaded_count += 3;
    } else if (!is_emb && ew && es && ez && (Ns % 8) == 0 && ew->dtype == ST_DTYPE_I32 && ew->ndims == 2 &&
               ez->dtype == ST_DTYPE_I32 && ez->ndims == 2 && es->ndims == 2 &&
               ew->shape[0] == K8 && ew->shape[1] == Ns &&
               ez->shape[0] == ng && ez->shape[1] == (Ns / 8) &&
               es->shape[0] == ng && es->shape[1] == Ns) {
        /* 3. AutoGPTQ format (qzeros + 1, optional g_idx) */
        int sequential_gidx = 1;
        if (eg && eg->dtype == ST_DTYPE_I32 && eg->numel == (size_t)K) {
            const uint8_t *gp = data_base + eg->data_begin;
            for (int k = 0; k < K; k++) {
                if ((int)st_read_u32(gp + (size_t)k * 4) != (k / G)) {
                    sequential_gidx = 0;
                    break;
                }
            }
        }
        int n_pack = Ns / 8;
        const uint8_t *qw_p = data_base + ew->data_begin;
        const uint8_t *qz_p = data_base + ez->data_begin;
        if (sequential_gidx) {
            for (int k8 = 0; k8 < K8; k8++) {
                const uint8_t *wrow_p = qw_p + (size_t)k8 * (size_t)Ns * 4;
                for (int col_hf = 0; col_hf < Ns; col_hf++) {
                    int col_tkm = st_map_out_col(col_hf, Ns, r_hd, sflags);
                    q4_s[(size_t)col_tkm * (size_t)K8 + (size_t)k8] = st_read_u32(wrow_p + (size_t)col_hf * 4);
                }
            }
            for (int gg = 0; gg < ng; gg++) {
                const uint8_t *zrow_p = qz_p + (size_t)gg * (size_t)n_pack * 4;
                for (int cp = 0; cp < n_pack; cp++) {
                    uint32_t zw = st_read_u32(zrow_p + (size_t)cp * 4);
                    for (int b = 0; b < 8; b++) {
                        int col_hf  = cp * 8 + b;
                        int col_tkm = st_map_out_col(col_hf, Ns, r_hd, sflags);
                        zp_s[(size_t)col_tkm * (size_t)ng + (size_t)gg] = (uint8_t)(((zw >> (4 * b)) & 0xFu) + 1u);
                    }
                }
                for (int col_hf = 0; col_hf < Ns; col_hf++) {
                    int col_tkm = st_map_out_col(col_hf, Ns, r_hd, sflags);
                    sc_s[(size_t)col_tkm * (size_t)ng + (size_t)gg] = st_read_scalar_f16_bits(es, data_base, (size_t)gg * (size_t)Ns + (size_t)col_hf);
                }
            }
        } else {
            /* Non-sequential g_idx: dequantize to F32 [K, Ns] then re-quantize sequentially */
            float *w_tmp = (float*)calloc((size_t)K * (size_t)Ns, sizeof(float));
            uint8_t *z_unp = (uint8_t*)malloc((size_t)ng * (size_t)Ns);
            if (!w_tmp || !z_unp) {
                free(w_tmp); free(z_unp);
                free(q4_s); free(sc_s); free(zp_s);
                return 0;
            }
            for (int gg = 0; gg < ng; gg++) {
                const uint8_t *zrow_p = qz_p + (size_t)gg * (size_t)n_pack * 4;
                for (int cp = 0; cp < n_pack; cp++) {
                    uint32_t zw = st_read_u32(zrow_p + (size_t)cp * 4);
                    for (int b = 0; b < 8; b++) {
                        z_unp[(size_t)gg * (size_t)Ns + (size_t)(cp * 8 + b)] = (uint8_t)(((zw >> (4 * b)) & 0xFu) + 1u);
                    }
                }
            }
            const uint8_t *gp = data_base + eg->data_begin;
            for (int k8 = 0; k8 < K8; k8++) {
                const uint8_t *wrow_p = qw_p + (size_t)k8 * (size_t)Ns * 4;
                for (int col_hf = 0; col_hf < Ns; col_hf++) {
                    uint32_t w = st_read_u32(wrow_p + (size_t)col_hf * 4);
                    int col_tkm = st_map_out_col(col_hf, Ns, r_hd, sflags);
                    for (int b8 = 0; b8 < 8; b8++) {
                        int k = k8 * 8 + b8;
                        int gg = (int)st_read_u32(gp + (size_t)k * 4);
                        if (gg < 0 || gg >= ng) gg = k / G;
                        float s = st_read_scalar_f32(es, data_base, (size_t)gg * (size_t)Ns + (size_t)col_hf);
                        float z = (float)z_unp[(size_t)gg * (size_t)Ns + (size_t)col_hf];
                        w_tmp[(size_t)k * (size_t)Ns + (size_t)col_tkm] = ((float)((w >> (4 * b8)) & 0xFu) - z) * s;
                    }
                }
            }
            quantize_f32_kn_to_w4a16(w_tmp, K, Ns, G, q4_s, sc_s, zp_s);
            free(w_tmp);
            free(z_unp);
        }
        *loaded_count += 3;
    } else if (!ew && wf && (wf->dtype == ST_DTYPE_F32 || wf->dtype == ST_DTYPE_F16 || wf->dtype == ST_DTYPE_BF16)) {
        /* 4. On-the-fly FP32/FP16/BF16 -> W4A16 Streaming Quantization */
        int row_major_nk = (is_emb || (wflags & TKM_ST_TRANSPOSE_2D));
        if (row_major_nk && wf->ndims == 2 && wf->shape[1] == K &&
            (has_sl ? (sl_r0 >= 0 && sl_r1 - sl_r0 == Ns && sl_r1 <= wf->shape[0]) : (wf->shape[0] == Ns))) {
            float *row_k = (float*)malloc((size_t)K * sizeof(float));
            if (!row_k) {
                ok = 0;
            } else {
                int r_start = has_sl ? sl_r0 : 0;
                for (int n = 0; n < Ns; n++) {
                    decode_raw_slice_f32(wf, data_base, (size_t)(r_start + n) * (size_t)K, (size_t)K, row_k);
                    int n_dst = is_emb ? n : st_map_out_col(n, Ns, r_hd, wflags);
                    quantize_f32_row_w4a16(row_k, K, G,
                                           q4_s + (size_t)n_dst * (size_t)K8,
                                           sc_s + (size_t)n_dst * (size_t)ng,
                                           zp_s + (size_t)n_dst * (size_t)ng);
                }
                free(row_k);
                *loaded_count += 1;
            }
        } else if (!is_emb && !has_sl && wf->numel == (size_t)K * (size_t)Ns) {
            float *w_tmp = (float*)malloc((size_t)K * (size_t)Ns * sizeof(float));
            if (!w_tmp || !decode_tensor_to_f32(wf, data_base, K, Ns, 1, wflags, r_hd, w_tmp)) {
                ok = 0;
            } else {
                quantize_f32_kn_to_w4a16(w_tmp, K, Ns, G, q4_s, sc_s, zp_s);
                *loaded_count += 1;
            }
            free(w_tmp);
        } else {
            ok = 0;
        }
    } else {
        ok = 0;
    }

    if (ok) {
        if (!tkm_st_write_w4a16_slice(rt, nid, col_off, Ns, q4_s, sc_s, zp_s)) ok = 0;
    }
    free(q4_s);
    free(sc_s);
    free(zp_s);
    return ok;
}

static int load_w8a16_slice(TkmRuntime *rt, const TkmGraph *g, int nid, int is_emb,
                            const char *canon_scope, int col_off, int K, int Ns, int G,
                            const StTensorEntry *entries, size_t num_entries,
                            const uint8_t *data_base,
                            const TkmSafetensorMapEntry *custom_map, size_t num_map_entries,
                            size_t *loaded_count) {
    int ng = K / G;
    uint32_t sflags = TKM_ST_NONE;
    const StTensorEntry *ew = resolve_quant_subtensor(entries, num_entries, custom_map, num_map_entries, canon_scope, "qweight", &sflags);
    const StTensorEntry *es = resolve_quant_subtensor(entries, num_entries, custom_map, num_map_entries, canon_scope, "scales",  NULL);

    char wkey[224];
    uint32_t wflags = TKM_ST_NONE;
    int has_sl = 0, sl_r0 = 0, sl_r1 = 0;
    snprintf(wkey, sizeof(wkey), "%s.weight", canon_scope);
    const StTensorEntry *wf = ew ? NULL : resolve_tkm_tensor_slice(entries, num_entries, custom_map, num_map_entries,
                                                                   wkey, &wflags, &has_sl, &sl_r0, &sl_r1);
    if (!ew && !wf) return -1;

    int r_hd = infer_rope_head_dim(g, nid, Ns);
    int8_t   *q8_s = (int8_t*)calloc((size_t)Ns * (size_t)K, sizeof(int8_t));
    uint16_t *sc_s = (uint16_t*)calloc((size_t)Ns * (size_t)ng, sizeof(uint16_t));
    if (!q8_s || !sc_s) {
        free(q8_s); free(sc_s);
        return 0;
    }

    int ok = 1;
    if (ew && es && ew->dtype == ST_DTYPE_I8 && ew->ndims == 2 && es->ndims == 2 &&
        ew->shape[0] == Ns && ew->shape[1] == K && es->shape[0] == Ns && es->shape[1] == ng) {
        const int8_t *qw_p = (const int8_t*)(data_base + ew->data_begin);
        for (int n = 0; n < Ns; n++) {
            int col_tkm = is_emb ? n : st_map_out_col(n, Ns, r_hd, sflags);
            memcpy(q8_s + (size_t)col_tkm * (size_t)K, qw_p + (size_t)n * (size_t)K, (size_t)K);
            for (int gg = 0; gg < ng; gg++) {
                sc_s[(size_t)col_tkm * (size_t)ng + (size_t)gg] = st_read_scalar_f16_bits(es, data_base, (size_t)n * (size_t)ng + (size_t)gg);
            }
        }
        *loaded_count += 2;
    } else if (!ew && wf && (wf->dtype == ST_DTYPE_F32 || wf->dtype == ST_DTYPE_F16 || wf->dtype == ST_DTYPE_BF16)) {
        int row_major_nk = (is_emb || (wflags & TKM_ST_TRANSPOSE_2D));
        if (row_major_nk && wf->ndims == 2 && wf->shape[1] == K &&
            (has_sl ? (sl_r0 >= 0 && sl_r1 - sl_r0 == Ns && sl_r1 <= wf->shape[0]) : (wf->shape[0] == Ns))) {
            float *row_k = (float*)malloc((size_t)K * sizeof(float));
            if (!row_k) {
                ok = 0;
            } else {
                int r_start = has_sl ? sl_r0 : 0;
                for (int n = 0; n < Ns; n++) {
                    decode_raw_slice_f32(wf, data_base, (size_t)(r_start + n) * (size_t)K, (size_t)K, row_k);
                    int n_dst = is_emb ? n : st_map_out_col(n, Ns, r_hd, wflags);
                    quantize_f32_row_w8a16(row_k, K, G,
                                           q8_s + (size_t)n_dst * (size_t)K,
                                           sc_s + (size_t)n_dst * (size_t)ng);
                }
                free(row_k);
                *loaded_count += 1;
            }
        } else if (!is_emb && !has_sl && wf->numel == (size_t)K * (size_t)Ns) {
            float *w_tmp = (float*)malloc((size_t)K * (size_t)Ns * sizeof(float));
            if (!w_tmp || !decode_tensor_to_f32(wf, data_base, K, Ns, 1, wflags, r_hd, w_tmp)) {
                ok = 0;
            } else {
                quantize_f32_kn_to_w8a16(w_tmp, K, Ns, G, q8_s, sc_s);
                *loaded_count += 1;
            }
            free(w_tmp);
        } else {
            ok = 0;
        }
    } else {
        ok = 0;
    }

    if (ok) {
        if (!tkm_st_write_w8a16_slice(rt, nid, col_off, Ns, q8_s, sc_s)) ok = 0;
    }
    free(q8_s);
    free(sc_s);
    return ok;
}

typedef struct {
    char (*paths)[1024];
    int  count;
    int  cap;
} StShardSet;

static int st_shard_add_unique(StShardSet *ss, const char *full_path) {
    for (int i = 0; i < ss->count; i++) {
        if (!strcmp(ss->paths[i], full_path)) return 1;
    }
    if (ss->count >= ss->cap) {
        int ncap = (ss->cap == 0) ? 16 : (ss->cap * 2);
        char (*np)[1024] = (char(*)[1024])realloc(ss->paths, (size_t)ncap * 1024u);
        if (!np) return 0;
        ss->paths = np;
        ss->cap = ncap;
    }
    snprintf(ss->paths[ss->count++], 1024, "%s", full_path);
    return 1;
}

static void st_shard_free(StShardSet *ss) {
    free(ss->paths);
    memset(ss, 0, sizeof(*ss));
}

static int st_path_is_dir(const char *path) {
#ifdef _WIN32
    DWORD attr = GetFileAttributesA(path);
    return (attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY)) ? 1 : 0;
#else
    struct stat st;
    return (stat(path, &st) == 0 && S_ISDIR(st.st_mode)) ? 1 : 0;
#endif
}

static int st_file_exists(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fclose(f);
    return 1;
}

static int parse_index_json_shards(const char *idx_path, StShardSet *ss) {
    FILE *f = fopen(idx_path, "rb");
    if (!f) return 0;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return 0; }
    long fsz = ftell(f);
    if (fsz <= 2 || fsz > 64L * 1024L * 1024L) { fclose(f); return 0; }
    rewind(f);
    char *buf = (char*)malloc((size_t)fsz + 1);
    if (!buf) { fclose(f); return 0; }
    if (fread(buf, 1, (size_t)fsz, f) != (size_t)fsz) { free(buf); fclose(f); return 0; }
    buf[fsz] = '\0';
    fclose(f);

    char base_dir[512] = "";
    const char *sl = strrchr(idx_path, '/');
    const char *bs = strrchr(idx_path, '\\');
    const char *sep = (bs && (!sl || bs > sl)) ? bs : sl;
    if (sep) {
        size_t dlen = (size_t)(sep - idx_path);
        if (dlen >= sizeof(base_dir)) dlen = sizeof(base_dir) - 1;
        memcpy(base_dir, idx_path, dlen);
        base_dir[dlen] = '\0';
    }

    JsonCur cur = { buf, buf + fsz };
    j_skip_ws(&cur);
    if (cur.p >= cur.end || *cur.p != '{') { free(buf); return 0; }
    cur.p++;

    int found_wm = 0;
    j_skip_ws(&cur);
    while (cur.p < cur.end && *cur.p != '}') {
        char k[128];
        if (!j_parse_string(&cur, k, sizeof(k))) { free(buf); return 0; }
        j_skip_ws(&cur);
        if (cur.p >= cur.end || *cur.p != ':') { free(buf); return 0; }
        cur.p++;
        if (!strcmp(k, "weight_map")) {
            found_wm = 1;
            j_skip_ws(&cur);
            if (cur.p >= cur.end || *cur.p != '{') { free(buf); return 0; }
            cur.p++;
            j_skip_ws(&cur);
            if (cur.p < cur.end && *cur.p == '}') {
                cur.p++;
            } else {
                for (;;) {
                    char tname[256], fname[384];
                    if (!j_parse_string(&cur, tname, sizeof(tname))) { free(buf); return 0; }
                    j_skip_ws(&cur);
                    if (cur.p >= cur.end || *cur.p != ':') { free(buf); return 0; }
                    cur.p++;
                    if (!j_parse_string(&cur, fname, sizeof(fname))) { free(buf); return 0; }
                    if (!fname[0] || fname[0] == '/' || fname[0] == '\\' ||
                        (isalpha((unsigned char)fname[0]) && fname[1] == ':') ||
                        strstr(fname, "..") != NULL) {
                        free(buf);
                        return 0;
                    }
                    char joined[1024];
                    if (base_dir[0]) snprintf(joined, sizeof(joined), "%s/%s", base_dir, fname);
                    else             snprintf(joined, sizeof(joined), "%s", fname);
                    if (!st_shard_add_unique(ss, joined)) { free(buf); return 0; }
                    j_skip_ws(&cur);
                    if (cur.p >= cur.end) { free(buf); return 0; }
                    if (*cur.p == '}') { cur.p++; break; }
                    if (*cur.p != ',') { free(buf); return 0; }
                    cur.p++;
                }
            }
        } else {
            if (!j_skip_value(&cur, 1)) { free(buf); return 0; }
        }
        j_skip_ws(&cur);
        if (cur.p < cur.end && *cur.p == ',') { cur.p++; continue; }
        break;
    }
    free(buf);
    return (found_wm && ss->count > 0) ? 1 : 0;
}

static int resolve_safetensors_shards(const char *path, StShardSet *ss) {
    memset(ss, 0, sizeof(*ss));
    if (!path || !path[0]) return 0;
    if (st_path_is_dir(path)) {
        static const char * const cands[] = {
            "diffusion_pytorch_model.safetensors",
            "diffusion_pytorch_model.fp16.safetensors",
            "model.safetensors",
            "model.fp16.safetensors"
        };
        static const char * const idx_cands[] = {
            "diffusion_pytorch_model.safetensors.index.json",
            "diffusion_pytorch_model.fp16.safetensors.index.json",
            "model.safetensors.index.json",
            "model.fp16.safetensors.index.json"
        };
        char cand[1024];
        for (size_t i = 0; i < sizeof(cands) / sizeof(cands[0]); i++) {
            snprintf(cand, sizeof(cand), "%s/%s", path, cands[i]);
            if (st_file_exists(cand)) return st_shard_add_unique(ss, cand);
        }
        for (size_t i = 0; i < sizeof(idx_cands) / sizeof(idx_cands[0]); i++) {
            snprintf(cand, sizeof(cand), "%s/%s", path, idx_cands[i]);
            if (st_file_exists(cand)) return parse_index_json_shards(cand, ss);
        }
        return 0;
    }
    size_t plen = strlen(path);
    if ((plen >= 11 && !strcmp(path + plen - 11, ".index.json")) ||
        (plen >= 5 && !strcmp(path + plen - 5, ".json"))) {
        return parse_index_json_shards(path, ss);
    }
    return st_shard_add_unique(ss, path);
}

typedef struct {
    float  *h_W;
    float  *h_bias;
    float  *h_w_vec;
    float  *h_beta;
    uint8_t exp_W_mask, got_W_mask;
    uint8_t exp_bias_mask, got_bias_mask;
    uint8_t exp_wvec_mask, got_wvec_mask;
    uint8_t need_beta, got_beta;
    uint8_t quant_exp_mask, quant_got_mask;
    uint8_t lora_got_mask;
    uint8_t wrote_dense;
    uint8_t moe_got_router;
    uint8_t moe_got_shared;
    uint8_t moe_got_shared_gate;
    uint8_t moe_got_exp[256];
    int     in_dim, out_dim, C, bias_elems;
    int     quant_type, group_size, lora_r, num_slices_lora;
    int     lora_slice_n[3];
    int     hook_w1_len, hook_w2_len;
    uint8_t got_hook_w1, got_hook_w2;
} StNodeLoadState;

int tkm_load_safetensors(TkmRuntime *rt, const char *path,
                         const TkmSafetensorMapEntry *custom_map, size_t num_map_entries) {
    if (!rt || !path) return 0;
    const TkmGraph *g = tkm_runtime_get_graph(rt);
    if (!g) return 0;

    StShardSet shards;
    if (!resolve_safetensors_shards(path, &shards)) return 0;

    StNodeLoadState *nst = (StNodeLoadState*)calloc((size_t)(g->num_nodes > 0 ? g->num_nodes : 1), sizeof(StNodeLoadState));
    if (!nst) { st_shard_free(&shards); return 0; }

    for (int nid = 1; nid < g->num_nodes; nid++) {
        int has_W = 0, has_bias = 0, has_w_vec = 0, has_beta = 0, is_aliased_W = 0;
        if (!tkm_st_node_has_params(rt, nid, &has_W, &has_bias, &has_w_vec, &has_beta, &is_aliased_W))
            continue;
        StNodeLoadState *s = &nst[nid];
        int q_in = 0, q_out = 0, l_in = 0;
        float lora_alpha = 0.0f;
        tkm_st_node_quant_info(rt, nid, &s->quant_type, &s->group_size, &q_in, &q_out);
        tkm_st_node_lora_info(rt, nid, &s->lora_r, &lora_alpha, &s->num_slices_lora, s->lora_slice_n, &l_in);
        tkm_st_node_hook_w_info(rt, nid, &s->hook_w1_len, &s->hook_w2_len);
        if (!has_W && !has_bias && !has_w_vec && !has_beta && s->lora_r <= 0 &&
            s->hook_w1_len <= 0 && s->hook_w2_len <= 0) continue;

        tkm_audit_get_node_dims(rt, nid, &s->in_dim, &s->out_dim);
        const TkmNode *n = &g->nodes[nid];
        s->C = n->C;
        s->bias_elems = has_bias ? tkm_audit_get_node_bias_elems(rt, nid) : 0;

        if (has_W && !is_aliased_W && s->in_dim > 0 && s->out_dim > 0) {
            if (s->quant_type == TKM_QUANT_W4A16 || s->quant_type == TKM_QUANT_W8A16) {
                int ns = 1;
                if (n->op != OP_EMBEDDING) {
                    const char *sc[3]; int w3[3], o3[3];
                    ns = gather_fc_slices(g, nid, s->out_dim, sc, w3, o3);
                }
                s->quant_exp_mask = (uint8_t)((1u << ns) - 1u);
            } else {
                int ns = 1;
                if (n->op == OP_FC_TWIN_FUSED && n->orig_fc_ids[0] >= 0 && n->orig_fc_ids[1] >= 0) ns = 2;
                else if (n->op == OP_FC_QKV_FUSED && n->orig_fc_ids[0] >= 0 && n->orig_fc_ids[1] >= 0 && n->orig_fc_ids[2] >= 0) ns = 3;
                s->exp_W_mask = (uint8_t)((1u << ns) - 1u);
            }
        }
        if (has_bias && s->C > 0) {
            if (n->op == OP_QKNORM && n->q_c > 0 && n->orig_fc_ids[0] >= 0) {
                s->exp_bias_mask = 0x7u;
                for (int sl = 0; sl < 3; sl++) {
                    int fc_id = n->orig_fc_ids[sl];
                    if (fc_id >= 0 && g->nodes[fc_id].no_bias && n->orig_bias_ids[sl] < 0) {
                        s->got_bias_mask |= (uint8_t)(1u << sl);
                    }
                }
            } else {
                s->exp_bias_mask = 0x1u;
            }
        }
        if (has_w_vec && s->C > 0) {
            if (n->op == OP_QKNORM && n->q_c > 0 && n->has_qknorm &&
                n->left_nodes[0] >= 0 && n->right_nodes[0] >= 0) {
                s->exp_wvec_mask = 0x3u;
            } else {
                s->exp_wvec_mask = 0x1u;
            }
        }
        if (has_beta && s->C > 0) s->need_beta = 1;
    }

    int ok = 1;
    size_t loaded_count = 0;
    char key[224], alt_key[224];

    for (int sh = 0; sh < shards.count && ok; sh++) {
        TkmMappedFile mf;
        if (!tkm_mmap_open(shards.paths[sh], &mf)) { ok = 0; break; }

        StTensorEntry *entries = NULL;
        size_t num_entries = 0;
        const uint8_t *data_base = NULL;
        size_t data_len = 0;
        if (!parse_safetensors_header(mf.data, mf.size, &entries, &num_entries, &data_base, &data_len)) {
            tkm_mmap_close(&mf);
            ok = 0;
            break;
        }

        for (int nid = 1; ok && nid < g->num_nodes; nid++) {
            StNodeLoadState *st = &nst[nid];
            const TkmNode *n = &g->nodes[nid];
            int C = st->C;

            if (n->op == OP_MOE_FFN) {
                int E = 0, K_top = 0, D = 0, norm_topk = 0, mC = 0, mqt = 0, mgs = 0;
                if (tkm_st_node_moe_info(rt, nid, &E, &K_top, &D, &norm_topk, &mC, &mqt, &mgs)) {
                    const char *sc = node_effective_scope(g, nid);
                    if (!st->moe_got_router) {
                        uint32_t fl = TKM_ST_NONE; int hs = 0, r0 = 0, r1 = 0;
                        snprintf(key, sizeof(key), "%s.router.weight", sc);
                        const StTensorEntry *re = resolve_tkm_tensor_slice(entries, num_entries, custom_map, num_map_entries,
                                                                           key, &fl, &hs, &r0, &r1);
                        if (re && re->numel == (size_t)mC * (size_t)E) {
                            float *mr = (float*)malloc((size_t)mC * (size_t)E * sizeof(float));
                            if (!mr || !decode_tensor_to_f32_slice(re, data_base, mC, E, 1, fl, 0, hs, r0, r1, mr) ||
                                !tkm_st_write_moe_router(rt, nid, mr)) {
                                ok = 0;
                            } else {
                                st->moe_got_router = 1;
                                loaded_count++;
                            }
                            free(mr);
                        }
                    }
                    for (int e = 0; ok && e < E; e++) {
                        if (e < 256 && st->moe_got_exp[e]) continue;
                        uint32_t fg = 0, fu = 0, fd = 0;
                        int sg = 0, g0 = 0, g1 = 0, su = 0, u0 = 0, u1 = 0, sd = 0, d0 = 0, d1 = 0;
                        snprintf(key, sizeof(key), "%s.experts.%d.gate.weight", sc, e);
                        const StTensorEntry *ge = resolve_tkm_tensor_slice(entries, num_entries, custom_map, num_map_entries, key, &fg, &sg, &g0, &g1);
                        snprintf(key, sizeof(key), "%s.experts.%d.up.weight", sc, e);
                        const StTensorEntry *ue = resolve_tkm_tensor_slice(entries, num_entries, custom_map, num_map_entries, key, &fu, &su, &u0, &u1);
                        snprintf(key, sizeof(key), "%s.experts.%d.down.weight", sc, e);
                        const StTensorEntry *de = resolve_tkm_tensor_slice(entries, num_entries, custom_map, num_map_entries, key, &fd, &sd, &d0, &d1);
                        if (ge && ue && de) {
                            float *hg = (float*)malloc((size_t)mC * (size_t)D * sizeof(float));
                            float *hu = (float*)malloc((size_t)mC * (size_t)D * sizeof(float));
                            float *hgu = (float*)malloc((size_t)mC * (size_t)(2 * D) * sizeof(float));
                            float *hdn = (float*)malloc((size_t)D * (size_t)mC * sizeof(float));
                            if (hg && hu && hgu && hdn &&
                                decode_tensor_to_f32_slice(ge, data_base, mC, D, 1, fg, 0, sg, g0, g1, hg) &&
                                decode_tensor_to_f32_slice(ue, data_base, mC, D, 1, fu, 0, su, u0, u1, hu) &&
                                decode_tensor_to_f32_slice(de, data_base, D, mC, 1, fd, 0, sd, d0, d1, hdn)) {
                                for (int c = 0; c < mC; c++) {
                                    memcpy(hgu + (size_t)c * (size_t)(2 * D), hg + (size_t)c * (size_t)D, (size_t)D * sizeof(float));
                                    memcpy(hgu + (size_t)c * (size_t)(2 * D) + (size_t)D, hu + (size_t)c * (size_t)D, (size_t)D * sizeof(float));
                                }
                                if (mqt == TKM_QUANT_NONE) {
                                    if (tkm_st_write_moe_expert_fp32(rt, nid, e, hgu, hdn)) loaded_count += 3;
                                    else ok = 0;
                                } else if (mqt == TKM_QUANT_W4A16) {
                                    uint32_t *gq4 = (uint32_t*)malloc((size_t)(2 * D) * (size_t)(mC / 8) * sizeof(uint32_t));
                                    uint16_t *gsc = (uint16_t*)malloc((size_t)(2 * D) * (size_t)(mC / mgs) * sizeof(uint16_t));
                                    uint8_t  *gzp = (uint8_t*)malloc((size_t)(2 * D) * (size_t)(mC / mgs) * sizeof(uint8_t));
                                    uint32_t *dq4 = (uint32_t*)malloc((size_t)mC * (size_t)(D / 8) * sizeof(uint32_t));
                                    uint16_t *dsc = (uint16_t*)malloc((size_t)mC * (size_t)(D / mgs) * sizeof(uint16_t));
                                    uint8_t  *dzp = (uint8_t*)malloc((size_t)mC * (size_t)(D / mgs) * sizeof(uint8_t));
                                    if (gq4 && gsc && gzp && dq4 && dsc && dzp) {
                                        quantize_f32_kn_to_w4a16(hgu, mC, 2 * D, mgs, gq4, gsc, gzp);
                                        quantize_f32_kn_to_w4a16(hdn, D, mC, mgs, dq4, dsc, dzp);
                                        if (tkm_st_write_moe_expert_w4a16(rt, nid, e, gq4, gsc, gzp, dq4, dsc, dzp)) loaded_count += 3;
                                        else ok = 0;
                                    } else ok = 0;
                                    free(gq4); free(gsc); free(gzp); free(dq4); free(dsc); free(dzp);
                                } else if (mqt == TKM_QUANT_W8A16) {
                                    int8_t   *gq8 = (int8_t*)malloc((size_t)(2 * D) * (size_t)mC * sizeof(int8_t));
                                    uint16_t *gsc = (uint16_t*)malloc((size_t)(2 * D) * (size_t)(mC / mgs) * sizeof(uint16_t));
                                    int8_t   *dq8 = (int8_t*)malloc((size_t)mC * (size_t)D * sizeof(int8_t));
                                    uint16_t *dsc = (uint16_t*)malloc((size_t)mC * (size_t)(D / mgs) * sizeof(uint16_t));
                                    if (gq8 && gsc && dq8 && dsc) {
                                        quantize_f32_kn_to_w8a16(hgu, mC, 2 * D, mgs, gq8, gsc);
                                        quantize_f32_kn_to_w8a16(hdn, D, mC, mgs, dq8, dsc);
                                        if (tkm_st_write_moe_expert_w8a16(rt, nid, e, gq8, gsc, dq8, dsc)) loaded_count += 3;
                                        else ok = 0;
                                    } else ok = 0;
                                    free(gq8); free(gsc); free(dq8); free(dsc);
                                }
                                if (ok && e < 256) st->moe_got_exp[e] = 1;
                            } else ok = 0;
                            free(hg); free(hu); free(hgu); free(hdn);
                        }
                    }
                    int S = 0, has_sg = 0;
                    if (!tkm_st_node_moe_shared_info(rt, nid, &S, &has_sg) || S <= 0) {
                        st->moe_got_shared = 1;
                        st->moe_got_shared_gate = 1;
                    } else if (ok) {
                        if (!has_sg) st->moe_got_shared_gate = 1;
                        uint32_t fg = 0, fu = 0, fd = 0, fgt = 0;
                        int sg = 0, g0 = 0, g1 = 0, su = 0, u0 = 0, u1 = 0, sd = 0, d0 = 0, d1 = 0, sgt = 0, gt0 = 0, gt1 = 0;
                        const StTensorEntry *ge = NULL, *ue = NULL, *de = NULL, *gte = NULL;
                        if (!st->moe_got_shared) {
                            snprintf(key, sizeof(key), "%s.shared_expert.gate.weight", sc);
                            ge = resolve_tkm_tensor_slice(entries, num_entries, custom_map, num_map_entries, key, &fg, &sg, &g0, &g1);
                            snprintf(key, sizeof(key), "%s.shared_expert.up.weight", sc);
                            ue = resolve_tkm_tensor_slice(entries, num_entries, custom_map, num_map_entries, key, &fu, &su, &u0, &u1);
                            snprintf(key, sizeof(key), "%s.shared_expert.down.weight", sc);
                            de = resolve_tkm_tensor_slice(entries, num_entries, custom_map, num_map_entries, key, &fd, &sd, &d0, &d1);
                        }
                        if (has_sg && !st->moe_got_shared_gate) {
                            snprintf(key, sizeof(key), "%s.shared_expert_gate.weight", sc);
                            gte = resolve_tkm_tensor_slice(entries, num_entries, custom_map, num_map_entries, key, &fgt, &sgt, &gt0, &gt1);
                        }
                        float *hgt = NULL;
                        if (has_sg && gte && gte->numel == (size_t)mC) {
                            hgt = (float*)malloc((size_t)mC * sizeof(float));
                            if (hgt) {
                                decode_raw_slice_f32(gte, data_base, 0, (size_t)mC, hgt);
                                loaded_count++;
                            } else {
                                ok = 0;
                            }
                        }
                        if (ok && !st->moe_got_shared && ge && ue && de) {
                            float *hg = (float*)malloc((size_t)mC * (size_t)S * sizeof(float));
                            float *hu = (float*)malloc((size_t)mC * (size_t)S * sizeof(float));
                            float *hgu = (float*)malloc((size_t)mC * (size_t)(2 * S) * sizeof(float));
                            float *hdn = (float*)malloc((size_t)S * (size_t)mC * sizeof(float));
                            if (hg && hu && hgu && hdn &&
                                decode_tensor_to_f32_slice(ge, data_base, mC, S, 1, fg, 0, sg, g0, g1, hg) &&
                                decode_tensor_to_f32_slice(ue, data_base, mC, S, 1, fu, 0, su, u0, u1, hu) &&
                                decode_tensor_to_f32_slice(de, data_base, S, mC, 1, fd, 0, sd, d0, d1, hdn)) {
                                for (int c = 0; c < mC; c++) {
                                    memcpy(hgu + (size_t)c * (size_t)(2 * S), hg + (size_t)c * (size_t)S, (size_t)S * sizeof(float));
                                    memcpy(hgu + (size_t)c * (size_t)(2 * S) + (size_t)S, hu + (size_t)c * (size_t)S, (size_t)S * sizeof(float));
                                }
                                if (mqt == TKM_QUANT_NONE) {
                                    if (tkm_st_write_moe_shared_fp32(rt, nid, hgu, hdn, hgt)) loaded_count += 3;
                                    else ok = 0;
                                } else if (mqt == TKM_QUANT_W4A16) {
                                    uint32_t *gq4 = (uint32_t*)malloc((size_t)(2 * S) * (size_t)(mC / 8) * sizeof(uint32_t));
                                    uint16_t *gsc = (uint16_t*)malloc((size_t)(2 * S) * (size_t)(mC / mgs) * sizeof(uint16_t));
                                    uint8_t  *gzp = (uint8_t*)malloc((size_t)(2 * S) * (size_t)(mC / mgs) * sizeof(uint8_t));
                                    uint32_t *dq4 = (uint32_t*)malloc((size_t)mC * (size_t)(S / 8) * sizeof(uint32_t));
                                    uint16_t *dsc = (uint16_t*)malloc((size_t)mC * (size_t)(S / mgs) * sizeof(uint16_t));
                                    uint8_t  *dzp = (uint8_t*)malloc((size_t)mC * (size_t)(S / mgs) * sizeof(uint8_t));
                                    if (gq4 && gsc && gzp && dq4 && dsc && dzp) {
                                        quantize_f32_kn_to_w4a16(hgu, mC, 2 * S, mgs, gq4, gsc, gzp);
                                        quantize_f32_kn_to_w4a16(hdn, S, mC, mgs, dq4, dsc, dzp);
                                        if (tkm_st_write_moe_shared_w4a16(rt, nid, gq4, gsc, gzp, dq4, dsc, dzp, hgt)) loaded_count += 3;
                                        else ok = 0;
                                    } else ok = 0;
                                    free(gq4); free(gsc); free(gzp); free(dq4); free(dsc); free(dzp);
                                } else if (mqt == TKM_QUANT_W8A16) {
                                    int8_t   *gq8 = (int8_t*)malloc((size_t)(2 * S) * (size_t)mC * sizeof(int8_t));
                                    uint16_t *gsc = (uint16_t*)malloc((size_t)(2 * S) * (size_t)(mC / mgs) * sizeof(uint16_t));
                                    int8_t   *dq8 = (int8_t*)malloc((size_t)mC * (size_t)S * sizeof(int8_t));
                                    uint16_t *dsc = (uint16_t*)malloc((size_t)mC * (size_t)(S / mgs) * sizeof(uint16_t));
                                    if (gq8 && gsc && dq8 && dsc) {
                                        quantize_f32_kn_to_w8a16(hgu, mC, 2 * S, mgs, gq8, gsc);
                                        quantize_f32_kn_to_w8a16(hdn, S, mC, mgs, dq8, dsc);
                                        if (tkm_st_write_moe_shared_w8a16(rt, nid, gq8, gsc, dq8, dsc, hgt)) loaded_count += 3;
                                        else ok = 0;
                                    } else ok = 0;
                                    free(gq8); free(gsc); free(dq8); free(dsc);
                                }
                                if (ok) {
                                    st->moe_got_shared = 1;
                                    if (hgt) st->moe_got_shared_gate = 1;
                                }
                            } else ok = 0;
                            free(hg); free(hu); free(hgu); free(hdn);
                        } else if (ok && hgt) {
                            if (tkm_st_write_moe_shared_fp32(rt, nid, NULL, NULL, hgt)) st->moe_got_shared_gate = 1;
                            else ok = 0;
                        }
                        free(hgt);
                    }
                    if (ok && st->moe_got_router && st->moe_got_shared && st->moe_got_shared_gate) {
                        int all_exp = (E > 0 && E <= 256) ? 1 : 0;
                        for (int e = 0; e < E && e < 256; e++) {
                            if (!st->moe_got_exp[e]) { all_exp = 0; break; }
                        }
                        if (all_exp) {
                            st->got_W_mask     = st->exp_W_mask;
                            st->quant_got_mask = st->quant_exp_mask;
                            st->wrote_dense    = 1;
                        }
                    }
                }
                continue;
            }

            if (st->quant_got_mask != st->quant_exp_mask) {
                int is_emb = (n->op == OP_EMBEDDING);
                int q_K = is_emb ? st->out_dim : st->in_dim;
                int q_N = is_emb ? st->in_dim : st->out_dim;
                const char *scopes[3];
                int widths[3], col_offs[3];
                int ns = is_emb ? 1 : gather_fc_slices(g, nid, q_N, scopes, widths, col_offs);
                if (is_emb) { scopes[0] = node_effective_scope(g, nid); widths[0] = q_N; col_offs[0] = 0; }
                for (int sl = 0; ok && sl < ns; sl++) {
                    if (st->quant_got_mask & (1u << sl)) continue;
                    int res = (st->quant_type == TKM_QUANT_W4A16)
                        ? load_w4a16_slice(rt, g, nid, is_emb, scopes[sl], col_offs[sl], q_K, widths[sl], st->group_size,
                                           entries, num_entries, data_base, custom_map, num_map_entries, &loaded_count)
                        : load_w8a16_slice(rt, g, nid, is_emb, scopes[sl], col_offs[sl], q_K, widths[sl], st->group_size,
                                           entries, num_entries, data_base, custom_map, num_map_entries, &loaded_count);
                    if (res == 1)      st->quant_got_mask |= (uint8_t)(1u << sl);
                    else if (res == 0) ok = 0;
                }
            }

            if (ok && st->got_W_mask != st->exp_W_mask) {
                uint32_t flags = TKM_ST_NONE;
                int has_sl = 0, sl_r0 = 0, sl_r1 = 0;
                snprintf(key, sizeof(key), "%s.weight", node_effective_scope(g, nid));
                const StTensorEntry *direct = resolve_tkm_tensor_slice(entries, num_entries, custom_map, num_map_entries,
                                                                       key, &flags, &has_sl, &sl_r0, &sl_r1);
                int direct_matches = direct && (has_sl
                    ? ((flags & TKM_ST_TRANSPOSE_2D)
                        ? ((sl_r1 - sl_r0) == st->out_dim && direct->ndims == 2 && direct->shape[1] == st->in_dim)
                        : ((sl_r1 - sl_r0) == st->in_dim  && direct->ndims == 2 && direct->shape[1] == st->out_dim))
                    : (direct->numel == (size_t)st->in_dim * (size_t)st->out_dim ||
                       ((flags & TKM_ST_SUM_TEMPORAL_PAIR) && direct->ndims == 5 && direct->shape[2] == 2 &&
                        direct->numel == (size_t)st->in_dim * (size_t)st->out_dim * 2u)));
                if (direct_matches) {
                    if (!st->h_W) st->h_W = (float*)calloc((size_t)st->in_dim * (size_t)st->out_dim, sizeof(float));
                    int is_2d = (n->op != OP_CONV && n->op != OP_CONV1D);
                    int r_hd = infer_rope_head_dim(g, nid, st->out_dim);
                    if (!st->h_W || !decode_tensor_to_f32_slice(direct, data_base, st->in_dim, st->out_dim, is_2d,
                                                                flags, r_hd, has_sl, sl_r0, sl_r1, st->h_W)) {
                        ok = 0;
                    } else {
                        st->got_W_mask = st->exp_W_mask;
                        loaded_count++;
                    }
                } else if (n->op == OP_CROSS_ATTN) {
                    const char *sc = node_effective_scope(g, nid);
                    int C_ctx = n->ctx_dim > 0 ? n->ctx_dim : n->C;
                    int hd  = n->head_dim > 0 ? n->head_dim : 64;
                    int qh  = n->q_heads;
                    int kvh = n->kv_heads > 0 ? n->kv_heads : qh;
                    int Q_dim = qh * hd, KV_dim = kvh * hd;
                    const char *sub_w[4] = { "q_proj.weight", "k_proj.weight", "v_proj.weight", "out_proj.weight" };
                    int r_dims[4] = { n->C, C_ctx, C_ctx, Q_dim };
                    int c_dims[4] = { Q_dim, KV_dim, KV_dim, n->C };
                    size_t w_offs[4] = {
                        0,
                        (size_t)n->C * (size_t)Q_dim,
                        (size_t)n->C * (size_t)Q_dim + (size_t)C_ctx * (size_t)KV_dim,
                        (size_t)n->C * (size_t)Q_dim + 2u * (size_t)C_ctx * (size_t)KV_dim
                    };
                    if (st->exp_W_mask == 0x1u) st->exp_W_mask = 0xFu;
                    for (int p = 0; ok && p < 4; p++) {
                        if (st->got_W_mask & (1u << p)) continue;
                        uint32_t sfl = TKM_ST_NONE; int ssl = 0, sr0 = 0, sr1 = 0;
                        snprintf(key, sizeof(key), "%s.%s", sc, sub_w[p]);
                        const StTensorEntry *se = resolve_tkm_tensor_slice(entries, num_entries, custom_map, num_map_entries,
                                                                           key, &sfl, &ssl, &sr0, &sr1);
                        if (!se) continue;
                        if (!st->h_W) st->h_W = (float*)calloc((size_t)st->in_dim * (size_t)st->out_dim, sizeof(float));
                        if (!st->h_W || !decode_tensor_to_f32_slice(se, data_base, r_dims[p], c_dims[p], 1,
                                                                    sfl, 0, ssl, sr0, sr1, st->h_W + w_offs[p])) {
                            ok = 0;
                        } else {
                            st->got_W_mask |= (uint8_t)(1u << p);
                            loaded_count++;
                        }
                    }
                } else if (n->op == OP_FC_TWIN_FUSED && n->orig_fc_ids[0] >= 0 && n->orig_fc_ids[1] >= 0) {
                    int half_c = st->out_dim / 2;
                    for (int sl = 0; ok && sl < 2; sl++) {
                        if (st->got_W_mask & (1u << sl)) continue;
                        uint32_t sflags = TKM_ST_NONE;
                        int s_sl = 0, s_r0 = 0, s_r1 = 0;
                        snprintf(key, sizeof(key), "%s.weight", node_effective_scope(g, n->orig_fc_ids[sl]));
                        const StTensorEntry *se = resolve_tkm_tensor_slice(entries, num_entries, custom_map, num_map_entries,
                                                                           key, &sflags, &s_sl, &s_r0, &s_r1);
                        if (!se) continue;
                        if (!st->h_W) st->h_W = (float*)calloc((size_t)st->in_dim * (size_t)st->out_dim, sizeof(float));
                        float *slice = (float*)malloc((size_t)st->in_dim * (size_t)half_c * sizeof(float));
                        if (!st->h_W || !slice || !decode_tensor_to_f32_slice(se, data_base, st->in_dim, half_c, 1,
                                                                             sflags, half_c, s_sl, s_r0, s_r1, slice)) {
                            ok = 0;
                        } else {
                            insert_col_slice(st->h_W, st->in_dim, st->out_dim, sl * half_c, half_c, slice);
                            st->got_W_mask |= (uint8_t)(1u << sl);
                            loaded_count++;
                        }
                        free(slice);
                    }
                } else if (n->op == OP_FC_QKV_FUSED && n->orig_fc_ids[0] >= 0 && n->orig_fc_ids[1] >= 0 && n->orig_fc_ids[2] >= 0) {
                    int widths[3] = { n->q_c, n->k_c, n->v_c };
                    int col_offs[3] = { 0, n->q_c, n->q_c + n->k_c };
                    for (int sl = 0; ok && sl < 3; sl++) {
                        if (st->got_W_mask & (1u << sl)) continue;
                        uint32_t sflags = TKM_ST_NONE;
                        int s_sl = 0, s_r0 = 0, s_r1 = 0;
                        snprintf(key, sizeof(key), "%s.weight", node_effective_scope(g, n->orig_fc_ids[sl]));
                        const StTensorEntry *se = resolve_tkm_tensor_slice(entries, num_entries, custom_map, num_map_entries,
                                                                           key, &sflags, &s_sl, &s_r0, &s_r1);
                        if (!se) continue;
                        if (!st->h_W) st->h_W = (float*)calloc((size_t)st->in_dim * (size_t)st->out_dim, sizeof(float));
                        float *slice = (float*)malloc((size_t)st->in_dim * (size_t)widths[sl] * sizeof(float));
                        int r_hd = infer_rope_head_dim(g, nid, widths[sl]);
                        if (!st->h_W || !slice || !decode_tensor_to_f32_slice(se, data_base, st->in_dim, widths[sl], 1,
                                                                             sflags, r_hd, s_sl, s_r0, s_r1, slice)) {
                            ok = 0;
                        } else {
                            insert_col_slice(st->h_W, st->in_dim, st->out_dim, col_offs[sl], widths[sl], slice);
                            st->got_W_mask |= (uint8_t)(1u << sl);
                            loaded_count++;
                        }
                        free(slice);
                    }
                }
            }

            if (ok && st->got_bias_mask != st->exp_bias_mask) {
                uint32_t flags = TKM_ST_NONE;
                int b_sl = 0, b_r0 = 0, b_r1 = 0;
                snprintf(key, sizeof(key), "%s.bias", node_effective_scope(g, nid));
                const StTensorEntry *direct = resolve_tkm_tensor_slice(entries, num_entries, custom_map, num_map_entries,
                                                                       key, &flags, &b_sl, &b_r0, &b_r1);
                if (!direct && n->op == OP_BIAS && n->in0 >= 0) {
                    snprintf(alt_key, sizeof(alt_key), "%s.bias", node_effective_scope(g, n->in0));
                    direct = resolve_tkm_tensor_slice(entries, num_entries, custom_map, num_map_entries,
                                                      alt_key, &flags, &b_sl, &b_r0, &b_r1);
                }
                int bn = st->bias_elems > 0 ? st->bias_elems : C;
                if (direct && (b_sl ? ((b_r1 - b_r0) == bn) : (direct->numel == (size_t)bn))) {
                    if (!st->h_bias) st->h_bias = (float*)calloc((size_t)bn, sizeof(float));
                    int r_hd = infer_rope_head_dim(g, nid, bn);
                    if (!st->h_bias || !decode_tensor_to_f32_slice(direct, data_base, 1, bn, 0, flags, r_hd,
                                                                   b_sl, b_r0, b_r1, st->h_bias)) {
                        ok = 0;
                    } else {
                        st->got_bias_mask = st->exp_bias_mask;
                        loaded_count++;
                    }
                } else if (n->op == OP_CROSS_ATTN) {
                    const char *sc = node_effective_scope(g, nid);
                    int hd  = n->head_dim > 0 ? n->head_dim : 64;
                    int qh  = n->q_heads;
                    int kvh = n->kv_heads > 0 ? n->kv_heads : qh;
                    int Q_dim = qh * hd, KV_dim = kvh * hd;
                    const char *sub_b[4] = { "q_proj.bias", "k_proj.bias", "v_proj.bias", "out_proj.bias" };
                    int b_dims[4] = { Q_dim, KV_dim, KV_dim, n->C };
                    int b_offs[4] = { 0, Q_dim, Q_dim + KV_dim, Q_dim + 2 * KV_dim };
                    int any_found = 0;
                    for (int p = 0; ok && p < 4; p++) {
                        uint32_t sfl = TKM_ST_NONE;
                        snprintf(key, sizeof(key), "%s.%s", sc, sub_b[p]);
                        const StTensorEntry *se = resolve_tkm_tensor(entries, num_entries, custom_map, num_map_entries, key, &sfl);
                        if (!se) continue;
                        if (!st->h_bias) st->h_bias = (float*)calloc((size_t)bn, sizeof(float));
                        if (!st->h_bias || !decode_tensor_to_f32(se, data_base, 1, b_dims[p], 0, sfl, 0, st->h_bias + b_offs[p])) {
                            ok = 0;
                        } else {
                            any_found = 1;
                            loaded_count++;
                        }
                    }
                    if (any_found || st->got_W_mask == st->exp_W_mask) {
                        if (!st->h_bias) st->h_bias = (float*)calloc((size_t)bn, sizeof(float));
                        st->got_bias_mask = st->exp_bias_mask;
                    }
                } else if (n->op == OP_QKNORM && n->q_c > 0 && n->orig_fc_ids[0] >= 0) {
                    int widths[3] = { n->q_c, n->k_c, n->v_c };
                    int offs[3]   = { 0, n->q_c, n->q_c + n->k_c };
                    for (int sl = 0; ok && sl < 3; sl++) {
                        if (st->got_bias_mask & (1u << sl)) continue;
                        int fc_id = n->orig_fc_ids[sl];
                        uint32_t sflags = TKM_ST_NONE;
                        int b_sl = 0, b_r0 = 0, b_r1 = 0;
                        const StTensorEntry *se = NULL;
                        if (n->orig_bias_ids[sl] >= 0) {
                            snprintf(key, sizeof(key), "%s.bias", node_effective_scope(g, n->orig_bias_ids[sl]));
                            se = resolve_tkm_tensor_slice(entries, num_entries, custom_map, num_map_entries,
                                                          key, &sflags, &b_sl, &b_r0, &b_r1);
                        }
                        if (!se && fc_id >= 0) {
                            snprintf(alt_key, sizeof(alt_key), "%s.bias", node_effective_scope(g, fc_id));
                            se = resolve_tkm_tensor_slice(entries, num_entries, custom_map, num_map_entries,
                                                          alt_key, &sflags, &b_sl, &b_r0, &b_r1);
                        }
                        if (!se) continue;
                        if (!st->h_bias) st->h_bias = (float*)calloc((size_t)C, sizeof(float));
                        int r_hd = infer_rope_head_dim(g, nid, widths[sl]);
                        if (!st->h_bias || !decode_tensor_to_f32_slice(se, data_base, 1, widths[sl], 0, sflags, r_hd,
                                                                       b_sl, b_r0, b_r1, st->h_bias + offs[sl])) {
                            ok = 0;
                        } else {
                            st->got_bias_mask |= (uint8_t)(1u << sl);
                            loaded_count++;
                        }
                    }
                }
            }

            if (ok && st->got_wvec_mask != st->exp_wvec_mask) {
                uint32_t flags = TKM_ST_NONE;
                snprintf(key, sizeof(key), "%s.weight", node_effective_scope(g, nid));
                const StTensorEntry *direct = resolve_tkm_tensor(entries, num_entries, custom_map, num_map_entries, key, &flags);
                if (direct && (direct->numel == (size_t)C || (flags & TKM_ST_TILE_HEADS))) {
                    if (!st->h_w_vec) st->h_w_vec = (float*)calloc((size_t)C, sizeof(float));
                    int r_hd = infer_rope_head_dim(g, nid, C);
                    if (!st->h_w_vec || !decode_tensor_to_f32(direct, data_base, 1, C, 0, flags, r_hd, st->h_w_vec)) {
                        ok = 0;
                    } else {
                        st->got_wvec_mask = st->exp_wvec_mask;
                        loaded_count++;
                    }
                } else if (n->op == OP_QKNORM && n->q_c > 0 && n->has_qknorm &&
                           n->left_nodes[0] >= 0 && n->right_nodes[0] >= 0) {
                    int r_hd = n->head_dim > 0 ? n->head_dim : 64;
                    if (!(st->got_wvec_mask & 0x1u)) {
                        uint32_t fq = TKM_ST_NONE;
                        snprintf(key, sizeof(key), "%s.weight", node_effective_scope(g, n->left_nodes[0]));
                        const StTensorEntry *eq = resolve_tkm_tensor(entries, num_entries, custom_map, num_map_entries, key, &fq);
                        if (eq) {
                            if (!st->h_w_vec) {
                                st->h_w_vec = (float*)malloc((size_t)C * sizeof(float));
                                if (st->h_w_vec) for (int c = 0; c < C; c++) st->h_w_vec[c] = 1.0f;
                            }
                            if (!st->h_w_vec || !decode_tensor_to_f32(eq, data_base, 1, n->q_c, 0, fq, r_hd, st->h_w_vec)) {
                                ok = 0;
                            } else {
                                st->got_wvec_mask |= 0x1u;
                                loaded_count++;
                            }
                        }
                    }
                    if (ok && !(st->got_wvec_mask & 0x2u)) {
                        uint32_t fk = TKM_ST_NONE;
                        snprintf(alt_key, sizeof(alt_key), "%s.weight", node_effective_scope(g, n->right_nodes[0]));
                        const StTensorEntry *ek = resolve_tkm_tensor(entries, num_entries, custom_map, num_map_entries, alt_key, &fk);
                        if (ek) {
                            if (!st->h_w_vec) {
                                st->h_w_vec = (float*)malloc((size_t)C * sizeof(float));
                                if (st->h_w_vec) for (int c = 0; c < C; c++) st->h_w_vec[c] = 1.0f;
                            }
                            if (!st->h_w_vec || !decode_tensor_to_f32(ek, data_base, 1, n->k_c, 0, fk, r_hd, st->h_w_vec + n->q_c)) {
                                ok = 0;
                            } else {
                                st->got_wvec_mask |= 0x2u;
                                loaded_count++;
                            }
                        }
                    }
                }
            }

            if (ok && st->need_beta && !st->got_beta) {
                uint32_t flags = TKM_ST_NONE;
                snprintf(key, sizeof(key), "%s.beta", node_effective_scope(g, nid));
                const StTensorEntry *direct = resolve_tkm_tensor(entries, num_entries, custom_map, num_map_entries, key, &flags);
                if (!direct) {
                    snprintf(alt_key, sizeof(alt_key), "%s.bias", node_effective_scope(g, nid));
                    direct = resolve_tkm_tensor(entries, num_entries, custom_map, num_map_entries, alt_key, &flags);
                }
                if (direct) {
                    if (!st->h_beta) st->h_beta = (float*)calloc((size_t)C, sizeof(float));
                    if (!st->h_beta || !decode_tensor_to_f32(direct, data_base, 1, C, 0, flags, C, st->h_beta)) {
                        ok = 0;
                    } else {
                        st->got_beta = 1;
                        loaded_count++;
                    }
                }
            }

            if (ok && !st->wrote_dense &&
                (st->h_W || st->h_bias || st->h_w_vec || st->h_beta) &&
                st->got_W_mask == st->exp_W_mask &&
                st->got_bias_mask == st->exp_bias_mask &&
                st->got_wvec_mask == st->exp_wvec_mask &&
                st->got_beta == st->need_beta) {
                tkm_audit_write_node_weights(rt, nid, st->h_W, st->h_bias, st->h_w_vec, st->h_beta);
                free(st->h_W);     st->h_W = NULL;
                free(st->h_bias);  st->h_bias = NULL;
                free(st->h_w_vec); st->h_w_vec = NULL;
                free(st->h_beta);  st->h_beta = NULL;
                st->wrote_dense = 1;
            }

            if (ok && st->hook_w1_len > 0 && !st->got_hook_w1) {
                uint32_t flags = TKM_ST_NONE;
                snprintf(key, sizeof(key), "%s.hook_w", node_effective_scope(g, nid));
                const StTensorEntry *e = resolve_tkm_tensor(entries, num_entries, custom_map, num_map_entries, key, &flags);
                if (e) {
                    float *h_hw1 = (float*)malloc((size_t)st->hook_w1_len * sizeof(float));
                    if (!h_hw1 ||
                        !decode_tensor_to_f32(e, data_base, 1, st->hook_w1_len, 0, flags, st->hook_w1_len, h_hw1) ||
                        !tkm_st_write_hook_weights(rt, nid, h_hw1, NULL)) {
                        ok = 0;
                    } else {
                        st->got_hook_w1 = 1;
                        loaded_count++;
                    }
                    free(h_hw1);
                }
            }
            if (ok && st->hook_w2_len > 0 && !st->got_hook_w2) {
                uint32_t flags = TKM_ST_NONE;
                snprintf(key, sizeof(key), "%s.hook_w2", node_effective_scope(g, nid));
                const StTensorEntry *e = resolve_tkm_tensor(entries, num_entries, custom_map, num_map_entries, key, &flags);
                if (e) {
                    float *h_hw2 = (float*)malloc((size_t)st->hook_w2_len * sizeof(float));
                    if (!h_hw2 ||
                        !decode_tensor_to_f32(e, data_base, 1, st->hook_w2_len, 0, flags, st->hook_w2_len, h_hw2) ||
                        !tkm_st_write_hook_weights(rt, nid, NULL, h_hw2)) {
                        ok = 0;
                    } else {
                        st->got_hook_w2 = 1;
                        loaded_count++;
                    }
                    free(h_hw2);
                }
            }

            if (ok && st->lora_r > 0 && st->num_slices_lora > 0 && st->in_dim > 0) {
                const char *scopes[3];
                int widths[3], col_offs[3];
                int ns = gather_fc_slices(g, nid, st->out_dim, scopes, widths, col_offs);
                for (int sl = 0; ok && sl < ns && sl < st->num_slices_lora; sl++) {
                    if (st->lora_got_mask & (1u << sl)) continue;
                    int Ns = st->lora_slice_n[sl];
                    uint32_t fA = TKM_ST_NONE, fB = TKM_ST_NONE;
                    snprintf(key, sizeof(key), "%s.lora_A.weight", scopes[sl]);
                    const StTensorEntry *eA = resolve_tkm_tensor(entries, num_entries, custom_map, num_map_entries, key, &fA);
                    snprintf(alt_key, sizeof(alt_key), "%s.lora_B.weight", scopes[sl]);
                    const StTensorEntry *eB = resolve_tkm_tensor(entries, num_entries, custom_map, num_map_entries, alt_key, &fB);
                    if (eA && eB) {
                        float *h_A = (float*)malloc((size_t)st->in_dim * (size_t)st->lora_r * sizeof(float));
                        float *h_B = (float*)malloc((size_t)st->lora_r * (size_t)Ns * sizeof(float));
                        int r_hd = infer_rope_head_dim(g, nid, Ns);
                        if (!h_A || !h_B ||
                            !decode_tensor_to_f32(eA, data_base, st->in_dim, st->lora_r, 1, fA, st->lora_r, h_A) ||
                            !decode_tensor_to_f32(eB, data_base, st->lora_r, Ns, 1, fB, r_hd, h_B) ||
                            !tkm_st_write_lora_slice(rt, nid, sl, h_A, h_B)) {
                            ok = 0;
                        } else {
                            st->lora_got_mask |= (uint8_t)(1u << sl);
                            loaded_count += 2;
                        }
                        free(h_A);
                        free(h_B);
                    }
                }
            }
        }

        free(entries);
        tkm_mmap_close(&mf);
    }

    for (int nid = 1; nid < g->num_nodes; nid++) {
        StNodeLoadState *st = &nst[nid];
        if (ok) {
            if (st->quant_got_mask != st->quant_exp_mask ||
                st->got_W_mask != st->exp_W_mask ||
                st->got_bias_mask != st->exp_bias_mask ||
                st->got_wvec_mask != st->exp_wvec_mask ||
                st->got_beta != st->need_beta) {
                ok = 0;
            }
            if (ok && !st->wrote_dense && (st->h_bias != NULL)) {
                tkm_audit_write_node_weights(rt, nid, NULL, st->h_bias, NULL, NULL);
            }
        }
        free(st->h_W);
        free(st->h_bias);
        free(st->h_w_vec);
        free(st->h_beta);
    }
    free(nst);
    st_shard_free(&shards);

    if (ok) {
        printf("  [TKM Safetensors] Loaded %zu tensors from '%s'\n", loaded_count, path);
    }
    return ok;
}

/* =========================================================================
   PEFT-Compatible LoRA Adapter Exporter & Loader (v7.0.0)
   ========================================================================= */
int tkm_save_lora_safetensors(TkmRuntime *rt, const char *path,
                              const TkmSafetensorMapEntry *custom_map, size_t num_map_entries) {
    if (!rt || !path) return 0;
    const TkmGraph *g = tkm_runtime_get_graph(rt);
    if (!g) return 0;

    ExportTensor *exports = NULL;
    size_t cnt = 0, cap = 0;
    char keyA[224], keyB[224], prefix[192];

    for (int nid = 1; nid < g->num_nodes; nid++) {
        int lora_r = 0, num_slices = 0, slice_n[3] = {0, 0, 0}, in_dim = 0;
        float lora_alpha = 0.0f;
        if (!tkm_st_node_lora_info(rt, nid, &lora_r, &lora_alpha, &num_slices, slice_n, &in_dim))
            continue;
        if (lora_r <= 0 || num_slices <= 0 || in_dim <= 0) continue;

        int d_in = 0, out_dim = 0;
        tkm_audit_get_node_dims(rt, nid, &d_in, &out_dim);
        const char *scopes[3];
        int widths[3], col_offs[3];
        int ns = gather_fc_slices(g, nid, out_dim, scopes, widths, col_offs);

        for (int s = 0; s < ns && s < num_slices; s++) {
            int Ns = slice_n[s];
            float *h_A = (float*)malloc((size_t)in_dim * (size_t)lora_r * sizeof(float));
            float *h_B = (float*)malloc((size_t)lora_r * (size_t)Ns * sizeof(float));
            if (!h_A || !h_B || !tkm_st_read_lora_slice(rt, nid, s, h_A, h_B)) {
                free(h_A); free(h_B);
                free_exports(exports, cnt);
                return 0;
            }

            uint32_t sflags = TKM_ST_NONE;
            const char *hf_w = find_custom_hf_weight_name(custom_map, num_map_entries, scopes[s], &sflags);
            if (hf_w && strip_weight_suffix(hf_w, prefix, sizeof(prefix))) {
                snprintf(keyA, sizeof(keyA), "base_model.model.%s.lora_A.weight", prefix);
                snprintf(keyB, sizeof(keyB), "base_model.model.%s.lora_B.weight", prefix);
            } else {
                snprintf(keyA, sizeof(keyA), "%s.lora_A.weight", scopes[s]);
                snprintf(keyB, sizeof(keyB), "%s.lora_B.weight", scopes[s]);
            }

            if (sflags & TKM_ST_TRANSPOSE_2D) {
                float *a_t = (float*)malloc((size_t)lora_r * (size_t)in_dim * sizeof(float));
                for (int r = 0; r < in_dim; r++) {
                    for (int c = 0; c < lora_r; c++) {
                        a_t[(size_t)c * (size_t)in_dim + (size_t)r] = h_A[(size_t)r * (size_t)lora_r + (size_t)c];
                    }
                }
                int64_t shA[2] = { lora_r, in_dim };
                append_export(&exports, &cnt, &cap, keyA, 2, shA, a_t, (size_t)lora_r * (size_t)in_dim);
                free(a_t);
            } else {
                int64_t shA[2] = { in_dim, lora_r };
                append_export(&exports, &cnt, &cap, keyA, 2, shA, h_A, (size_t)in_dim * (size_t)lora_r);
            }

            if (sflags & TKM_ST_PERMUTE_ROPE_SPLIT_HALF) {
                int r_hd = infer_rope_head_dim(g, nid, Ns);
                if (r_hd >= 2 && (r_hd % 2 == 0) && (Ns % r_hd == 0)) {
                    int n_heads = Ns / r_hd;
                    int half_d  = r_hd / 2;
                    float *tmp = (float*)malloc((size_t)r_hd * sizeof(float));
                    for (int r = 0; r < lora_r; r++) {
                        float *row = h_B + (size_t)r * (size_t)Ns;
                        for (int h = 0; h < n_heads; h++) {
                            float *dh = row + (size_t)h * (size_t)r_hd;
                            memcpy(tmp, dh, (size_t)r_hd * sizeof(float));
                            for (int j = 0; j < half_d; j++) {
                                dh[j]          = tmp[2 * j];
                                dh[half_d + j] = tmp[2 * j + 1];
                            }
                        }
                    }
                    free(tmp);
                }
            }

            if (sflags & TKM_ST_TRANSPOSE_2D) {
                float *b_t = (float*)malloc((size_t)Ns * (size_t)lora_r * sizeof(float));
                for (int r = 0; r < lora_r; r++) {
                    for (int c = 0; c < Ns; c++) {
                        b_t[(size_t)c * (size_t)lora_r + (size_t)r] = h_B[(size_t)r * (size_t)Ns + (size_t)c];
                    }
                }
                int64_t shB[2] = { Ns, lora_r };
                append_export(&exports, &cnt, &cap, keyB, 2, shB, b_t, (size_t)Ns * (size_t)lora_r);
                free(b_t);
            } else {
                int64_t shB[2] = { lora_r, Ns };
                append_export(&exports, &cnt, &cap, keyB, 2, shB, h_B, (size_t)lora_r * (size_t)Ns);
            }

            free(h_A);
            free(h_B);
        }
    }

    int ok = write_export_safetensors(path, exports, cnt, "pt");
    free_exports(exports, cnt);
    if (ok) {
        printf("  [TKM LoRA] Exported %zu adapter tensors to '%s'\n", cnt, path);
    }
    return ok;
}

int tkm_load_lora_safetensors(TkmRuntime *rt, const char *path,
                              const TkmSafetensorMapEntry *custom_map, size_t num_map_entries) {
    if (!rt || !path) return 0;
    const TkmGraph *g = tkm_runtime_get_graph(rt);
    if (!g) return 0;

    TkmMappedFile mf;
    if (!tkm_mmap_open(path, &mf)) return 0;

    StTensorEntry *entries = NULL;
    size_t num_entries = 0;
    const uint8_t *data_base = NULL;
    size_t data_len = 0;
    if (!parse_safetensors_header(mf.data, mf.size, &entries, &num_entries, &data_base, &data_len)) {
        tkm_mmap_close(&mf);
        return 0;
    }

    int ok = 1;
    size_t loaded = 0;
    char keyA[224], keyB[224], prefix[192], peftA[256], peftB[256];

    for (int nid = 1; ok && nid < g->num_nodes; nid++) {
        int lora_r = 0, num_slices = 0, slice_n[3] = {0, 0, 0}, in_dim = 0;
        float lora_alpha = 0.0f;
        if (!tkm_st_node_lora_info(rt, nid, &lora_r, &lora_alpha, &num_slices, slice_n, &in_dim))
            continue;
        if (lora_r <= 0 || num_slices <= 0 || in_dim <= 0) continue;

        int d_in = 0, out_dim = 0;
        tkm_audit_get_node_dims(rt, nid, &d_in, &out_dim);
        const char *scopes[3];
        int widths[3], col_offs[3];
        int ns = gather_fc_slices(g, nid, out_dim, scopes, widths, col_offs);

        for (int s = 0; ok && s < ns && s < num_slices; s++) {
            int Ns = slice_n[s];
            uint32_t wflags = TKM_ST_NONE, fA = TKM_ST_NONE, fB = TKM_ST_NONE;
            const char *hf_w = find_custom_hf_weight_name(custom_map, num_map_entries, scopes[s], &wflags);

            snprintf(keyA, sizeof(keyA), "%s.lora_A.weight", scopes[s]);
            snprintf(keyB, sizeof(keyB), "%s.lora_B.weight", scopes[s]);
            const StTensorEntry *eA = resolve_tkm_tensor(entries, num_entries, custom_map, num_map_entries, keyA, &fA);
            const StTensorEntry *eB = resolve_tkm_tensor(entries, num_entries, custom_map, num_map_entries, keyB, &fB);
            if (!eA && hf_w && strip_weight_suffix(hf_w, prefix, sizeof(prefix))) {
                snprintf(peftA, sizeof(peftA), "base_model.model.%s.lora_A.weight", prefix);
                eA = find_st_entry_by_name(entries, num_entries, peftA);
                if (!eA) {
                    snprintf(peftA, sizeof(peftA), "%s.lora_A.weight", prefix);
                    eA = find_st_entry_by_name(entries, num_entries, peftA);
                }
                fA = wflags;
            }
            if (!eB && hf_w && strip_weight_suffix(hf_w, prefix, sizeof(prefix))) {
                snprintf(peftB, sizeof(peftB), "base_model.model.%s.lora_B.weight", prefix);
                eB = find_st_entry_by_name(entries, num_entries, peftB);
                if (!eB) {
                    snprintf(peftB, sizeof(peftB), "%s.lora_B.weight", prefix);
                    eB = find_st_entry_by_name(entries, num_entries, peftB);
                }
                fB = wflags;
            }

            if (!eA || !eB) {
                /* Adapter might omit target modules that had no LoRA weights trained: only fail if explicit map expected */
                continue;
            }

            float *h_A = (float*)malloc((size_t)in_dim * (size_t)lora_r * sizeof(float));
            float *h_B = (float*)malloc((size_t)lora_r * (size_t)Ns * sizeof(float));
            int r_hd = infer_rope_head_dim(g, nid, Ns);
            if (!h_A || !h_B ||
                !decode_tensor_to_f32(eA, data_base, in_dim, lora_r, 1, (fA & ~TKM_ST_PERMUTE_ROPE_SPLIT_HALF), lora_r, h_A) ||
                !decode_tensor_to_f32(eB, data_base, lora_r, Ns, 1, fB, r_hd, h_B) ||
                !tkm_st_write_lora_slice(rt, nid, s, h_A, h_B)) {
                ok = 0;
            } else {
                loaded += 2;
            }
            free(h_A);
            free(h_B);
        }
    }

    free(entries);
    tkm_mmap_close(&mf);
    if (ok && loaded == 0) ok = 0;
    if (ok) {
        printf("  [TKM LoRA] Loaded %zu adapter tensors from '%s'\n", loaded, path);
    }
    return ok;
}
