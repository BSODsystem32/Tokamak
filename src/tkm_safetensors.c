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

/* Internal runtime hooks exported by src/tkm_gpu.cu */
const TkmGraph *tkm_runtime_get_graph(const TkmRuntime *rt);
int tkm_audit_get_node_dims(const TkmRuntime *rt, int nid, int *in_dim, int *out_dim);
int tkm_audit_read_node_weights(TkmRuntime *rt, int nid, float *h_W, float *h_bias,
                                float *h_w_vec, float *h_beta, int from_fp16_w);
int tkm_audit_write_node_weights(TkmRuntime *rt, int nid, const float *h_W, const float *h_bias,
                                 const float *h_w_vec, const float *h_beta);
int tkm_st_node_has_params(const TkmRuntime *rt, int nid,
                           int *has_W, int *has_bias, int *has_w_vec, int *has_beta, int *is_aliased_W);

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
    ST_DTYPE_BF16    = 3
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
            if (out && cap > 0) out[len < cap ? len : cap - 1] = '\0';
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

static int decode_tensor_to_f32(const StTensorEntry *ent, const uint8_t *data_base,
                                int expected_rows, int expected_cols, int is_2d,
                                uint32_t flags, int rope_hd, float *dst) {
    if (!ent || ent->dtype == ST_DTYPE_UNKNOWN) return 0;
    size_t expected_numel = (size_t)expected_rows * (size_t)expected_cols;
    if (ent->numel != expected_numel) return 0;

    if (is_2d && ent->ndims == 2) {
        if (flags & TKM_ST_TRANSPOSE_2D) {
            if (ent->shape[0] != expected_cols || ent->shape[1] != expected_rows) return 0;
        } else {
            if (ent->shape[0] != expected_rows || ent->shape[1] != expected_cols) return 0;
        }
    }

    float *raw = (float*)malloc(expected_numel * sizeof(float));
    if (expected_numel > 0 && !raw) return 0;

    const uint8_t *src = data_base + (size_t)ent->data_begin;
    if (ent->dtype == ST_DTYPE_F32) {
        memcpy(raw, src, expected_numel * sizeof(float));
    } else if (ent->dtype == ST_DTYPE_F16) {
        for (size_t i = 0; i < expected_numel; i++) {
            uint16_t u = (uint16_t)src[2 * i] | ((uint16_t)src[2 * i + 1] << 8);
            raw[i] = fp16_bits_to_f32(u);
        }
    } else if (ent->dtype == ST_DTYPE_BF16) {
        for (size_t i = 0; i < expected_numel; i++) {
            uint16_t u = (uint16_t)src[2 * i] | ((uint16_t)src[2 * i + 1] << 8);
            raw[i] = bf16_bits_to_f32(u);
        }
    }

    if (is_2d && (flags & TKM_ST_TRANSPOSE_2D)) {
        /* raw is [expected_cols, expected_rows] -> dst is [expected_rows, expected_cols] */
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

    free(raw);
    return 1;
}

static const StTensorEntry *find_st_entry_by_name(const StTensorEntry *entries, size_t count, const char *name) {
    for (size_t i = 0; i < count; i++) {
        if (!strcmp(entries[i].name, name)) return &entries[i];
    }
    return NULL;
}

static const StTensorEntry *resolve_tkm_tensor(const StTensorEntry *entries, size_t count,
                                               const TkmSafetensorMapEntry *custom_map, size_t num_map,
                                               const char *canonical_name, uint32_t *out_flags) {
    if (out_flags) *out_flags = TKM_ST_NONE;
    if (custom_map && num_map > 0) {
        for (size_t m = 0; m < num_map; m++) {
            if (custom_map[m].target_param_name && custom_map[m].file_tensor_name &&
                !strcmp(custom_map[m].target_param_name, canonical_name)) {
                if (out_flags) *out_flags = custom_map[m].flags;
                return find_st_entry_by_name(entries, count, custom_map[m].file_tensor_name);
            }
        }
    }
    return find_st_entry_by_name(entries, count, canonical_name);
}

static const char *node_effective_scope(const TkmGraph *g, int nid) {
    if (nid >= 0 && nid < g->num_nodes && g->nodes[nid].scope_name[0])
        return g->nodes[nid].scope_name;
    if (nid >= 0 && nid < g->num_nodes)
        return g->nodes[nid].tag;
    return "param";
}

/* =========================================================================
   Lossless F32 .safetensors Exporter (tkm_save_safetensors)
   ========================================================================= */
typedef struct {
    char    name[192];
    int     ndims;
    int64_t shape[4];
    float  *data;
    size_t  numel;
    size_t  byte_begin;
    size_t  byte_end;
} ExportTensor;

static int append_export(ExportTensor **arr, size_t *cnt, size_t *cap,
                         const char *name, int ndims, const int64_t *shape, const float *src, size_t numel) {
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
    e->ndims = ndims;
    for (int d = 0; d < ndims; d++) e->shape[d] = shape[d];
    e->numel = numel;
    e->data = (float*)malloc((numel > 0 ? numel : 1) * sizeof(float));
    if (!e->data) return 0;
    if (numel > 0) memcpy(e->data, src, numel * sizeof(float));
    return 1;
}

static void free_exports(ExportTensor *arr, size_t cnt) {
    if (!arr) return;
    for (size_t i = 0; i < cnt; i++) free(arr[i].data);
    free(arr);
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

int tkm_save_safetensors(TkmRuntime *rt, const char *path) {
    if (!rt || !path) return 0;
    const TkmGraph *g = tkm_runtime_get_graph(rt);
    if (!g) return 0;

    ExportTensor *exports = NULL;
    size_t cnt = 0, cap = 0;
    char key[192];

    for (int nid = 1; nid < g->num_nodes; nid++) {
        int has_W = 0, has_bias = 0, has_w_vec = 0, has_beta = 0, is_aliased_W = 0;
        if (!tkm_st_node_has_params(rt, nid, &has_W, &has_bias, &has_w_vec, &has_beta, &is_aliased_W))
            continue;
        if (!has_W && !has_bias && !has_w_vec && !has_beta) continue;

        const TkmNode *n = &g->nodes[nid];
        int in_dim = 0, out_dim = 0;
        tkm_audit_get_node_dims(rt, nid, &in_dim, &out_dim);
        int C = n->C;

        float *h_W     = (has_W && !is_aliased_W && in_dim * out_dim > 0) ? (float*)malloc((size_t)in_dim * out_dim * sizeof(float)) : NULL;
        float *h_bias  = (has_bias  && C > 0) ? (float*)malloc((size_t)C * sizeof(float)) : NULL;
        float *h_w_vec = (has_w_vec && C > 0) ? (float*)malloc((size_t)C * sizeof(float)) : NULL;
        float *h_beta  = (has_beta  && C > 0) ? (float*)malloc((size_t)C * sizeof(float)) : NULL;

        tkm_audit_read_node_weights(rt, nid, h_W, h_bias, h_w_vec, h_beta, 0);

        if (h_W) {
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
                int64_t sh[1] = { C };
                snprintf(key, sizeof(key), "%s.bias", node_effective_scope(g, nid));
                append_export(&exports, &cnt, &cap, key, 1, sh, h_bias, (size_t)C);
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

        free(h_W);
        free(h_bias);
        free(h_w_vec);
        free(h_beta);
    }

    size_t cur_byte = 0;
    size_t hdr_cap = 1024 + cnt * 256;
    char *hdr = (char*)malloc(hdr_cap);
    if (!hdr) { free_exports(exports, cnt); return 0; }
    size_t hlen = (size_t)snprintf(hdr, hdr_cap, "{\"__metadata__\":{\"format\":\"tokamak_v6\"}");

    for (size_t i = 0; i < cnt; i++) {
        ExportTensor *e = &exports[i];
        e->byte_begin = cur_byte;
        e->byte_end   = cur_byte + e->numel * sizeof(float);
        cur_byte      = e->byte_end;

        char shape_buf[128];
        size_t slen = 0;
        shape_buf[slen++] = '[';
        for (int d = 0; d < e->ndims; d++) {
            slen += (size_t)snprintf(shape_buf + slen, sizeof(shape_buf) - slen,
                                     "%s%lld", d > 0 ? "," : "", (long long)e->shape[d]);
        }
        shape_buf[slen++] = ']';
        shape_buf[slen] = '\0';

        if (hlen + 512 > hdr_cap) {
            hdr_cap *= 2;
            char *nh = (char*)realloc(hdr, hdr_cap);
            if (!nh) { free(hdr); free_exports(exports, cnt); return 0; }
            hdr = nh;
        }
        hlen += (size_t)snprintf(hdr + hlen, hdr_cap - hlen,
                                 ",\"%s\":{\"dtype\":\"F32\",\"shape\":%s,\"data_offsets\":[%llu,%llu]}",
                                 e->name, shape_buf,
                                 (unsigned long long)e->byte_begin,
                                 (unsigned long long)e->byte_end);
    }
    hdr[hlen++] = '}';
    while ((hlen & 7u) != 0) hdr[hlen++] = ' ';

    FILE *f = fopen(path, "wb");
    if (!f) {
        perror(path);
        free(hdr);
        free_exports(exports, cnt);
        return 0;
    }

    uint8_t sz_le[8];
    uint64_t h64 = (uint64_t)hlen;
    for (int b = 0; b < 8; b++) sz_le[b] = (uint8_t)((h64 >> (b * 8)) & 0xFFu);

    int ok = (fwrite(sz_le, 1, 8, f) == 8) && (fwrite(hdr, 1, hlen, f) == hlen);
    for (size_t i = 0; ok && i < cnt; i++) {
        size_t bytes = exports[i].numel * sizeof(float);
        if (bytes > 0 && fwrite(exports[i].data, 1, bytes, f) != bytes) ok = 0;
    }
    fclose(f);
    free(hdr);
    free_exports(exports, cnt);
    if (ok) {
        printf("  [TKM Safetensors] Exported %zu tensors to '%s'\n", cnt, path);
    }
    return ok;
}

/* =========================================================================
   Memory-Mapped .safetensors Loader (tkm_load_safetensors)
   ========================================================================= */
int tkm_load_safetensors(TkmRuntime *rt, const char *path,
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
    size_t loaded_count = 0;
    char key[192], alt_key[192];

    for (int nid = 1; ok && nid < g->num_nodes; nid++) {
        int has_W = 0, has_bias = 0, has_w_vec = 0, has_beta = 0, is_aliased_W = 0;
        if (!tkm_st_node_has_params(rt, nid, &has_W, &has_bias, &has_w_vec, &has_beta, &is_aliased_W))
            continue;
        if (!has_W && !has_bias && !has_w_vec && !has_beta) continue;

        const TkmNode *n = &g->nodes[nid];
        int in_dim = 0, out_dim = 0;
        tkm_audit_get_node_dims(rt, nid, &in_dim, &out_dim);
        int C = n->C;

        float *h_W     = (has_W && !is_aliased_W && in_dim * out_dim > 0) ? (float*)calloc((size_t)in_dim * out_dim, sizeof(float)) : NULL;
        float *h_bias  = (has_bias  && C > 0) ? (float*)calloc((size_t)C, sizeof(float)) : NULL;
        float *h_w_vec = (has_w_vec && C > 0) ? (float*)calloc((size_t)C, sizeof(float)) : NULL;
        float *h_beta  = (has_beta  && C > 0) ? (float*)calloc((size_t)C, sizeof(float)) : NULL;

        if (h_W) {
            uint32_t flags = TKM_ST_NONE;
            snprintf(key, sizeof(key), "%s.weight", node_effective_scope(g, nid));
            const StTensorEntry *direct = resolve_tkm_tensor(entries, num_entries, custom_map, num_map_entries, key, &flags);
            if (direct && direct->numel == (size_t)in_dim * (size_t)out_dim) {
                int is_2d = (n->op != OP_CONV);
                int r_hd = infer_rope_head_dim(g, nid, out_dim);
                if (!decode_tensor_to_f32(direct, data_base, in_dim, out_dim, is_2d, flags, r_hd, h_W))
                    ok = 0;
                else
                    loaded_count++;
            } else if (n->op == OP_FC_TWIN_FUSED && n->orig_fc_ids[0] >= 0 && n->orig_fc_ids[1] >= 0) {
                int half_c = out_dim / 2;
                float *slice = (float*)malloc((size_t)in_dim * half_c * sizeof(float));
                for (int s = 0; ok && s < 2; s++) {
                    uint32_t sflags = TKM_ST_NONE;
                    snprintf(key, sizeof(key), "%s.weight", node_effective_scope(g, n->orig_fc_ids[s]));
                    const StTensorEntry *se = resolve_tkm_tensor(entries, num_entries, custom_map, num_map_entries, key, &sflags);
                    if (!se || !decode_tensor_to_f32(se, data_base, in_dim, half_c, 1, sflags, half_c, slice))
                        ok = 0;
                    else {
                        insert_col_slice(h_W, in_dim, out_dim, s * half_c, half_c, slice);
                        loaded_count++;
                    }
                }
                free(slice);
            } else if (n->op == OP_FC_QKV_FUSED && n->orig_fc_ids[0] >= 0 && n->orig_fc_ids[1] >= 0 && n->orig_fc_ids[2] >= 0) {
                int widths[3] = { n->q_c, n->k_c, n->v_c };
                int col_off = 0;
                for (int s = 0; ok && s < 3; s++) {
                    float *slice = (float*)malloc((size_t)in_dim * widths[s] * sizeof(float));
                    uint32_t sflags = TKM_ST_NONE;
                    snprintf(key, sizeof(key), "%s.weight", node_effective_scope(g, n->orig_fc_ids[s]));
                    const StTensorEntry *se = resolve_tkm_tensor(entries, num_entries, custom_map, num_map_entries, key, &sflags);
                    int r_hd = infer_rope_head_dim(g, nid, widths[s]);
                    if (!se || !decode_tensor_to_f32(se, data_base, in_dim, widths[s], 1, sflags, r_hd, slice))
                        ok = 0;
                    else {
                        insert_col_slice(h_W, in_dim, out_dim, col_off, widths[s], slice);
                        loaded_count++;
                    }
                    free(slice);
                    col_off += widths[s];
                }
            } else {
                ok = 0;
            }
        }

        if (ok && h_bias) {
            uint32_t flags = TKM_ST_NONE;
            snprintf(key, sizeof(key), "%s.bias", node_effective_scope(g, nid));
            const StTensorEntry *direct = resolve_tkm_tensor(entries, num_entries, custom_map, num_map_entries, key, &flags);
            if (!direct && n->op == OP_BIAS && n->in0 >= 0) {
                snprintf(alt_key, sizeof(alt_key), "%s.bias", node_effective_scope(g, n->in0));
                direct = resolve_tkm_tensor(entries, num_entries, custom_map, num_map_entries, alt_key, &flags);
            }
            if (direct && direct->numel == (size_t)C) {
                int r_hd = infer_rope_head_dim(g, nid, C);
                if (!decode_tensor_to_f32(direct, data_base, 1, C, 0, flags, r_hd, h_bias))
                    ok = 0;
                else
                    loaded_count++;
            } else if (n->op == OP_QKNORM && n->q_c > 0 && n->orig_fc_ids[0] >= 0) {
                int widths[3] = { n->q_c, n->k_c, n->v_c };
                int off = 0;
                for (int s = 0; ok && s < 3; s++) {
                    int fc_id = n->orig_fc_ids[s];
                    if (fc_id >= 0 && g->nodes[fc_id].no_bias && n->orig_bias_ids[s] < 0) {
                        memset(h_bias + off, 0, (size_t)widths[s] * sizeof(float));
                        off += widths[s];
                        continue;
                    }
                    uint32_t sflags = TKM_ST_NONE;
                    const StTensorEntry *se = NULL;
                    if (n->orig_bias_ids[s] >= 0) {
                        snprintf(key, sizeof(key), "%s.bias", node_effective_scope(g, n->orig_bias_ids[s]));
                        se = resolve_tkm_tensor(entries, num_entries, custom_map, num_map_entries, key, &sflags);
                    }
                    if (!se && fc_id >= 0) {
                        snprintf(alt_key, sizeof(alt_key), "%s.bias", node_effective_scope(g, fc_id));
                        se = resolve_tkm_tensor(entries, num_entries, custom_map, num_map_entries, alt_key, &sflags);
                    }
                    int r_hd = infer_rope_head_dim(g, nid, widths[s]);
                    if (!se || !decode_tensor_to_f32(se, data_base, 1, widths[s], 0, sflags, r_hd, h_bias + off))
                        ok = 0;
                    else
                        loaded_count++;
                    off += widths[s];
                }
            } else {
                ok = 0;
            }
        }

        if (ok && h_w_vec) {
            uint32_t flags = TKM_ST_NONE;
            snprintf(key, sizeof(key), "%s.weight", node_effective_scope(g, nid));
            const StTensorEntry *direct = resolve_tkm_tensor(entries, num_entries, custom_map, num_map_entries, key, &flags);
            if (direct && direct->numel == (size_t)C) {
                int r_hd = infer_rope_head_dim(g, nid, C);
                if (!decode_tensor_to_f32(direct, data_base, 1, C, 0, flags, r_hd, h_w_vec))
                    ok = 0;
                else
                    loaded_count++;
            } else if (n->op == OP_QKNORM && n->q_c > 0 && n->has_qknorm &&
                       n->left_nodes[0] >= 0 && n->right_nodes[0] >= 0) {
                for (int c = 0; c < C; c++) h_w_vec[c] = 1.0f;
                uint32_t fq = TKM_ST_NONE, fk = TKM_ST_NONE;
                snprintf(key, sizeof(key), "%s.weight", node_effective_scope(g, n->left_nodes[0]));
                const StTensorEntry *eq = resolve_tkm_tensor(entries, num_entries, custom_map, num_map_entries, key, &fq);
                snprintf(alt_key, sizeof(alt_key), "%s.weight", node_effective_scope(g, n->right_nodes[0]));
                const StTensorEntry *ek = resolve_tkm_tensor(entries, num_entries, custom_map, num_map_entries, alt_key, &fk);
                int r_hd = n->head_dim > 0 ? n->head_dim : 64;
                if (!eq || !ek ||
                    !decode_tensor_to_f32(eq, data_base, 1, n->q_c, 0, fq, r_hd, h_w_vec) ||
                    !decode_tensor_to_f32(ek, data_base, 1, n->k_c, 0, fk, r_hd, h_w_vec + n->q_c)) {
                    ok = 0;
                } else {
                    loaded_count += 2;
                }
            } else {
                ok = 0;
            }
        }

        if (ok && h_beta) {
            uint32_t flags = TKM_ST_NONE;
            snprintf(key, sizeof(key), "%s.beta", node_effective_scope(g, nid));
            const StTensorEntry *direct = resolve_tkm_tensor(entries, num_entries, custom_map, num_map_entries, key, &flags);
            if (!direct) {
                snprintf(alt_key, sizeof(alt_key), "%s.bias", node_effective_scope(g, nid));
                direct = resolve_tkm_tensor(entries, num_entries, custom_map, num_map_entries, alt_key, &flags);
            }
            if (!direct || !decode_tensor_to_f32(direct, data_base, 1, C, 0, flags, C, h_beta))
                ok = 0;
            else
                loaded_count++;
        }

        if (ok) {
            tkm_audit_write_node_weights(rt, nid, h_W, h_bias, h_w_vec, h_beta);
        }

        free(h_W);
        free(h_bias);
        free(h_w_vec);
        free(h_beta);
    }

    free(entries);
    tkm_mmap_close(&mf);
    if (ok) {
        printf("  [TKM Safetensors] Loaded %zu tensors from '%s'\n", loaded_count, path);
    }
    return ok;
}
