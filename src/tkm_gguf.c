// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/*
 * src/tkm_gguf.c -- Zero-Dependency Pure-C Single-File .gguf v2/v3 Loader
 *   1. Native OS File Mapping (CreateFileMappingA / MapViewOfFile on Win32, mmap on POSIX)
 *   2. Strict Bounds-Checked GGUF v2/v3 Metadata & Tensor Header Parser
 *   3. GGML Decoders (F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K)
 *   4. 0-ULP Lossless Fast-Path: Q4_0 -> W4A16(group=32) & Q8_0 -> W8A16(group=32)
 *   5. Full Support for Sliced Projections, QKV/Twin Fused, Embeddings & Sparse MoE (OP_MOE_FFN)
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
int tkm_audit_get_node_bias_elems(const TkmRuntime *rt, int nid);
int tkm_audit_read_node_weights(TkmRuntime *rt, int nid, float *h_W, float *h_bias,
                                float *h_w_vec, float *h_beta, int from_fp16_w);
int tkm_audit_write_node_weights(TkmRuntime *rt, int nid, const float *h_W, const float *h_bias,
                                 const float *h_w_vec, const float *h_beta);
int tkm_audit_dequant_w4a16_to_f32(TkmRuntime *rt, int nid, float *h_W_kn);
int tkm_audit_dequant_w8a16_to_f32(TkmRuntime *rt, int nid, float *h_W_kn);
int tkm_st_node_lora_info(const TkmRuntime *rt, int nid,
                          int *lora_r, float *lora_alpha, int *num_slices, int *slice_n, int *in_dim);
int tkm_st_read_lora_eff_scale(const TkmRuntime *rt, int nid, float *out_scale);
int tkm_st_read_lora_slice(TkmRuntime *rt, int nid, int slice_idx, float *h_A, float *h_B);
int tkm_st_node_has_params(const TkmRuntime *rt, int nid,
                           int *has_W, int *has_bias, int *has_w_vec, int *has_beta, int *is_aliased_W);
int tkm_st_node_quant_info(const TkmRuntime *rt, int nid,
                           int *quant_type, int *group_size, int *in_dim, int *out_dim);
int tkm_st_write_w4a16_slice(TkmRuntime *rt, int nid, int col_offset, int col_count,
                             const uint32_t *h_q4_slice, const uint16_t *h_scales_slice, const uint8_t *h_zeros_slice);
int tkm_st_write_w8a16_slice(TkmRuntime *rt, int nid, int col_offset, int col_count,
                             const int8_t *h_q8_slice, const uint16_t *h_scales_slice);
int tkm_st_node_moe_info(const TkmRuntime *rt, int nid,
                         int *experts, int *top_k, int *interm, int *norm_topk,
                         int *in_dim, int *quant_type, int *group_size);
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
} TkmGgufMap;

static int gguf_mmap_open(const char *path, TkmGgufMap *mf) {
    memset(mf, 0, sizeof(*mf));
    if (!path) return 0;
#ifdef _WIN32
    mf->hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (mf->hFile == INVALID_HANDLE_VALUE) return 0;
    LARGE_INTEGER li;
    if (!GetFileSizeEx(mf->hFile, &li) || li.QuadPart < 24) {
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
    if (fstat(mf->fd, &st) != 0 || st.st_size < 24) {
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

static void gguf_mmap_close(TkmGgufMap *mf) {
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
   GGUF Structures & Binary Reader
   ========================================================================= */
enum {
    GGUF_TYPE_UINT8   = 0,
    GGUF_TYPE_INT8    = 1,
    GGUF_TYPE_UINT16  = 2,
    GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4,
    GGUF_TYPE_INT32   = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8,
    GGUF_TYPE_ARRAY   = 9,
    GGUF_TYPE_UINT64  = 10,
    GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12
};

enum {
    GGML_TYPE_F32  = 0,
    GGML_TYPE_F16  = 1,
    GGML_TYPE_Q4_0 = 2,
    GGML_TYPE_Q4_1 = 3,
    GGML_TYPE_Q5_0 = 6,
    GGML_TYPE_Q8_0 = 8,
    GGML_TYPE_Q4_K = 12,
    GGML_TYPE_Q5_K = 13,
    GGML_TYPE_Q6_K = 14,
    GGML_TYPE_BF16 = 30
};

typedef struct {
    char     *key;
    uint32_t  type;
    uint32_t  arr_elem_type;
    size_t    arr_len;
    size_t    val_offset;
    uint64_t *arr_str_offs; /* Byte offset to uint64 length prefix for each string element */
} GgufKvEntry;

typedef struct {
    char    *name;
    int      ndims;
    int64_t  ne[4];
    int      ggml_type;
    uint64_t offset;
    size_t   numel;
    size_t   nbytes;
} GgufTensorEntry;

struct TkmGgufFile {
    TkmGgufMap       mf;
    uint32_t         version;
    uint64_t         alignment;
    uint64_t         data_offset;
    GgufKvEntry     *kvs;
    size_t           num_kvs;
    GgufTensorEntry *tensors;
    size_t           num_tensors;
};

static int rd_u8(const uint8_t *b, size_t sz, size_t *pos, uint8_t *out) {
    if (*pos + 1 > sz) return 0;
    *out = b[*pos];
    *pos += 1;
    return 1;
}
static int rd_u16(const uint8_t *b, size_t sz, size_t *pos, uint16_t *out) {
    if (*pos + 2 > sz) return 0;
    memcpy(out, b + *pos, 2);
    *pos += 2;
    return 1;
}
static int rd_u32(const uint8_t *b, size_t sz, size_t *pos, uint32_t *out) {
    if (*pos + 4 > sz) return 0;
    memcpy(out, b + *pos, 4);
    *pos += 4;
    return 1;
}
static int rd_u64(const uint8_t *b, size_t sz, size_t *pos, uint64_t *out) {
    if (*pos + 8 > sz) return 0;
    memcpy(out, b + *pos, 8);
    *pos += 8;
    return 1;
}
static int rd_str(const uint8_t *b, size_t sz, size_t *pos, const char **out_s, size_t *out_len) {
    uint64_t len = 0;
    if (!rd_u64(b, sz, pos, &len)) return 0;
    if (len > sz - *pos) return 0;
    *out_s = (const char*)(b + *pos);
    *out_len = (size_t)len;
    *pos += (size_t)len;
    return 1;
}

static size_t scalar_size(uint32_t t) {
    switch (t) {
        case GGUF_TYPE_UINT8:
        case GGUF_TYPE_INT8:
        case GGUF_TYPE_BOOL:    return 1;
        case GGUF_TYPE_UINT16:
        case GGUF_TYPE_INT16:   return 2;
        case GGUF_TYPE_UINT32:
        case GGUF_TYPE_INT32:
        case GGUF_TYPE_FLOAT32: return 4;
        case GGUF_TYPE_UINT64:
        case GGUF_TYPE_INT64:
        case GGUF_TYPE_FLOAT64: return 8;
        default: return 0;
    }
}

static int skip_gguf_val(const uint8_t *b, size_t sz, size_t *pos, uint32_t t,
                         uint32_t *out_arr_t, size_t *out_arr_len, uint64_t **out_str_offs) {
    if (t == GGUF_TYPE_STRING) {
        const char *s = NULL; size_t l = 0;
        return rd_str(b, sz, pos, &s, &l);
    }
    if (t == GGUF_TYPE_ARRAY) {
        uint32_t et = 0; uint64_t cnt = 0;
        if (!rd_u32(b, sz, pos, &et) || !rd_u64(b, sz, pos, &cnt)) return 0;
        if (cnt > (uint64_t)SIZE_MAX / 8u) return 0;
        if (out_arr_t) *out_arr_t = et;
        if (out_arr_len) *out_arr_len = (size_t)cnt;
        size_t ssz = scalar_size(et);
        if (ssz > 0) {
            if (cnt > (uint64_t)((sz - *pos) / ssz)) return 0;
            *pos += (size_t)cnt * ssz;
            return 1;
        }
        if (et == GGUF_TYPE_STRING) {
            uint64_t *offs = (cnt > 0 && out_str_offs) ? (uint64_t*)malloc((size_t)cnt * sizeof(uint64_t)) : NULL;
            if (cnt > 0 && out_str_offs && !offs) return 0;
            for (uint64_t i = 0; i < cnt; i++) {
                if (offs) offs[i] = (uint64_t)*pos;
                const char *s = NULL; size_t l = 0;
                if (!rd_str(b, sz, pos, &s, &l)) { free(offs); return 0; }
            }
            if (out_str_offs) *out_str_offs = offs;
            else free(offs);
            return 1;
        }
        return 0;
    }
    size_t ssz = scalar_size(t);
    if (ssz == 0 || *pos + ssz > sz) return 0;
    *pos += ssz;
    return 1;
}

static void ggml_type_block_info(int t, size_t *out_blk_elems, size_t *out_blk_bytes) {
    switch (t) {
        case GGML_TYPE_F32:  *out_blk_elems = 1;   *out_blk_bytes = 4;   return;
        case GGML_TYPE_F16:  *out_blk_elems = 1;   *out_blk_bytes = 2;   return;
        case GGML_TYPE_BF16: *out_blk_elems = 1;   *out_blk_bytes = 2;   return;
        case GGML_TYPE_Q4_0: *out_blk_elems = 32;  *out_blk_bytes = 18;  return;
        case GGML_TYPE_Q4_1: *out_blk_elems = 32;  *out_blk_bytes = 20;  return;
        case GGML_TYPE_Q5_0: *out_blk_elems = 32;  *out_blk_bytes = 22;  return;
        case GGML_TYPE_Q8_0: *out_blk_elems = 32;  *out_blk_bytes = 34;  return;
        case GGML_TYPE_Q4_K: *out_blk_elems = 256; *out_blk_bytes = 144; return;
        case GGML_TYPE_Q5_K: *out_blk_elems = 256; *out_blk_bytes = 176; return;
        case GGML_TYPE_Q6_K: *out_blk_elems = 256; *out_blk_bytes = 210; return;
        default:             *out_blk_elems = 0;   *out_blk_bytes = 0;   return;
    }
}

static const GgufKvEntry *find_kv(const TkmGgufFile *gf, const char *key) {
    if (!gf || !key) return NULL;
    for (size_t i = 0; i < gf->num_kvs; i++) {
        if (gf->kvs[i].key && strcmp(gf->kvs[i].key, key) == 0) return &gf->kvs[i];
    }
    return NULL;
}

static const GgufTensorEntry *find_tensor(const TkmGgufFile *gf, const char *name) {
    if (!gf || !name) return NULL;
    for (size_t i = 0; i < gf->num_tensors; i++) {
        if (gf->tensors[i].name && strcmp(gf->tensors[i].name, name) == 0) return &gf->tensors[i];
    }
    return NULL;
}

TkmGgufFile *tkm_gguf_open(const char *gguf_path) {
    TkmGgufFile *gf = (TkmGgufFile*)calloc(1, sizeof(TkmGgufFile));
    if (!gf) return NULL;
    if (!gguf_mmap_open(gguf_path, &gf->mf)) {
        free(gf);
        return NULL;
    }
    const uint8_t *b = gf->mf.data;
    size_t sz = gf->mf.size;
    size_t pos = 0;

    if (sz < 24 || memcmp(b, "GGUF", 4) != 0) {
        tkm_gguf_close(gf);
        return NULL;
    }
    pos = 4;
    uint32_t ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd_u32(b, sz, &pos, &ver)) { tkm_gguf_close(gf); return NULL; }
    if (ver == 2 || ver == 3) {
        if (!rd_u64(b, sz, &pos, &n_tensors) || !rd_u64(b, sz, &pos, &n_kv)) {
            tkm_gguf_close(gf);
            return NULL;
        }
    } else {
        tkm_gguf_close(gf);
        return NULL;
    }
    if (n_kv > 1000000ULL || n_tensors > 1000000ULL) {
        tkm_gguf_close(gf);
        return NULL;
    }
    gf->version = ver;
    gf->alignment = 32;
    gf->num_kvs = (size_t)n_kv;
    gf->num_tensors = (size_t)n_tensors;

    if (gf->num_kvs > 0) {
        gf->kvs = (GgufKvEntry*)calloc(gf->num_kvs, sizeof(GgufKvEntry));
        if (!gf->kvs) { tkm_gguf_close(gf); return NULL; }
    }
    for (size_t i = 0; i < gf->num_kvs; i++) {
        const char *ks = NULL; size_t kl = 0;
        uint32_t vt = 0;
        if (!rd_str(b, sz, &pos, &ks, &kl) || !rd_u32(b, sz, &pos, &vt)) {
            tkm_gguf_close(gf);
            return NULL;
        }
        gf->kvs[i].key = (char*)malloc(kl + 1);
        if (!gf->kvs[i].key) { tkm_gguf_close(gf); return NULL; }
        memcpy(gf->kvs[i].key, ks, kl);
        gf->kvs[i].key[kl] = '\0';
        gf->kvs[i].type = vt;
        gf->kvs[i].val_offset = pos;
        if (!skip_gguf_val(b, sz, &pos, vt,
                           &gf->kvs[i].arr_elem_type, &gf->kvs[i].arr_len, &gf->kvs[i].arr_str_offs)) {
            tkm_gguf_close(gf);
            return NULL;
        }
        if (strcmp(gf->kvs[i].key, "general.alignment") == 0) {
            int64_t al = 32;
            if (tkm_gguf_get_i64(gf, "general.alignment", &al) && al > 0 && (al & (al - 1)) == 0) {
                gf->alignment = (uint64_t)al;
            }
        }
    }

    if (gf->num_tensors > 0) {
        gf->tensors = (GgufTensorEntry*)calloc(gf->num_tensors, sizeof(GgufTensorEntry));
        if (!gf->tensors) { tkm_gguf_close(gf); return NULL; }
    }
    for (size_t i = 0; i < gf->num_tensors; i++) {
        const char *ts = NULL; size_t tl = 0;
        uint32_t nd = 0, gt = 0;
        uint64_t off = 0;
        if (!rd_str(b, sz, &pos, &ts, &tl) || !rd_u32(b, sz, &pos, &nd) || nd == 0 || nd > 4) {
            tkm_gguf_close(gf);
            return NULL;
        }
        GgufTensorEntry *te = &gf->tensors[i];
        te->name = (char*)malloc(tl + 1);
        if (!te->name) { tkm_gguf_close(gf); return NULL; }
        memcpy(te->name, ts, tl);
        te->name[tl] = '\0';
        te->ndims = (int)nd;
        te->numel = 1;
        for (int d = 0; d < 4; d++) te->ne[d] = 1;
        for (int d = 0; d < (int)nd; d++) {
            uint64_t dim = 0;
            if (!rd_u64(b, sz, &pos, &dim) || dim == 0 || dim > (uint64_t)INT64_MAX) {
                tkm_gguf_close(gf);
                return NULL;
            }
            te->ne[d] = (int64_t)dim;
            if (te->numel > SIZE_MAX / (size_t)dim) { tkm_gguf_close(gf); return NULL; }
            te->numel *= (size_t)dim;
        }
        if (!rd_u32(b, sz, &pos, &gt) || !rd_u64(b, sz, &pos, &off)) {
            tkm_gguf_close(gf);
            return NULL;
        }
        te->ggml_type = (int)gt;
        te->offset = off;
        size_t be = 0, bb = 0;
        ggml_type_block_info(te->ggml_type, &be, &bb);
        if (be > 0) {
            size_t nb = (te->numel + be - 1) / be;
            te->nbytes = nb * bb;
        }
    }

    uint64_t al = gf->alignment ? gf->alignment : 32;
    gf->data_offset = ((uint64_t)pos + al - 1) & ~(al - 1);
    if (gf->data_offset > sz) {
        tkm_gguf_close(gf);
        return NULL;
    }
    for (size_t i = 0; i < gf->num_tensors; i++) {
        GgufTensorEntry *te = &gf->tensors[i];
        if (te->offset > (uint64_t)sz - gf->data_offset ||
            te->nbytes > (size_t)(sz - (size_t)gf->data_offset - (size_t)te->offset)) {
            tkm_gguf_close(gf);
            return NULL;
        }
    }
    return gf;
}

void tkm_gguf_close(TkmGgufFile *gf) {
    if (!gf) return;
    if (gf->kvs) {
        for (size_t i = 0; i < gf->num_kvs; i++) {
            free(gf->kvs[i].key);
            free(gf->kvs[i].arr_str_offs);
        }
        free(gf->kvs);
    }
    if (gf->tensors) {
        for (size_t i = 0; i < gf->num_tensors; i++) free(gf->tensors[i].name);
        free(gf->tensors);
    }
    gguf_mmap_close(&gf->mf);
    free(gf);
}

int tkm_gguf_get_str(const TkmGgufFile *gf, const char *key, char *out_buf, size_t out_cap) {
    const GgufKvEntry *kv = find_kv(gf, key);
    if (!kv || kv->type != GGUF_TYPE_STRING || !out_buf || out_cap == 0) return 0;
    size_t pos = kv->val_offset;
    const char *s = NULL; size_t l = 0;
    if (!rd_str(gf->mf.data, gf->mf.size, &pos, &s, &l)) return 0;
    size_t cp = (l < out_cap - 1) ? l : (out_cap - 1);
    memcpy(out_buf, s, cp);
    out_buf[cp] = '\0';
    return 1;
}

int tkm_gguf_get_i64(const TkmGgufFile *gf, const char *key, int64_t *out_val) {
    const GgufKvEntry *kv = find_kv(gf, key);
    if (!kv || !out_val) return 0;
    const uint8_t *p = gf->mf.data + kv->val_offset;
    switch (kv->type) {
        case GGUF_TYPE_UINT8:  *out_val = (int64_t)p[0]; return 1;
        case GGUF_TYPE_INT8:   *out_val = (int64_t)(int8_t)p[0]; return 1;
        case GGUF_TYPE_BOOL:   *out_val = (int64_t)(p[0] != 0); return 1;
        case GGUF_TYPE_UINT16: { uint16_t v; memcpy(&v, p, 2); *out_val = (int64_t)v; return 1; }
        case GGUF_TYPE_INT16:  { int16_t v;  memcpy(&v, p, 2); *out_val = (int64_t)v; return 1; }
        case GGUF_TYPE_UINT32: { uint32_t v; memcpy(&v, p, 4); *out_val = (int64_t)v; return 1; }
        case GGUF_TYPE_INT32:  { int32_t v;  memcpy(&v, p, 4); *out_val = (int64_t)v; return 1; }
        case GGUF_TYPE_UINT64: { uint64_t v; memcpy(&v, p, 8); *out_val = (int64_t)v; return 1; }
        case GGUF_TYPE_INT64:  { int64_t v;  memcpy(&v, p, 8); *out_val = v; return 1; }
        default: return 0;
    }
}

int tkm_gguf_get_f32(const TkmGgufFile *gf, const char *key, float *out_val) {
    const GgufKvEntry *kv = find_kv(gf, key);
    if (!kv || !out_val) return 0;
    const uint8_t *p = gf->mf.data + kv->val_offset;
    if (kv->type == GGUF_TYPE_FLOAT32) {
        memcpy(out_val, p, 4);
        return 1;
    }
    if (kv->type == GGUF_TYPE_FLOAT64) {
        double v;
        memcpy(&v, p, 8);
        *out_val = (float)v;
        return 1;
    }
    int64_t iv = 0;
    if (tkm_gguf_get_i64(gf, key, &iv)) {
        *out_val = (float)iv;
        return 1;
    }
    return 0;
}

size_t tkm_gguf_get_arr_len(const TkmGgufFile *gf, const char *key) {
    const GgufKvEntry *kv = find_kv(gf, key);
    if (!kv || kv->type != GGUF_TYPE_ARRAY) return 0;
    return kv->arr_len;
}

const char *tkm_gguf_get_arr_str(const TkmGgufFile *gf, const char *key, size_t index, size_t *out_len) {
    const GgufKvEntry *kv = find_kv(gf, key);
    if (!kv || kv->type != GGUF_TYPE_ARRAY || kv->arr_elem_type != GGUF_TYPE_STRING) return NULL;
    if (index >= kv->arr_len || !kv->arr_str_offs) return NULL;
    size_t pos = (size_t)kv->arr_str_offs[index];
    const char *s = NULL; size_t l = 0;
    if (!rd_str(gf->mf.data, gf->mf.size, &pos, &s, &l)) return NULL;
    if (out_len) *out_len = l;
    return s;
}

int tkm_gguf_get_arr_i32(const TkmGgufFile *gf, const char *key, size_t index, int32_t *out_val) {
    const GgufKvEntry *kv = find_kv(gf, key);
    if (!kv || kv->type != GGUF_TYPE_ARRAY || !out_val || index >= kv->arr_len) return 0;
    const uint8_t *base = gf->mf.data + kv->val_offset + 12; /* 4B elem_type + 8B len */
    switch (kv->arr_elem_type) {
        case GGUF_TYPE_UINT8:  *out_val = (int32_t)base[index]; return 1;
        case GGUF_TYPE_INT8:   *out_val = (int32_t)(int8_t)base[index]; return 1;
        case GGUF_TYPE_BOOL:   *out_val = (int32_t)(base[index] != 0); return 1;
        case GGUF_TYPE_UINT16: { uint16_t v; memcpy(&v, base + index * 2, 2); *out_val = (int32_t)v; return 1; }
        case GGUF_TYPE_INT16:  { int16_t v;  memcpy(&v, base + index * 2, 2); *out_val = (int32_t)v; return 1; }
        case GGUF_TYPE_UINT32: { uint32_t v; memcpy(&v, base + index * 4, 4); *out_val = (int32_t)v; return 1; }
        case GGUF_TYPE_INT32:  { int32_t v;  memcpy(&v, base + index * 4, 4); *out_val = v; return 1; }
        case GGUF_TYPE_UINT64: { uint64_t v; memcpy(&v, base + index * 8, 8); *out_val = (int32_t)v; return 1; }
        case GGUF_TYPE_INT64:  { int64_t v;  memcpy(&v, base + index * 8, 8); *out_val = (int32_t)v; return 1; }
        default: return 0;
    }
}

int tkm_gguf_get_arr_f32(const TkmGgufFile *gf, const char *key, size_t index, float *out_val) {
    const GgufKvEntry *kv = find_kv(gf, key);
    if (!kv || kv->type != GGUF_TYPE_ARRAY || !out_val || index >= kv->arr_len) return 0;
    const uint8_t *base = gf->mf.data + kv->val_offset + 12;
    if (kv->arr_elem_type == GGUF_TYPE_FLOAT32) {
        memcpy(out_val, base + index * 4, 4);
        return 1;
    }
    if (kv->arr_elem_type == GGUF_TYPE_FLOAT64) {
        double v; memcpy(&v, base + index * 8, 8);
        *out_val = (float)v;
        return 1;
    }
    return 0;
}

int tkm_gguf_has_tensor(const TkmGgufFile *gf, const char *tensor_name) {
    return find_tensor(gf, tensor_name) != NULL;
}

int tkm_gguf_tensor_info(const TkmGgufFile *gf, const char *tensor_name,
                         int64_t out_ne[4], int *out_ndims, int *out_ggml_type) {
    const GgufTensorEntry *te = find_tensor(gf, tensor_name);
    if (!te) return 0;
    if (out_ne) for (int d = 0; d < 4; d++) out_ne[d] = te->ne[d];
    if (out_ndims) *out_ndims = te->ndims;
    if (out_ggml_type) *out_ggml_type = te->ggml_type;
    return 1;
}

/* =========================================================================
   IEEE-754 F16 / BF16 & GGML Block Decoders
   ========================================================================= */
static float gguf_fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (uint32_t)((h >> 10) & 0x1Fu);
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t fbits = 0;
    if (exp == 0) {
        if (mant == 0) fbits = sign;
        else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            fbits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        fbits = sign | 0x7F800000u | (mant << 13);
    } else {
        fbits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &fbits, sizeof(f));
    return f;
}

static uint16_t gguf_f32_to_fp16(float x) {
    uint32_t fbits = 0;
    memcpy(&fbits, &x, sizeof(fbits));
    uint32_t sign = (fbits >> 16) & 0x8000u;
    int32_t exp   = (int32_t)((fbits >> 23) & 0xFFu) - 127;
    uint32_t mant = fbits & 0x007FFFFFu;
    if (exp == 128) return (uint16_t)(sign | 0x7C00u | (mant ? 1u : 0u));
    if (exp > 15) return (uint16_t)(sign | 0x7BFFu);
    if (exp >= -14) {
        uint32_t round_bit = (mant >> 12) & 1u;
        uint32_t hmant = (mant >> 13) + round_bit;
        if (hmant == 0x0400u) { hmant = 0; exp++; if (exp > 15) return (uint16_t)(sign | 0x7BFFu); }
        return (uint16_t)(sign | ((uint32_t)(exp + 15) << 10) | hmant);
    }
    if (exp >= -24) {
        mant |= 0x00800000u;
        int shift = 14 - exp;
        uint32_t hmant = (mant >> shift);
        if ((mant >> (shift - 1)) & 1u) hmant++;
        return (uint16_t)(sign | hmant);
    }
    return (uint16_t)sign;
}

static float gguf_bf16_to_f32(uint16_t b) {
    uint32_t fbits = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &fbits, sizeof(f));
    return f;
}

static void k4_scale_min(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)  | ((q[j]     >> 6) << 4));
    }
}

static int decode_ggml_row_f32(const uint8_t *src_row, int ggml_type, size_t ne0, float *dst) {
    switch (ggml_type) {
        case GGML_TYPE_F32:
            memcpy(dst, src_row, ne0 * sizeof(float));
            return 1;
        case GGML_TYPE_F16:
            for (size_t i = 0; i < ne0; i++) {
                uint16_t h; memcpy(&h, src_row + i * 2, 2);
                dst[i] = gguf_fp16_to_f32(h);
            }
            return 1;
        case GGML_TYPE_BF16:
            for (size_t i = 0; i < ne0; i++) {
                uint16_t b; memcpy(&b, src_row + i * 2, 2);
                dst[i] = gguf_bf16_to_f32(b);
            }
            return 1;
        case GGML_TYPE_Q4_0: {
            size_t nb = ne0 / 32;
            for (size_t b = 0; b < nb; b++) {
                const uint8_t *blk = src_row + b * 18;
                uint16_t dh; memcpy(&dh, blk, 2);
                float d = gguf_fp16_to_f32(dh);
                const uint8_t *qs = blk + 2;
                float *y = dst + b * 32;
                for (int j = 0; j < 16; j++) {
                    int x0 = (int)(qs[j] & 0x0Fu) - 8;
                    int x1 = (int)(qs[j] >> 4) - 8;
                    y[j]      = (float)x0 * d;
                    y[j + 16] = (float)x1 * d;
                }
            }
            return 1;
        }
        case GGML_TYPE_Q4_1: {
            size_t nb = ne0 / 32;
            for (size_t b = 0; b < nb; b++) {
                const uint8_t *blk = src_row + b * 20;
                uint16_t dh, mh; memcpy(&dh, blk, 2); memcpy(&mh, blk + 2, 2);
                float d = gguf_fp16_to_f32(dh), m = gguf_fp16_to_f32(mh);
                const uint8_t *qs = blk + 4;
                float *y = dst + b * 32;
                for (int j = 0; j < 16; j++) {
                    y[j]      = (float)(qs[j] & 0x0Fu) * d + m;
                    y[j + 16] = (float)(qs[j] >> 4) * d + m;
                }
            }
            return 1;
        }
        case GGML_TYPE_Q5_0: {
            size_t nb = ne0 / 32;
            for (size_t b = 0; b < nb; b++) {
                const uint8_t *blk = src_row + b * 22;
                uint16_t dh; memcpy(&dh, blk, 2);
                uint32_t qh; memcpy(&qh, blk + 2, 4);
                float d = gguf_fp16_to_f32(dh);
                const uint8_t *qs = blk + 6;
                float *y = dst + b * 32;
                for (int j = 0; j < 16; j++) {
                    uint8_t xh_0 = (uint8_t)(((qh >> j) & 1u) << 4);
                    uint8_t xh_1 = (uint8_t)(((qh >> (j + 16)) & 1u) << 4);
                    int x0 = (int)((qs[j] & 0x0Fu) | xh_0) - 16;
                    int x1 = (int)((qs[j] >> 4) | xh_1) - 16;
                    y[j]      = (float)x0 * d;
                    y[j + 16] = (float)x1 * d;
                }
            }
            return 1;
        }
        case GGML_TYPE_Q8_0: {
            size_t nb = ne0 / 32;
            for (size_t b = 0; b < nb; b++) {
                const uint8_t *blk = src_row + b * 34;
                uint16_t dh; memcpy(&dh, blk, 2);
                float d = gguf_fp16_to_f32(dh);
                const int8_t *qs = (const int8_t*)(blk + 2);
                float *y = dst + b * 32;
                for (int j = 0; j < 32; j++) y[j] = (float)qs[j] * d;
            }
            return 1;
        }
        case GGML_TYPE_Q4_K: {
            size_t nb = ne0 / 256;
            for (size_t b = 0; b < nb; b++) {
                const uint8_t *blk = src_row + b * 144;
                uint16_t dh, dmh; memcpy(&dh, blk, 2); memcpy(&dmh, blk + 2, 2);
                float d = gguf_fp16_to_f32(dh), dmin = gguf_fp16_to_f32(dmh);
                const uint8_t *sc = blk + 4;
                const uint8_t *qs = blk + 16;
                float *y = dst + b * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    k4_scale_min(is,     sc, &sc1, &m1);
                    k4_scale_min(is + 1, sc, &sc2, &m2);
                    float d1 = d * (float)sc1, dm1 = dmin * (float)m1;
                    float d2 = d * (float)sc2, dm2 = dmin * (float)m2;
                    for (int l = 0; l < 32; l++) y[j + l]      = d1 * (float)(qs[l] & 0x0Fu) - dm1;
                    for (int l = 0; l < 32; l++) y[j + 32 + l] = d2 * (float)(qs[l] >> 4)    - dm2;
                    qs += 32;
                    is += 2;
                }
            }
            return 1;
        }
        case GGML_TYPE_Q5_K: {
            size_t nb = ne0 / 256;
            for (size_t b = 0; b < nb; b++) {
                const uint8_t *blk = src_row + b * 176;
                uint16_t dh, dmh; memcpy(&dh, blk, 2); memcpy(&dmh, blk + 2, 2);
                float d = gguf_fp16_to_f32(dh), dmin = gguf_fp16_to_f32(dmh);
                const uint8_t *sc = blk + 4;
                const uint8_t *qh = blk + 16;
                const uint8_t *qs = blk + 48;
                float *y = dst + b * 256;
                int is = 0;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    k4_scale_min(is,     sc, &sc1, &m1);
                    k4_scale_min(is + 1, sc, &sc2, &m2);
                    float d1 = d * (float)sc1, dm1 = dmin * (float)m1;
                    float d2 = d * (float)sc2, dm2 = dmin * (float)m2;
                    for (int l = 0; l < 32; l++) {
                        int v = (qs[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0);
                        y[j + l] = d1 * (float)v - dm1;
                    }
                    for (int l = 0; l < 32; l++) {
                        int v = (qs[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
                        y[j + 32 + l] = d2 * (float)v - dm2;
                    }
                    qs += 32;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            return 1;
        }
        case GGML_TYPE_Q6_K: {
            size_t nb = ne0 / 256;
            for (size_t b = 0; b < nb; b++) {
                const uint8_t *blk = src_row + b * 210;
                const uint8_t *ql = blk;
                const uint8_t *qh = blk + 128;
                const int8_t  *sc = (const int8_t*)(blk + 192);
                uint16_t dh; memcpy(&dh, blk + 208, 2);
                float d = gguf_fp16_to_f32(dh);
                float *y = dst + b * 256;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; l++) {
                        int is = l / 16;
                        int8_t q1 = (int8_t)((ql[l + 0]  & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        int8_t q3 = (int8_t)((ql[l + 0]  >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                        int8_t q4 = (int8_t)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[n + l + 0]  = d * (float)sc[is + 0] * (float)q1;
                        y[n + l + 32] = d * (float)sc[is + 2] * (float)q2;
                        y[n + l + 64] = d * (float)sc[is + 4] * (float)q3;
                        y[n + l + 96] = d * (float)sc[is + 6] * (float)q4;
                    }
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return 1;
        }
        default:
            return 0;
    }
}

static size_t ggml_row_bytes(int ggml_type, size_t ne0) {
    size_t be = 0, bb = 0;
    ggml_type_block_info(ggml_type, &be, &bb);
    if (be == 0) return 0;
    return (ne0 / be) * bb;
}

static void quantize_rows_f32_to_w4a16(const float *src_nk, int N, int K, int gs,
                                       uint32_t *out_q4, uint16_t *out_sc, uint8_t *out_zp) {
    size_t k8 = (size_t)(K / 8), ng = (size_t)(K / gs);
    for (int n = 0; n < N; n++) {
        const float *row = src_nk + (size_t)n * (size_t)K;
        uint32_t *qrow = out_q4 + (size_t)n * k8;
        uint16_t *srow = out_sc + (size_t)n * ng;
        uint8_t  *zrow = out_zp + (size_t)n * ng;
        for (int g = 0; g < (int)ng; g++) {
            int k0 = g * gs;
            float mn = row[k0], mx = row[k0];
            for (int i = 1; i < gs; i++) {
                float v = row[k0 + i];
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            if (mn > 0.0f) mn = 0.0f;
            if (mx < 0.0f) mx = 0.0f;
            float sc = (mx - mn) / 15.0f;
            if (sc < 1e-8f) sc = 1e-8f;
            int zp = (int)lroundf(-mn / sc);
            if (zp < 0) zp = 0;
            if (zp > 15) zp = 15;
            srow[g] = gguf_f32_to_fp16(sc);
            zrow[g] = (uint8_t)zp;
            for (int kw = 0; kw < gs / 8; kw++) {
                uint32_t pk = 0;
                for (int q = 0; q < 8; q++) {
                    int iv = (int)lroundf(row[k0 + kw * 8 + q] / sc) + zp;
                    if (iv < 0) iv = 0;
                    if (iv > 15) iv = 15;
                    pk |= ((uint32_t)iv & 0xFu) << (4 * q);
                }
                qrow[(size_t)(k0 / 8 + kw)] = pk;
            }
        }
    }
}

static void quantize_rows_f32_to_w8a16(const float *src_nk, int N, int K, int gs,
                                       int8_t *out_q8, uint16_t *out_sc) {
    size_t ng = (size_t)(K / gs);
    for (int n = 0; n < N; n++) {
        const float *row = src_nk + (size_t)n * (size_t)K;
        int8_t *qrow = out_q8 + (size_t)n * (size_t)K;
        uint16_t *srow = out_sc + (size_t)n * ng;
        for (int g = 0; g < (int)ng; g++) {
            int k0 = g * gs;
            float amx = 0.0f;
            for (int i = 0; i < gs; i++) {
                float av = fabsf(row[k0 + i]);
                if (av > amx) amx = av;
            }
            float sc = amx / 127.0f;
            if (sc < 1e-8f) sc = 1e-8f;
            srow[g] = gguf_f32_to_fp16(sc);
            for (int i = 0; i < gs; i++) {
                int iv = (int)lroundf(row[k0 + i] / sc);
                if (iv < -127) iv = -127;
                if (iv > 127) iv = 127;
                qrow[k0 + i] = (int8_t)iv;
            }
        }
    }
}

static inline int gguf_map_rope_src_row(int dst_r, int hd, int permute) {
    if (!permute || hd <= 0 || (hd & 1) != 0) return dst_r;
    int head = dst_r / hd;
    int in_h = dst_r % hd;
    return head * hd + ((in_h & 1) ? (hd / 2 + (in_h >> 1)) : (in_h >> 1));
}

static void direct_q4_0_to_w4a16(const uint8_t *src_blocks, int N, int K,
                                 int rope_hd, int permute_rope,
                                 uint32_t *out_q4, uint16_t *out_sc, uint8_t *out_zp) {
    size_t nb_row = (size_t)(K / 32);
    size_t k8 = (size_t)(K / 8);
    for (int n = 0; n < N; n++) {
        int src_n = gguf_map_rope_src_row(n, rope_hd, permute_rope);
        const uint8_t *row_b = src_blocks + (size_t)src_n * nb_row * 18u;
        uint32_t *qrow = out_q4 + (size_t)n * k8;
        uint16_t *srow = out_sc + (size_t)n * nb_row;
        uint8_t  *zrow = out_zp + (size_t)n * nb_row;
        for (size_t b = 0; b < nb_row; b++) {
            const uint8_t *blk = row_b + b * 18u;
            uint16_t d = 0; memcpy(&d, blk, 2);
            const uint8_t *qs = blk + 2;
            srow[b] = d;
            zrow[b] = 8u;
            uint32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
            for (int q = 0; q < 8; q++) {
                p0 |= ((uint32_t)(qs[q]     & 0x0Fu)) << (4 * q);
                p1 |= ((uint32_t)(qs[q + 8] & 0x0Fu)) << (4 * q);
                p2 |= ((uint32_t)(qs[q]     >> 4))    << (4 * q);
                p3 |= ((uint32_t)(qs[q + 8] >> 4))    << (4 * q);
            }
            qrow[b * 4 + 0] = p0;
            qrow[b * 4 + 1] = p1;
            qrow[b * 4 + 2] = p2;
            qrow[b * 4 + 3] = p3;
        }
    }
}

static void direct_q8_0_to_w8a16(const uint8_t *src_blocks, int N, int K,
                                 int rope_hd, int permute_rope,
                                 int8_t *out_q8, uint16_t *out_sc) {
    size_t nb_row = (size_t)(K / 32);
    for (int n = 0; n < N; n++) {
        int src_n = gguf_map_rope_src_row(n, rope_hd, permute_rope);
        const uint8_t *row_b = src_blocks + (size_t)src_n * nb_row * 34u;
        int8_t   *qrow = out_q8 + (size_t)n * (size_t)K;
        uint16_t *srow = out_sc + (size_t)n * nb_row;
        for (size_t b = 0; b < nb_row; b++) {
            const uint8_t *blk = row_b + b * 34u;
            memcpy(&srow[b], blk, 2);
            memcpy(qrow + b * 32, blk + 2, 32);
        }
    }
}

/* =========================================================================
   Custom Map & Slice Helpers (matching src/tkm_safetensors.c)
   ========================================================================= */
static const char *gguf_node_scope(const TkmGraph *g, int nid) {
    const TkmNode *n = &g->nodes[nid];
    if (n->scope_name[0]) return n->scope_name;
    if (n->tag[0])        return n->tag;
    return "unnamed";
}

static int parse_gguf_slice_suffix(const char *spec, char *base_out, size_t cap,
                                   int *has_slice, int *r0, int *r1) {
    *has_slice = 0; *r0 = 0; *r1 = 0;
    const char *lb = strrchr(spec, '[');
    if (lb && spec[strlen(spec) - 1] == ']') {
        int a = -1, b = -1;
        char tail = 0;
        if (sscanf(lb, "[%d:%d]%c", &a, &b, &tail) == 2 && a >= 0 && b > a) {
            size_t blen = (size_t)(lb - spec);
            if (blen >= cap) blen = cap - 1;
            memcpy(base_out, spec, blen);
            base_out[blen] = '\0';
            *has_slice = 1;
            *r0 = a;
            *r1 = b;
            return 1;
        }
        if (sscanf(lb, "[%d]%c", &a, &tail) == 1 && a >= 0) {
            size_t blen = (size_t)(lb - spec);
            if (blen >= cap) blen = cap - 1;
            memcpy(base_out, spec, blen);
            base_out[blen] = '\0';
            *has_slice = 2; /* 3rd-dim expert index */
            *r0 = a;
            *r1 = a + 1;
            return 1;
        }
    }
    snprintf(base_out, cap, "%s", spec);
    return 1;
}

static const GgufTensorEntry *resolve_gguf_tensor(
    const TkmGgufFile *gf,
    const TkmSafetensorMapEntry *custom_map, size_t num_map_entries,
    const char *tkm_key, uint32_t *out_flags,
    int *has_slice, int *sl_r0, int *sl_r1) {
    *out_flags = TKM_ST_NONE;
    *has_slice = 0; *sl_r0 = 0; *sl_r1 = 0;
    if (custom_map) {
        for (size_t i = 0; i < num_map_entries; i++) {
            if (custom_map[i].target_param_name &&
                strcmp(custom_map[i].target_param_name, tkm_key) == 0 &&
                custom_map[i].file_tensor_name) {
                char base[256];
                parse_gguf_slice_suffix(custom_map[i].file_tensor_name, base, sizeof(base),
                                        has_slice, sl_r0, sl_r1);
                const GgufTensorEntry *te = find_tensor(gf, base);
                if (te) {
                    *out_flags = custom_map[i].flags;
                    return te;
                }
            }
        }
    }
    *has_slice = 0; *sl_r0 = 0; *sl_r1 = 0;
    return find_tensor(gf, tkm_key);
}

static void apply_rope_split_half(float *row, int C, int head_dim) {
    if (head_dim <= 0 || (head_dim & 1) != 0) return;
    int half_d = head_dim / 2;
    float *tmp = (float*)malloc((size_t)head_dim * sizeof(float));
    if (!tmp) return;
    for (int off = 0; off + head_dim <= C; off += head_dim) {
        for (int i = 0; i < half_d; i++) {
            tmp[2 * i + 0] = row[off + i];
            tmp[2 * i + 1] = row[off + half_d + i];
        }
        memcpy(row + off, tmp, (size_t)head_dim * sizeof(float));
    }
    free(tmp);
}

static int gguf_infer_rope_hd(const TkmGraph *g, int fc_nid, int fc_out_dim) {
    for (int i = fc_nid + 1; i < g->num_nodes; i++) {
        const TkmNode *n = &g->nodes[i];
        if (n->dead) continue;
        if (n->op == OP_QKNORM && n->head_dim > 0) return n->head_dim;
        if (n->op == OP_ROPE && n->head_dim > 0) return n->head_dim;
        if (n->op == OP_GQA_ATTN && n->head_dim > 0) return n->head_dim;
    }
    (void)fc_out_dim;
    return 64;
}

static int decode_gguf_2d_to_f32(const TkmGgufFile *gf, const GgufTensorEntry *te,
                                 int slice_kind, int r0, int r1,
                                 int exp_rows, int exp_cols,
                                 uint32_t flags, int rope_hd, float *dst) {
    const uint8_t *base = gf->mf.data + gf->data_offset + te->offset;
    if (slice_kind == 2) {
        /* 3D tensor [ne0, ne1, ne2], select expert r0 */
        if (te->ndims < 3 || r0 < 0 || r0 >= te->ne[2]) return 0;
        size_t ne0 = (size_t)te->ne[0], ne1 = (size_t)te->ne[1];
        size_t rb = ggml_row_bytes(te->ggml_type, ne0);
        if (rb == 0) return 0;
        const uint8_t *ep = base + (size_t)r0 * ne1 * rb;
        if (flags & TKM_ST_TRANSPOSE_2D) {
            if ((int)ne0 != exp_rows || (int)ne1 != exp_cols) return 0;
            float *row = (float*)malloc(ne0 * sizeof(float));
            if (!row) return 0;
            for (size_t n = 0; n < ne1; n++) {
                if (!decode_ggml_row_f32(ep + n * rb, te->ggml_type, ne0, row)) { free(row); return 0; }
                for (size_t k = 0; k < ne0; k++) dst[k * ne1 + n] = row[k];
            }
            free(row);
        } else {
            if ((int)ne1 != exp_rows || (int)ne0 != exp_cols) return 0;
            for (size_t n = 0; n < ne1; n++) {
                if (!decode_ggml_row_f32(ep + n * rb, te->ggml_type, ne0, dst + n * ne0)) return 0;
            }
        }
        return 1;
    }

    size_t ne0 = (size_t)te->ne[0];
    size_t ne1 = (te->ndims >= 2) ? (size_t)te->ne[1] : 1;
    size_t rb = ggml_row_bytes(te->ggml_type, ne0);
    if (rb == 0) return 0;

    if (te->ndims == 5 && (flags & TKM_ST_SUM_TEMPORAL_PAIR) && te->ne[2] == 2) {
        int kW = (int)te->ne[0], kH = (int)te->ne[1], C_in = (int)te->ne[3], C_out = (int)te->ne[4];
        if (C_out != exp_cols || kW * kH * C_in != exp_rows) return 0;
        size_t n_rows_raw = (size_t)kH * 2u * (size_t)C_in * (size_t)C_out;
        float *raw = (float*)malloc(n_rows_raw * ne0 * sizeof(float));
        if (!raw) return 0;
        for (size_t r = 0; r < n_rows_raw; r++) {
            if (!decode_ggml_row_f32(base + r * rb, te->ggml_type, ne0, raw + r * ne0)) { free(raw); return 0; }
        }
        for (int co = 0; co < C_out; co++) {
            for (int ci = 0; ci < C_in; ci++) {
                for (int ky = 0; ky < kH; ky++) {
                    for (int kx = 0; kx < kW; kx++) {
                        size_t s0_i = ((((size_t)co * (size_t)C_in + (size_t)ci) * 2u + 0u) * (size_t)kH + (size_t)ky) * (size_t)kW + (size_t)kx;
                        size_t s1_i = ((((size_t)co * (size_t)C_in + (size_t)ci) * 2u + 1u) * (size_t)kH + (size_t)ky) * (size_t)kW + (size_t)kx;
                        size_t d_i  = ((size_t)(ky * kW + kx) * (size_t)C_in + (size_t)ci) * (size_t)C_out + (size_t)co;
                        dst[d_i] = raw[s0_i] + raw[s1_i];
                    }
                }
            }
        }
        free(raw);
        return 1;
    }
    if (te->ndims == 4 && (flags & TKM_ST_PERMUTE_CONV_OIHW)) {
        int kW = (int)te->ne[0], kH = (int)te->ne[1], C_in = (int)te->ne[2], C_out = (int)te->ne[3];
        if (C_out != exp_cols || kW * kH * C_in != exp_rows) return 0;
        size_t n_rows_raw = (size_t)kH * (size_t)C_in * (size_t)C_out;
        float *raw = (float*)malloc(n_rows_raw * ne0 * sizeof(float));
        if (!raw) return 0;
        for (size_t r = 0; r < n_rows_raw; r++) {
            if (!decode_ggml_row_f32(base + r * rb, te->ggml_type, ne0, raw + r * ne0)) { free(raw); return 0; }
        }
        for (int co = 0; co < C_out; co++) {
            for (int ci = 0; ci < C_in; ci++) {
                for (int ky = 0; ky < kH; ky++) {
                    for (int kx = 0; kx < kW; kx++) {
                        size_t s_i = (((size_t)co * (size_t)C_in + (size_t)ci) * (size_t)kH + (size_t)ky) * (size_t)kW + (size_t)kx;
                        size_t d_i = ((size_t)(ky * kW + kx) * (size_t)C_in + (size_t)ci) * (size_t)C_out + (size_t)co;
                        dst[d_i] = raw[s_i];
                    }
                }
            }
        }
        free(raw);
        return 1;
    }
    if (te->ndims == 3 && (flags & TKM_ST_PERMUTE_CONV1D_OIK)) {
        int kW = (int)te->ne[0], Cin_g = (int)te->ne[1], C_out = (int)te->ne[2];
        if (C_out != exp_cols || kW * Cin_g != exp_rows) return 0;
        size_t n_rows_raw = (size_t)Cin_g * (size_t)C_out;
        float *raw = (float*)malloc(n_rows_raw * ne0 * sizeof(float));
        if (!raw) return 0;
        for (size_t r = 0; r < n_rows_raw; r++) {
            if (!decode_ggml_row_f32(base + r * rb, te->ggml_type, ne0, raw + r * ne0)) { free(raw); return 0; }
        }
        for (int co = 0; co < C_out; co++) {
            for (int ci = 0; ci < Cin_g; ci++) {
                for (int kx = 0; kx < kW; kx++) {
                    size_t s_i = ((size_t)co * (size_t)Cin_g + (size_t)ci) * (size_t)kW + (size_t)kx;
                    size_t d_i = ((size_t)kx * (size_t)Cin_g + (size_t)ci) * (size_t)C_out + (size_t)co;
                    dst[d_i] = raw[s_i];
                }
            }
        }
        free(raw);
        return 1;
    }

    if (te->ndims == 1) {
        int total = exp_rows * exp_cols;
        if ((flags & TKM_ST_TILE_HEADS) && ne0 > 0 && (total % (int)ne0) == 0) {
            if (!decode_ggml_row_f32(base, te->ggml_type, ne0, dst)) return 0;
            if (flags & TKM_ST_ADD_ONE) for (size_t i = 0; i < ne0; i++) dst[i] += 1.0f;
            if (flags & TKM_ST_PERMUTE_ROPE_SPLIT_HALF) {
                apply_rope_split_half(dst, (int)ne0, rope_hd > 0 ? rope_hd : (int)ne0);
            }
            int tiles = total / (int)ne0;
            for (int t = 1; t < tiles; t++) {
                memcpy(dst + (size_t)t * ne0, dst, ne0 * sizeof(float));
            }
            return 1;
        }
        if ((int)ne0 != total) return 0;
        if (!decode_ggml_row_f32(base, te->ggml_type, ne0, dst)) return 0;
        if (flags & TKM_ST_ADD_ONE) for (size_t i = 0; i < ne0; i++) dst[i] += 1.0f;
        if (flags & TKM_ST_PERMUTE_ROPE_SPLIT_HALF) {
            apply_rope_split_half(dst, total, rope_hd);
        }
        return 1;
    }

    size_t s0 = (slice_kind == 1) ? (size_t)r0 : 0;
    size_t s1 = (slice_kind == 1) ? (size_t)r1 : ne1;
    if (s1 > ne1 || s0 >= s1) return 0;
    size_t n_rows = s1 - s0;

    if (flags & TKM_ST_TRANSPOSE_2D) {
        if ((int)ne0 != exp_rows || (int)n_rows != exp_cols) return 0;
        float *row = (float*)malloc(ne0 * sizeof(float));
        if (!row) return 0;
        for (size_t r = 0; r < n_rows; r++) {
            if (!decode_ggml_row_f32(base + (s0 + r) * rb, te->ggml_type, ne0, row)) { free(row); return 0; }
            for (size_t k = 0; k < ne0; k++) dst[k * n_rows + r] = row[k];
        }
        free(row);
        if (flags & TKM_ST_PERMUTE_ROPE_SPLIT_HALF) {
            for (size_t k = 0; k < ne0; k++) apply_rope_split_half(dst + k * n_rows, (int)n_rows, rope_hd);
        }
    } else {
        if ((int)n_rows != exp_rows || (int)ne0 != exp_cols) return 0;
        for (size_t r = 0; r < n_rows; r++) {
            if (!decode_ggml_row_f32(base + (s0 + r) * rb, te->ggml_type, ne0, dst + r * ne0)) return 0;
            if (flags & TKM_ST_PERMUTE_ROPE_SPLIT_HALF) apply_rope_split_half(dst + r * ne0, (int)ne0, rope_hd);
        }
    }
    return 1;
}

static int load_gguf_quant_slice(TkmRuntime *rt, const TkmGgufFile *gf, int nid, int is_emb,
                                 const char *scope, int col_off, int q_K, int q_N, int gs,
                                 int qtype, const TkmSafetensorMapEntry *custom_map, size_t num_map_entries,
                                 size_t *loaded_count) {
    char key[256];
    snprintf(key, sizeof(key), "%s.weight", scope);
    uint32_t flags = TKM_ST_NONE;
    int has_sl = 0, sl_r0 = 0, sl_r1 = 0;
    const GgufTensorEntry *te = resolve_gguf_tensor(gf, custom_map, num_map_entries, key,
                                                    &flags, &has_sl, &sl_r0, &sl_r1);
    if (!te) return 0;
    if (te->ndims != 2 || te->ne[0] != q_K) return 0;
    size_t s0 = (has_sl == 1) ? (size_t)sl_r0 : 0;
    size_t s1 = (has_sl == 1) ? (size_t)sl_r1 : (size_t)te->ne[1];
    if (s1 > (size_t)te->ne[1] || (int)(s1 - s0) != q_N) return 0;

    const uint8_t *base = gf->mf.data + gf->data_offset + te->offset;
    size_t rb = ggml_row_bytes(te->ggml_type, (size_t)q_K);
    if (rb == 0) return 0;
    const uint8_t *src = base + s0 * rb;
    int r_hd = is_emb ? 0 : gguf_infer_rope_hd(tkm_runtime_get_graph(rt), nid, q_N);
    int perm_rope = ((flags & TKM_ST_PERMUTE_ROPE_SPLIT_HALF) != 0) ? 1 : 0;
    int fast_ok = ((flags & (TKM_ST_ADD_ONE | TKM_ST_TILE_HEADS)) == 0);

    if (qtype == TKM_QUANT_W4A16) {
        size_t k8 = (size_t)(q_K / 8), ng = (size_t)(q_K / gs);
        uint32_t *hq4 = (uint32_t*)malloc((size_t)q_N * k8 * sizeof(uint32_t));
        uint16_t *hsc = (uint16_t*)malloc((size_t)q_N * ng * sizeof(uint16_t));
        uint8_t  *hzp = (uint8_t*)malloc((size_t)q_N * ng * sizeof(uint8_t));
        if (!hq4 || !hsc || !hzp) { free(hq4); free(hsc); free(hzp); return 0; }
        if (fast_ok && te->ggml_type == GGML_TYPE_Q4_0 && gs == 32) {
            direct_q4_0_to_w4a16(src, q_N, q_K, r_hd, perm_rope, hq4, hsc, hzp);
        } else {
            float *tmp = (float*)malloc((size_t)q_N * (size_t)q_K * sizeof(float));
            if (!tmp) { free(hq4); free(hsc); free(hzp); return 0; }
            for (int r = 0; r < q_N; r++) {
                int src_r = gguf_map_rope_src_row(r, r_hd, perm_rope);
                if (!decode_ggml_row_f32(src + (size_t)src_r * rb, te->ggml_type, (size_t)q_K, tmp + (size_t)r * (size_t)q_K)) {
                    free(tmp); free(hq4); free(hsc); free(hzp); return 0;
                }
            }
            quantize_rows_f32_to_w4a16(tmp, q_N, q_K, gs, hq4, hsc, hzp);
            free(tmp);
        }
        int ok = tkm_st_write_w4a16_slice(rt, nid, col_off, q_N, hq4, hsc, hzp);
        free(hq4); free(hsc); free(hzp);
        if (ok && loaded_count) (*loaded_count)++;
        return ok;
    } else if (qtype == TKM_QUANT_W8A16) {
        size_t ng = (size_t)(q_K / gs);
        int8_t   *hq8 = (int8_t*)malloc((size_t)q_N * (size_t)q_K * sizeof(int8_t));
        uint16_t *hsc = (uint16_t*)malloc((size_t)q_N * ng * sizeof(uint16_t));
        if (!hq8 || !hsc) { free(hq8); free(hsc); return 0; }
        if (fast_ok && te->ggml_type == GGML_TYPE_Q8_0 && gs == 32) {
            direct_q8_0_to_w8a16(src, q_N, q_K, r_hd, perm_rope, hq8, hsc);
        } else {
            float *tmp = (float*)malloc((size_t)q_N * (size_t)q_K * sizeof(float));
            if (!tmp) { free(hq8); free(hsc); return 0; }
            for (int r = 0; r < q_N; r++) {
                int src_r = gguf_map_rope_src_row(r, r_hd, perm_rope);
                if (!decode_ggml_row_f32(src + (size_t)src_r * rb, te->ggml_type, (size_t)q_K, tmp + (size_t)r * (size_t)q_K)) {
                    free(tmp); free(hq8); free(hsc); return 0;
                }
            }
            quantize_rows_f32_to_w8a16(tmp, q_N, q_K, gs, hq8, hsc);
            free(tmp);
        }
        int ok = tkm_st_write_w8a16_slice(rt, nid, col_off, q_N, hq8, hsc);
        free(hq8); free(hsc);
        if (ok && loaded_count) (*loaded_count)++;
        return ok;
    }
    return 0;
}

static int load_gguf_moe_node(TkmRuntime *rt, const TkmGgufFile *gf, int nid,
                              const TkmSafetensorMapEntry *custom_map, size_t num_map_entries,
                              size_t *loaded_count) {
    const TkmGraph *g = tkm_runtime_get_graph(rt);
    int E = 0, K_top = 0, D = 0, norm_topk = 0, C = 0, qt = 0, gs = 0;
    if (!tkm_st_node_moe_info(rt, nid, &E, &K_top, &D, &norm_topk, &C, &qt, &gs)) return 0;
    (void)K_top; (void)norm_topk;
    const char *scope = gguf_node_scope(g, nid);
    char key[256];

    /* 1. Router [C, E] */
    snprintf(key, sizeof(key), "%s.router.weight", scope);
    uint32_t rflags = TKM_ST_NONE;
    int r_sl = 0, r_r0 = 0, r_r1 = 0;
    const GgufTensorEntry *rte = resolve_gguf_tensor(gf, custom_map, num_map_entries, key,
                                                     &rflags, &r_sl, &r_r0, &r_r1);
    if (!rte) return 0;
    if (!custom_map) rflags |= TKM_ST_TRANSPOSE_2D;
    float *h_router = (float*)malloc((size_t)C * (size_t)E * sizeof(float));
    if (!h_router) return 0;
    if (!decode_gguf_2d_to_f32(gf, rte, r_sl, r_r0, r_r1, C, E, rflags, 0, h_router) ||
        !tkm_st_write_moe_router(rt, nid, h_router)) {
        free(h_router);
        return 0;
    }
    free(h_router);
    if (loaded_count) (*loaded_count)++;

    /* 2. Experts (supports per-expert keys OR 3D packed [in, out, E] tensors) */
    for (int e = 0; e < E; e++) {
        uint32_t gf_f = TKM_ST_NONE, uf_f = TKM_ST_NONE, df_f = TKM_ST_NONE;
        int g_sl = 0, g_r0 = 0, g_r1 = 0;
        int u_sl = 0, u_r0 = 0, u_r1 = 0;
        int d_sl = 0, d_r0 = 0, d_r1 = 0;

        snprintf(key, sizeof(key), "%s.experts.%d.gate.weight", scope, e);
        const GgufTensorEntry *gte = resolve_gguf_tensor(gf, custom_map, num_map_entries, key,
                                                         &gf_f, &g_sl, &g_r0, &g_r1);
        snprintf(key, sizeof(key), "%s.experts.%d.up.weight", scope, e);
        const GgufTensorEntry *ute = resolve_gguf_tensor(gf, custom_map, num_map_entries, key,
                                                         &uf_f, &u_sl, &u_r0, &u_r1);
        snprintf(key, sizeof(key), "%s.experts.%d.down.weight", scope, e);
        const GgufTensorEntry *dte = resolve_gguf_tensor(gf, custom_map, num_map_entries, key,
                                                         &df_f, &d_sl, &d_r0, &d_r1);
        if (!gte) {
            snprintf(key, sizeof(key), "%s.gate_exps.weight", scope);
            gte = resolve_gguf_tensor(gf, custom_map, num_map_entries, key, &gf_f, &g_sl, &g_r0, &g_r1);
            if (gte && gte->ndims >= 3 && g_sl == 0) { g_sl = 2; g_r0 = e; g_r1 = e + 1; }
        }
        if (!ute) {
            snprintf(key, sizeof(key), "%s.up_exps.weight", scope);
            ute = resolve_gguf_tensor(gf, custom_map, num_map_entries, key, &uf_f, &u_sl, &u_r0, &u_r1);
            if (ute && ute->ndims >= 3 && u_sl == 0) { u_sl = 2; u_r0 = e; u_r1 = e + 1; }
        }
        if (!dte) {
            snprintf(key, sizeof(key), "%s.down_exps.weight", scope);
            dte = resolve_gguf_tensor(gf, custom_map, num_map_entries, key, &df_f, &d_sl, &d_r0, &d_r1);
            if (dte && dte->ndims >= 3 && d_sl == 0) { d_sl = 2; d_r0 = e; d_r1 = e + 1; }
        }
        if (!gte || !ute || !dte) return 0;

        if (qt == TKM_QUANT_NONE) {
            float *h_g = (float*)malloc((size_t)C * (size_t)D * sizeof(float));
            float *h_u = (float*)malloc((size_t)C * (size_t)D * sizeof(float));
            float *h_gu = (float*)malloc((size_t)C * (size_t)(2 * D) * sizeof(float));
            float *h_dn = (float*)malloc((size_t)D * (size_t)C * sizeof(float));
            if (!h_g || !h_u || !h_gu || !h_dn) { free(h_g); free(h_u); free(h_gu); free(h_dn); return 0; }
            uint32_t tf_g = custom_map ? gf_f : TKM_ST_TRANSPOSE_2D;
            uint32_t tf_u = custom_map ? uf_f : TKM_ST_TRANSPOSE_2D;
            uint32_t tf_d = custom_map ? df_f : TKM_ST_TRANSPOSE_2D;
            int ok = decode_gguf_2d_to_f32(gf, gte, g_sl, g_r0, g_r1, C, D, tf_g, 0, h_g) &&
                     decode_gguf_2d_to_f32(gf, ute, u_sl, u_r0, u_r1, C, D, tf_u, 0, h_u) &&
                     decode_gguf_2d_to_f32(gf, dte, d_sl, d_r0, d_r1, D, C, tf_d, 0, h_dn);
            if (ok) {
                for (int c = 0; c < C; c++) {
                    memcpy(h_gu + (size_t)c * (size_t)(2 * D), h_g + (size_t)c * (size_t)D, (size_t)D * sizeof(float));
                    memcpy(h_gu + (size_t)c * (size_t)(2 * D) + (size_t)D, h_u + (size_t)c * (size_t)D, (size_t)D * sizeof(float));
                }
                ok = tkm_st_write_moe_expert_fp32(rt, nid, e, h_gu, h_dn);
            }
            free(h_g); free(h_u); free(h_gu); free(h_dn);
            if (!ok) return 0;
        } else {
            /* Quantized W4A16 / W8A16: Gate+Up [2*D, C], Down [C, D] */
            float *h_gu_nk = (float*)malloc((size_t)(2 * D) * (size_t)C * sizeof(float));
            float *h_dn_nk = (float*)malloc((size_t)C * (size_t)D * sizeof(float));
            if (!h_gu_nk || !h_dn_nk) { free(h_gu_nk); free(h_dn_nk); return 0; }
            int ok = decode_gguf_2d_to_f32(gf, gte, g_sl, g_r0, g_r1, D, C, TKM_ST_NONE, 0, h_gu_nk) &&
                     decode_gguf_2d_to_f32(gf, ute, u_sl, u_r0, u_r1, D, C, TKM_ST_NONE, 0, h_gu_nk + (size_t)D * (size_t)C) &&
                     decode_gguf_2d_to_f32(gf, dte, d_sl, d_r0, d_r1, C, D, TKM_ST_NONE, 0, h_dn_nk);
            if (ok && qt == TKM_QUANT_W4A16) {
                uint32_t *gq4 = (uint32_t*)malloc((size_t)(2 * D) * (size_t)(C / 8) * sizeof(uint32_t));
                uint16_t *gsc = (uint16_t*)malloc((size_t)(2 * D) * (size_t)(C / gs) * sizeof(uint16_t));
                uint8_t  *gzp = (uint8_t*)malloc((size_t)(2 * D) * (size_t)(C / gs) * sizeof(uint8_t));
                uint32_t *dq4 = (uint32_t*)malloc((size_t)C * (size_t)(D / 8) * sizeof(uint32_t));
                uint16_t *dsc = (uint16_t*)malloc((size_t)C * (size_t)(D / gs) * sizeof(uint16_t));
                uint8_t  *dzp = (uint8_t*)malloc((size_t)C * (size_t)(D / gs) * sizeof(uint8_t));
                if (gq4 && gsc && gzp && dq4 && dsc && dzp) {
                    quantize_rows_f32_to_w4a16(h_gu_nk, 2 * D, C, gs, gq4, gsc, gzp);
                    quantize_rows_f32_to_w4a16(h_dn_nk, C, D, gs, dq4, dsc, dzp);
                    ok = tkm_st_write_moe_expert_w4a16(rt, nid, e, gq4, gsc, gzp, dq4, dsc, dzp);
                } else ok = 0;
                free(gq4); free(gsc); free(gzp); free(dq4); free(dsc); free(dzp);
            } else if (ok && qt == TKM_QUANT_W8A16) {
                int8_t   *gq8 = (int8_t*)malloc((size_t)(2 * D) * (size_t)C * sizeof(int8_t));
                uint16_t *gsc = (uint16_t*)malloc((size_t)(2 * D) * (size_t)(C / gs) * sizeof(uint16_t));
                int8_t   *dq8 = (int8_t*)malloc((size_t)C * (size_t)D * sizeof(int8_t));
                uint16_t *dsc = (uint16_t*)malloc((size_t)C * (size_t)(D / gs) * sizeof(uint16_t));
                if (gq8 && gsc && dq8 && dsc) {
                    quantize_rows_f32_to_w8a16(h_gu_nk, 2 * D, C, gs, gq8, gsc);
                    quantize_rows_f32_to_w8a16(h_dn_nk, C, D, gs, dq8, dsc);
                    ok = tkm_st_write_moe_expert_w8a16(rt, nid, e, gq8, gsc, dq8, dsc);
                } else ok = 0;
                free(gq8); free(gsc); free(dq8); free(dsc);
            }
            free(h_gu_nk); free(h_dn_nk);
            if (!ok) return 0;
        }
        if (loaded_count) (*loaded_count) += 3;
    }

    int S = 0, has_sg = 0;
    if (tkm_st_node_moe_shared_info(rt, nid, &S, &has_sg) && S > 0) {
        uint32_t gf_f = TKM_ST_NONE, uf_f = TKM_ST_NONE, df_f = TKM_ST_NONE, gtf_f = TKM_ST_NONE;
        int g_sl = 0, g_r0 = 0, g_r1 = 0, u_sl = 0, u_r0 = 0, u_r1 = 0, d_sl = 0, d_r0 = 0, d_r1 = 0, gt_sl = 0, gt_r0 = 0, gt_r1 = 0;
        snprintf(key, sizeof(key), "%s.shared_expert.gate.weight", scope);
        const GgufTensorEntry *gte = resolve_gguf_tensor(gf, custom_map, num_map_entries, key, &gf_f, &g_sl, &g_r0, &g_r1);
        if (!gte) {
            snprintf(key, sizeof(key), "%s.gate_shexp.weight", scope);
            gte = resolve_gguf_tensor(gf, custom_map, num_map_entries, key, &gf_f, &g_sl, &g_r0, &g_r1);
        }
        snprintf(key, sizeof(key), "%s.shared_expert.up.weight", scope);
        const GgufTensorEntry *ute = resolve_gguf_tensor(gf, custom_map, num_map_entries, key, &uf_f, &u_sl, &u_r0, &u_r1);
        if (!ute) {
            snprintf(key, sizeof(key), "%s.up_shexp.weight", scope);
            ute = resolve_gguf_tensor(gf, custom_map, num_map_entries, key, &uf_f, &u_sl, &u_r0, &u_r1);
        }
        snprintf(key, sizeof(key), "%s.shared_expert.down.weight", scope);
        const GgufTensorEntry *dte = resolve_gguf_tensor(gf, custom_map, num_map_entries, key, &df_f, &d_sl, &d_r0, &d_r1);
        if (!dte) {
            snprintf(key, sizeof(key), "%s.down_shexp.weight", scope);
            dte = resolve_gguf_tensor(gf, custom_map, num_map_entries, key, &df_f, &d_sl, &d_r0, &d_r1);
        }
        if (!gte || !ute || !dte) return 0;

        float *h_sgt = NULL;
        if (has_sg) {
            snprintf(key, sizeof(key), "%s.shared_expert_gate.weight", scope);
            const GgufTensorEntry *sgte = resolve_gguf_tensor(gf, custom_map, num_map_entries, key, &gtf_f, &gt_sl, &gt_r0, &gt_r1);
            if (!sgte) {
                snprintf(key, sizeof(key), "%s.gate_inp_shexp.weight", scope);
                sgte = resolve_gguf_tensor(gf, custom_map, num_map_entries, key, &gtf_f, &gt_sl, &gt_r0, &gt_r1);
            }
            if (!sgte) return 0;
            h_sgt = (float*)malloc((size_t)C * sizeof(float));
            if (!h_sgt || !decode_gguf_2d_to_f32(gf, sgte, gt_sl, gt_r0, gt_r1, C, 1, gtf_f, 0, h_sgt)) {
                free(h_sgt);
                return 0;
            }
            if (loaded_count) (*loaded_count)++;
        }

        int ok = 1;
        if (qt == TKM_QUANT_NONE) {
            float *h_g = (float*)malloc((size_t)C * (size_t)S * sizeof(float));
            float *h_u = (float*)malloc((size_t)C * (size_t)S * sizeof(float));
            float *h_gu = (float*)malloc((size_t)C * (size_t)(2 * S) * sizeof(float));
            float *h_dn = (float*)malloc((size_t)S * (size_t)C * sizeof(float));
            if (!h_g || !h_u || !h_gu || !h_dn) { free(h_g); free(h_u); free(h_gu); free(h_dn); free(h_sgt); return 0; }
            uint32_t tf_g = custom_map ? gf_f : TKM_ST_TRANSPOSE_2D;
            uint32_t tf_u = custom_map ? uf_f : TKM_ST_TRANSPOSE_2D;
            uint32_t tf_d = custom_map ? df_f : TKM_ST_TRANSPOSE_2D;
            ok = decode_gguf_2d_to_f32(gf, gte, g_sl, g_r0, g_r1, C, S, tf_g, 0, h_g) &&
                 decode_gguf_2d_to_f32(gf, ute, u_sl, u_r0, u_r1, C, S, tf_u, 0, h_u) &&
                 decode_gguf_2d_to_f32(gf, dte, d_sl, d_r0, d_r1, S, C, tf_d, 0, h_dn);
            if (ok) {
                for (int c = 0; c < C; c++) {
                    memcpy(h_gu + (size_t)c * (size_t)(2 * S), h_g + (size_t)c * (size_t)S, (size_t)S * sizeof(float));
                    memcpy(h_gu + (size_t)c * (size_t)(2 * S) + (size_t)S, h_u + (size_t)c * (size_t)S, (size_t)S * sizeof(float));
                }
                ok = tkm_st_write_moe_shared_fp32(rt, nid, h_gu, h_dn, h_sgt);
            }
            free(h_g); free(h_u); free(h_gu); free(h_dn);
        } else {
            float *h_gu_nk = (float*)malloc((size_t)(2 * S) * (size_t)C * sizeof(float));
            float *h_dn_nk = (float*)malloc((size_t)C * (size_t)S * sizeof(float));
            if (!h_gu_nk || !h_dn_nk) { free(h_gu_nk); free(h_dn_nk); free(h_sgt); return 0; }
            ok = decode_gguf_2d_to_f32(gf, gte, g_sl, g_r0, g_r1, S, C, TKM_ST_NONE, 0, h_gu_nk) &&
                 decode_gguf_2d_to_f32(gf, ute, u_sl, u_r0, u_r1, S, C, TKM_ST_NONE, 0, h_gu_nk + (size_t)S * (size_t)C) &&
                 decode_gguf_2d_to_f32(gf, dte, d_sl, d_r0, d_r1, C, S, TKM_ST_NONE, 0, h_dn_nk);
            if (ok && qt == TKM_QUANT_W4A16) {
                uint32_t *gq4 = (uint32_t*)malloc((size_t)(2 * S) * (size_t)(C / 8) * sizeof(uint32_t));
                uint16_t *gsc = (uint16_t*)malloc((size_t)(2 * S) * (size_t)(C / gs) * sizeof(uint16_t));
                uint8_t  *gzp = (uint8_t*)malloc((size_t)(2 * S) * (size_t)(C / gs) * sizeof(uint8_t));
                uint32_t *dq4 = (uint32_t*)malloc((size_t)C * (size_t)(S / 8) * sizeof(uint32_t));
                uint16_t *dsc = (uint16_t*)malloc((size_t)C * (size_t)(S / gs) * sizeof(uint16_t));
                uint8_t  *dzp = (uint8_t*)malloc((size_t)C * (size_t)(S / gs) * sizeof(uint8_t));
                if (gq4 && gsc && gzp && dq4 && dsc && dzp) {
                    quantize_rows_f32_to_w4a16(h_gu_nk, 2 * S, C, gs, gq4, gsc, gzp);
                    quantize_rows_f32_to_w4a16(h_dn_nk, C, S, gs, dq4, dsc, dzp);
                    ok = tkm_st_write_moe_shared_w4a16(rt, nid, gq4, gsc, gzp, dq4, dsc, dzp, h_sgt);
                } else ok = 0;
                free(gq4); free(gsc); free(gzp); free(dq4); free(dsc); free(dzp);
            } else if (ok && qt == TKM_QUANT_W8A16) {
                int8_t   *gq8 = (int8_t*)malloc((size_t)(2 * S) * (size_t)C * sizeof(int8_t));
                uint16_t *gsc = (uint16_t*)malloc((size_t)(2 * S) * (size_t)(C / gs) * sizeof(uint16_t));
                int8_t   *dq8 = (int8_t*)malloc((size_t)C * (size_t)S * sizeof(int8_t));
                uint16_t *dsc = (uint16_t*)malloc((size_t)C * (size_t)(S / gs) * sizeof(uint16_t));
                if (gq8 && gsc && dq8 && dsc) {
                    quantize_rows_f32_to_w8a16(h_gu_nk, 2 * S, C, gs, gq8, gsc);
                    quantize_rows_f32_to_w8a16(h_dn_nk, C, S, gs, dq8, dsc);
                    ok = tkm_st_write_moe_shared_w8a16(rt, nid, gq8, gsc, dq8, dsc, h_sgt);
                } else ok = 0;
                free(gq8); free(gsc); free(dq8); free(dsc);
            }
            free(h_gu_nk); free(h_dn_nk);
        }
        free(h_sgt);
        if (!ok) return 0;
        if (loaded_count) (*loaded_count) += 3;
    }
    return 1;
}

int tkm_load_gguf(TkmRuntime *rt, const char *gguf_path,
                  const TkmSafetensorMapEntry *custom_map, size_t num_map_entries) {
    if (!rt || !gguf_path) return 0;
    const TkmGraph *g = tkm_runtime_get_graph(rt);
    if (!g) return 0;

    TkmGgufFile *gf = tkm_gguf_open(gguf_path);
    if (!gf) {
        fprintf(stderr, "[TKM GGUF Error] Failed to open/parse %s\n", gguf_path);
        return 0;
    }

    int ok = 1;
    size_t loaded_count = 0;
    char key[256];

    for (int nid = 1; ok && nid < g->num_nodes; nid++) {
        const TkmNode *n = &g->nodes[nid];
        if (n->dead) continue;
        if (n->op == OP_MOE_FFN) {
            if (!load_gguf_moe_node(rt, gf, nid, custom_map, num_map_entries, &loaded_count)) ok = 0;
            continue;
        }

        int has_W = 0, has_bias = 0, has_w_vec = 0, has_beta = 0, is_aliased_W = 0;
        if (!tkm_st_node_has_params(rt, nid, &has_W, &has_bias, &has_w_vec, &has_beta, &is_aliased_W)) continue;
        int in_dim = 0, out_dim = 0;
        tkm_audit_get_node_dims(rt, nid, &in_dim, &out_dim);
        int qt = TKM_QUANT_NONE, gs = 0, q_in = 0, q_out = 0;
        tkm_st_node_quant_info(rt, nid, &qt, &gs, &q_in, &q_out);

        float *h_W = NULL, *h_bias = NULL, *h_wvec = NULL, *h_beta = NULL;

        if (has_W && !is_aliased_W && (qt == TKM_QUANT_W4A16 || qt == TKM_QUANT_W8A16)) {
            int is_emb = (n->op == OP_EMBEDDING);
            int q_K = is_emb ? out_dim : in_dim;
            int q_N = is_emb ? in_dim : out_dim;
            if (is_emb) {
                if (!load_gguf_quant_slice(rt, gf, nid, 1, gguf_node_scope(g, nid),
                                           0, q_K, q_N, gs, qt, custom_map, num_map_entries, &loaded_count)) ok = 0;
            } else if (n->op == OP_FC_TWIN_FUSED && n->orig_fc_ids[0] >= 0 && n->orig_fc_ids[1] >= 0) {
                int half_c = q_N / 2;
                for (int sl = 0; ok && sl < 2; sl++) {
                    if (!load_gguf_quant_slice(rt, gf, nid, 0, gguf_node_scope(g, n->orig_fc_ids[sl]),
                                               sl * half_c, q_K, half_c, gs, qt, custom_map, num_map_entries, &loaded_count)) ok = 0;
                }
            } else if (n->op == OP_FC_QKV_FUSED && n->orig_fc_ids[0] >= 0 && n->orig_fc_ids[1] >= 0 && n->orig_fc_ids[2] >= 0) {
                int widths[3] = { n->q_c, n->k_c, n->v_c };
                int off = 0;
                for (int sl = 0; ok && sl < 3; sl++) {
                    if (!load_gguf_quant_slice(rt, gf, nid, 0, gguf_node_scope(g, n->orig_fc_ids[sl]),
                                               off, q_K, widths[sl], gs, qt, custom_map, num_map_entries, &loaded_count)) ok = 0;
                    off += widths[sl];
                }
            } else {
                if (!load_gguf_quant_slice(rt, gf, nid, 0, gguf_node_scope(g, nid),
                                           0, q_K, q_N, gs, qt, custom_map, num_map_entries, &loaded_count)) ok = 0;
            }
        } else if (has_W && !is_aliased_W && qt == TKM_QUANT_NONE) {
            h_W = (float*)calloc((size_t)in_dim * (size_t)out_dim, sizeof(float));
            if (!h_W) { ok = 0; break; }
            int r_hd = gguf_infer_rope_hd(g, nid, out_dim);
            if (n->op == OP_FC_TWIN_FUSED && n->orig_fc_ids[0] >= 0 && n->orig_fc_ids[1] >= 0) {
                int half_c = out_dim / 2;
                float *sl_buf = (float*)malloc((size_t)in_dim * (size_t)half_c * sizeof(float));
                for (int sl = 0; ok && sl < 2; sl++) {
                    snprintf(key, sizeof(key), "%s.weight", gguf_node_scope(g, n->orig_fc_ids[sl]));
                    uint32_t fl = TKM_ST_NONE; int hs = 0, r0 = 0, r1 = 0;
                    const GgufTensorEntry *te = resolve_gguf_tensor(gf, custom_map, num_map_entries, key, &fl, &hs, &r0, &r1);
                    if (!te) { ok = 0; break; }
                    if (!custom_map) fl |= TKM_ST_TRANSPOSE_2D;
                    if (!decode_gguf_2d_to_f32(gf, te, hs, r0, r1, in_dim, half_c, fl, r_hd, sl_buf)) { ok = 0; break; }
                    for (int k = 0; k < in_dim; k++) {
                        memcpy(h_W + (size_t)k * (size_t)out_dim + (size_t)(sl * half_c),
                               sl_buf + (size_t)k * (size_t)half_c, (size_t)half_c * sizeof(float));
                    }
                    loaded_count++;
                }
                free(sl_buf);
            } else if (n->op == OP_FC_QKV_FUSED && n->orig_fc_ids[0] >= 0 && n->orig_fc_ids[1] >= 0 && n->orig_fc_ids[2] >= 0) {
                int widths[3] = { n->q_c, n->k_c, n->v_c };
                int off = 0;
                for (int sl = 0; ok && sl < 3; sl++) {
                    float *sl_buf = (float*)malloc((size_t)in_dim * (size_t)widths[sl] * sizeof(float));
                    snprintf(key, sizeof(key), "%s.weight", gguf_node_scope(g, n->orig_fc_ids[sl]));
                    uint32_t fl = TKM_ST_NONE; int hs = 0, r0 = 0, r1 = 0;
                    const GgufTensorEntry *te = resolve_gguf_tensor(gf, custom_map, num_map_entries, key, &fl, &hs, &r0, &r1);
                    if (!te || !sl_buf) { free(sl_buf); ok = 0; break; }
                    if (!custom_map) fl |= TKM_ST_TRANSPOSE_2D;
                    if (!decode_gguf_2d_to_f32(gf, te, hs, r0, r1, in_dim, widths[sl], fl, r_hd, sl_buf)) {
                        free(sl_buf); ok = 0; break;
                    }
                    for (int k = 0; k < in_dim; k++) {
                        memcpy(h_W + (size_t)k * (size_t)out_dim + (size_t)off,
                               sl_buf + (size_t)k * (size_t)widths[sl], (size_t)widths[sl] * sizeof(float));
                    }
                    free(sl_buf);
                    off += widths[sl];
                    loaded_count++;
                }
            } else if (n->op == OP_CROSS_ATTN) {
                const char *sc = gguf_node_scope(g, nid);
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
                for (int p = 0; ok && p < 4; p++) {
                    snprintf(key, sizeof(key), "%s.%s", sc, sub_w[p]);
                    uint32_t fl = TKM_ST_NONE; int hs = 0, r0 = 0, r1 = 0;
                    const GgufTensorEntry *te = resolve_gguf_tensor(gf, custom_map, num_map_entries, key, &fl, &hs, &r0, &r1);
                    if (!te) { ok = 0; break; }
                    if (!custom_map) fl |= TKM_ST_TRANSPOSE_2D;
                    if (!decode_gguf_2d_to_f32(gf, te, hs, r0, r1, r_dims[p], c_dims[p], fl, 0, h_W + w_offs[p])) { ok = 0; break; }
                    loaded_count++;
                }
            } else {
                snprintf(key, sizeof(key), "%s.weight", gguf_node_scope(g, nid));
                uint32_t fl = TKM_ST_NONE; int hs = 0, r0 = 0, r1 = 0;
                const GgufTensorEntry *te = resolve_gguf_tensor(gf, custom_map, num_map_entries, key, &fl, &hs, &r0, &r1);
                if (!te) { ok = 0; }
                else {
                    if (!custom_map) {
                        if (n->op == OP_CONV)        fl |= TKM_ST_PERMUTE_CONV_OIHW;
                        else if (n->op == OP_CONV1D) fl |= TKM_ST_PERMUTE_CONV1D_OIK;
                        else if (n->op != OP_EMBEDDING && n->op != OP_POS_EMBED_2D) fl |= TKM_ST_TRANSPOSE_2D;
                    }
                    if (!decode_gguf_2d_to_f32(gf, te, hs, r0, r1, in_dim, out_dim, fl, r_hd, h_W)) ok = 0;
                    else loaded_count++;
                }
            }
        }

        if (ok && has_bias) {
            int bn = tkm_audit_get_node_bias_elems(rt, nid);
            if (bn <= 0) bn = n->C;
            h_bias = (float*)calloc((size_t)bn, sizeof(float));
            if (n->op == OP_CROSS_ATTN) {
                const char *sc = gguf_node_scope(g, nid);
                int hd  = n->head_dim > 0 ? n->head_dim : 64;
                int qh  = n->q_heads;
                int kvh = n->kv_heads > 0 ? n->kv_heads : qh;
                int Q_dim = qh * hd, KV_dim = kvh * hd;
                const char *sub_b[4] = { "q_proj.bias", "k_proj.bias", "v_proj.bias", "out_proj.bias" };
                int b_dims[4] = { Q_dim, KV_dim, KV_dim, n->C };
                int b_offs[4] = { 0, Q_dim, Q_dim + KV_dim, Q_dim + 2 * KV_dim };
                for (int p = 0; p < 4; p++) {
                    snprintf(key, sizeof(key), "%s.%s", sc, sub_b[p]);
                    uint32_t fl = TKM_ST_NONE; int hs = 0, r0 = 0, r1 = 0;
                    const GgufTensorEntry *te = resolve_gguf_tensor(gf, custom_map, num_map_entries, key, &fl, &hs, &r0, &r1);
                    if (te) {
                        decode_gguf_2d_to_f32(gf, te, hs, r0, r1, 1, b_dims[p], fl, 0, h_bias + b_offs[p]);
                        loaded_count++;
                    }
                }
            } else if (n->op == OP_QKNORM && n->q_c > 0 && n->orig_fc_ids[0] >= 0) {
                int widths[3] = { n->q_c, n->k_c, n->v_c };
                int qk_hd = (n->head_dim > 0) ? n->head_dim : 64;
                int off = 0;
                for (int sl = 0; sl < 3; sl++) {
                    int b_nid = n->orig_bias_ids[sl] >= 0 ? n->orig_bias_ids[sl] : n->orig_fc_ids[sl];
                    snprintf(key, sizeof(key), "%s.bias", gguf_node_scope(g, b_nid));
                    uint32_t fl = TKM_ST_NONE; int hs = 0, r0 = 0, r1 = 0;
                    const GgufTensorEntry *te = resolve_gguf_tensor(gf, custom_map, num_map_entries, key, &fl, &hs, &r0, &r1);
                    if (te) {
                        decode_gguf_2d_to_f32(gf, te, hs, r0, r1, 1, widths[sl], fl, qk_hd, h_bias + off);
                        loaded_count++;
                    }
                    off += widths[sl];
                }
            } else {
                snprintf(key, sizeof(key), "%s.bias", gguf_node_scope(g, nid));
                uint32_t fl = TKM_ST_NONE; int hs = 0, r0 = 0, r1 = 0;
                const GgufTensorEntry *te = resolve_gguf_tensor(gf, custom_map, num_map_entries, key, &fl, &hs, &r0, &r1);
                if (te) {
                    decode_gguf_2d_to_f32(gf, te, hs, r0, r1, 1, bn, fl, 0, h_bias);
                    loaded_count++;
                }
            }
        }

        if (ok && has_w_vec) {
            int C = n->C;
            h_wvec = (float*)calloc((size_t)C, sizeof(float));
            if (n->op == OP_QKNORM && n->q_c > 0 && n->has_qknorm &&
                n->left_nodes[0] >= 0 && n->right_nodes[0] >= 0) {
                int qk_hd = (n->head_dim > 0) ? n->head_dim : 64;
                snprintf(key, sizeof(key), "%s.weight", gguf_node_scope(g, n->left_nodes[0]));
                uint32_t fl = TKM_ST_NONE; int hs = 0, r0 = 0, r1 = 0;
                const GgufTensorEntry *teq = resolve_gguf_tensor(gf, custom_map, num_map_entries, key, &fl, &hs, &r0, &r1);
                if (!teq || !decode_gguf_2d_to_f32(gf, teq, hs, r0, r1, 1, n->q_c, fl, qk_hd, h_wvec)) ok = 0;
                else loaded_count++;
                snprintf(key, sizeof(key), "%s.weight", gguf_node_scope(g, n->right_nodes[0]));
                const GgufTensorEntry *tek = resolve_gguf_tensor(gf, custom_map, num_map_entries, key, &fl, &hs, &r0, &r1);
                if (!tek || !decode_gguf_2d_to_f32(gf, tek, hs, r0, r1, 1, n->k_c, fl, qk_hd, h_wvec + n->q_c)) ok = 0;
                else loaded_count++;
            } else {
                snprintf(key, sizeof(key), "%s.weight", gguf_node_scope(g, nid));
                uint32_t fl = TKM_ST_NONE; int hs = 0, r0 = 0, r1 = 0;
                const GgufTensorEntry *te = resolve_gguf_tensor(gf, custom_map, num_map_entries, key, &fl, &hs, &r0, &r1);
                if (!te || !decode_gguf_2d_to_f32(gf, te, hs, r0, r1, 1, C, fl, 0, h_wvec)) ok = 0;
                else loaded_count++;
            }
        }

        if (ok && has_beta) {
            int C = n->C;
            h_beta = (float*)calloc((size_t)C, sizeof(float));
            snprintf(key, sizeof(key), "%s.bias", gguf_node_scope(g, nid));
            uint32_t fl = TKM_ST_NONE; int hs = 0, r0 = 0, r1 = 0;
            const GgufTensorEntry *te = resolve_gguf_tensor(gf, custom_map, num_map_entries, key, &fl, &hs, &r0, &r1);
            if (te) {
                decode_gguf_2d_to_f32(gf, te, hs, r0, r1, 1, C, fl, 0, h_beta);
                loaded_count++;
            }
        }

        if (ok && (h_W || h_bias || h_wvec || h_beta)) {
            if (!tkm_audit_write_node_weights(rt, nid, h_W, h_bias, h_wvec, h_beta)) ok = 0;
        }
        free(h_W); free(h_bias); free(h_wvec); free(h_beta);
    }

    tkm_gguf_close(gf);
    if (!ok) {
        fprintf(stderr, "[TKM GGUF Error] Failed to map/decode all graph parameters from %s\n", gguf_path);
        return 0;
    }
    printf("  [TKM GGUF] Loaded %zu tensors from %s\n", loaded_count, gguf_path);
    return 1;
}

/* =========================================================================
   v12.3.0 Pure-C GGUF v3 Exporter (F16 / Q8_0 / Q4_0) with Optional LoRA Merge
   ========================================================================= */
typedef struct {
    char     name[224];
    int      n_dims;
    uint64_t ne[4];
    uint32_t ggml_type;
    uint8_t *data;
    size_t   nbytes;
    uint64_t offset;
} GgufExportTensor;

typedef struct {
    char     key[128];
    uint32_t vtype;
    char     sval[128];
    uint32_t u32;
    float    f32;
} GgufExportKv;

static int gguf_wr_u32(FILE *fp, uint32_t v) { return fwrite(&v, 4, 1, fp) == 1; }
static int gguf_wr_u64(FILE *fp, uint64_t v) { return fwrite(&v, 8, 1, fp) == 1; }
static int gguf_wr_f32(FILE *fp, float v)    { return fwrite(&v, 4, 1, fp) == 1; }
static int gguf_wr_str(FILE *fp, const char *s) {
    uint64_t len = s ? (uint64_t)strlen(s) : 0ULL;
    if (!gguf_wr_u64(fp, len)) return 0;
    if (len > 0 && fwrite(s, 1, (size_t)len, fp) != (size_t)len) return 0;
    return 1;
}

static void gguf_encode_row_q4_0(const float *src, size_t ne0, uint8_t *dst) {
    size_t nb = ne0 / 32;
    for (size_t b = 0; b < nb; b++) {
        const float *x = src + b * 32;
        float amax = 0.0f, vmax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float a = fabsf(x[j]);
            if (a > amax) { amax = a; vmax = x[j]; }
        }
        float d = vmax / -8.0f;
        uint16_t dh = gguf_f32_to_fp16(d);
        float d_q = gguf_fp16_to_f32(dh);
        float id = (d_q != 0.0f) ? (1.0f / d_q) : 0.0f;
        uint8_t *blk = dst + b * 18;
        memcpy(blk, &dh, 2);
        uint8_t *qs = blk + 2;
        for (int j = 0; j < 16; j++) {
            int q0 = (int)floorf(x[j] * id + 8.5f);
            int q1 = (int)floorf(x[j + 16] * id + 8.5f);
            if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
            qs[j] = (uint8_t)((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
        }
    }
}

static void gguf_encode_row_q8_0(const float *src, size_t ne0, uint8_t *dst) {
    size_t nb = ne0 / 32;
    for (size_t b = 0; b < nb; b++) {
        const float *x = src + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float a = fabsf(x[j]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        uint16_t dh = gguf_f32_to_fp16(d);
        float d_q = gguf_fp16_to_f32(dh);
        float id = (d_q != 0.0f) ? (1.0f / d_q) : 0.0f;
        uint8_t *blk = dst + b * 34;
        memcpy(blk, &dh, 2);
        int8_t *qs = (int8_t*)(blk + 2);
        for (int j = 0; j < 32; j++) {
            int q = (int)lrintf(x[j] * id);
            if (q < -127) q = -127; else if (q > 127) q = 127;
            qs[j] = (int8_t)q;
        }
    }
}

static int gguf_append_tensor(GgufExportTensor **arr, size_t *cnt, size_t *cap,
                              const char *name, int n_dims, const uint64_t ne[4],
                              uint32_t ggml_type, uint8_t *data, size_t nbytes) {
    if (*cnt >= *cap) {
        size_t nc = *cap ? (*cap * 2) : 64;
        GgufExportTensor *na = (GgufExportTensor*)realloc(*arr, nc * sizeof(GgufExportTensor));
        if (!na) { free(data); return 0; }
        *arr = na;
        *cap = nc;
    }
    GgufExportTensor *t = &(*arr)[(*cnt)++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->n_dims    = n_dims;
    for (int i = 0; i < n_dims; i++) t->ne[i] = ne[i];
    t->ggml_type = ggml_type;
    t->data      = data;
    t->nbytes    = nbytes;
    return 1;
}

static int gguf_append_2d_rows(GgufExportTensor **arr, size_t *cnt, size_t *cap,
                               const char *name, const float *rows_nk,
                               size_t n_rows, size_t ne0, TkmQuantType export_quant) {
    uint32_t gtype = GGML_TYPE_F16;
    if (export_quant == TKM_QUANT_W4A16 && (ne0 % 32 == 0))      gtype = GGML_TYPE_Q4_0;
    else if (export_quant == TKM_QUANT_W8A16 && (ne0 % 32 == 0)) gtype = GGML_TYPE_Q8_0;

    size_t row_bytes = ggml_row_bytes((int)gtype, ne0);
    size_t nbytes = n_rows * row_bytes;
    uint8_t *buf = (uint8_t*)malloc(nbytes > 0 ? nbytes : 1);
    if (!buf) return 0;

    for (size_t r = 0; r < n_rows; r++) {
        const float *src = rows_nk + r * ne0;
        uint8_t *dst = buf + r * row_bytes;
        if (gtype == GGML_TYPE_Q4_0) {
            gguf_encode_row_q4_0(src, ne0, dst);
        } else if (gtype == GGML_TYPE_Q8_0) {
            gguf_encode_row_q8_0(src, ne0, dst);
        } else {
            uint16_t *h = (uint16_t*)dst;
            for (size_t i = 0; i < ne0; i++) h[i] = gguf_f32_to_fp16(src[i]);
        }
    }
    uint64_t ne[4] = { (uint64_t)ne0, (uint64_t)n_rows, 1, 1 };
    return gguf_append_tensor(arr, cnt, cap, name, 2, ne, gtype, buf, nbytes);
}

static int gguf_append_1d_f32(GgufExportTensor **arr, size_t *cnt, size_t *cap,
                              const char *name, const float *vals, size_t len) {
    size_t nbytes = len * sizeof(float);
    uint8_t *buf = (uint8_t*)malloc(nbytes > 0 ? nbytes : 1);
    if (!buf) return 0;
    if (nbytes > 0) memcpy(buf, vals, nbytes);
    uint64_t ne[4] = { (uint64_t)len, 1, 1, 1 };
    return gguf_append_tensor(arr, cnt, cap, name, 1, ne, GGML_TYPE_F32, buf, nbytes);
}

static int gguf_merge_lora_f32(TkmRuntime *rt, int nid, float *h_W, int K, int N,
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

int tkm_save_gguf(TkmRuntime *rt, const char *path,
                  TkmQuantType export_quant, int merge_lora,
                  const TkmGgufExportMeta *meta) {
    if (!rt || !path) return 0;
    const TkmGraph *g = tkm_runtime_get_graph(rt);
    if (!g) return 0;

    GgufExportTensor *tensors = NULL;
    size_t tcnt = 0, tcap = 0;
    char key[224];
    int ok = 1;

    for (int nid = 1; nid < g->num_nodes && ok; nid++) {
        int has_W = 0, has_bias = 0, has_w_vec = 0, has_beta = 0, is_aliased_W = 0;
        if (!tkm_st_node_has_params(rt, nid, &has_W, &has_bias, &has_w_vec, &has_beta, &is_aliased_W))
            continue;
        const TkmNode *n = &g->nodes[nid];
        if (n->op == OP_MOE_FFN || n->op == OP_GATED_DELTANET || n->op == OP_CONV || n->op == OP_CONV1D) {
            continue; /* GGUF exporter targets standard dense LLM topologies */
        }

        int quant_type = 0, rt_gs = 0, q_in = 0, q_out = 0;
        tkm_st_node_quant_info(rt, nid, &quant_type, &rt_gs, &q_in, &q_out);
        int lora_r = 0, num_slices_lora = 0, lora_slice_n[3] = {0, 0, 0}, l_in = 0;
        float lora_alpha = 0.0f;
        tkm_st_node_lora_info(rt, nid, &lora_r, &lora_alpha, &num_slices_lora, lora_slice_n, &l_in);

        int in_dim = 0, out_dim = 0;
        tkm_audit_get_node_dims(rt, nid, &in_dim, &out_dim);
        int bn = has_bias ? tkm_audit_get_node_bias_elems(rt, nid) : 0;
        int C = n->C;

        int want_W     = (has_W && !is_aliased_W && in_dim > 0 && out_dim > 0);
        int want_bias  = (has_bias && bn > 0);
        int want_w_vec = (has_w_vec && C > 0);
        int want_beta  = (has_beta && C > 0);
        float *h_W     = want_W     ? (float*)malloc((size_t)in_dim * (size_t)out_dim * sizeof(float)) : NULL;
        float *h_bias  = want_bias  ? (float*)malloc((size_t)bn * sizeof(float)) : NULL;
        float *h_w_vec = want_w_vec ? (float*)malloc((size_t)C * sizeof(float)) : NULL;
        float *h_beta  = want_beta  ? (float*)malloc((size_t)C * sizeof(float)) : NULL;
        if ((want_W && !h_W) || (want_bias && !h_bias) || (want_w_vec && !h_w_vec) || (want_beta && !h_beta)) {
            free(h_W); free(h_bias); free(h_w_vec); free(h_beta);
            ok = 0;
            break;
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
            if (!gguf_merge_lora_f32(rt, nid, h_W, in_dim, out_dim, lora_r, lora_alpha, num_slices_lora, lora_slice_n)) {
                free(h_W); free(h_bias); free(h_w_vec); free(h_beta);
                ok = 0;
                break;
            }
        }

        if (h_W) {
            if (n->op == OP_EMBEDDING) {
                snprintf(key, sizeof(key), "%s.weight", gguf_node_scope(g, nid));
                if (!gguf_append_2d_rows(&tensors, &tcnt, &tcap, key, h_W, (size_t)in_dim, (size_t)out_dim, export_quant)) ok = 0;
            } else if (n->op == OP_FC_TWIN_FUSED && n->orig_fc_ids[0] >= 0 && n->orig_fc_ids[1] >= 0) {
                int half_c = out_dim / 2;
                float *tr = (float*)malloc((size_t)half_c * (size_t)in_dim * sizeof(float));
                if (!tr) ok = 0;
                for (int s = 0; s < 2 && ok; s++) {
                    int col0 = s * half_c;
                    for (int r = 0; r < half_c; r++)
                        for (int k = 0; k < in_dim; k++)
                            tr[(size_t)r * (size_t)in_dim + (size_t)k] = h_W[(size_t)k * (size_t)out_dim + (size_t)(col0 + r)];
                    snprintf(key, sizeof(key), "%s.weight", gguf_node_scope(g, n->orig_fc_ids[s]));
                    if (!gguf_append_2d_rows(&tensors, &tcnt, &tcap, key, tr, (size_t)half_c, (size_t)in_dim, export_quant)) ok = 0;
                }
                free(tr);
            } else if (n->op == OP_FC_QKV_FUSED && n->orig_fc_ids[0] >= 0 && n->orig_fc_ids[1] >= 0 && n->orig_fc_ids[2] >= 0) {
                int widths[3] = { n->q_c, n->k_c, n->v_c };
                int col0 = 0;
                for (int s = 0; s < 3 && ok; s++) {
                    float *tr = (float*)malloc((size_t)widths[s] * (size_t)in_dim * sizeof(float));
                    if (!tr) { ok = 0; break; }
                    for (int r = 0; r < widths[s]; r++)
                        for (int k = 0; k < in_dim; k++)
                            tr[(size_t)r * (size_t)in_dim + (size_t)k] = h_W[(size_t)k * (size_t)out_dim + (size_t)(col0 + r)];
                    snprintf(key, sizeof(key), "%s.weight", gguf_node_scope(g, n->orig_fc_ids[s]));
                    if (!gguf_append_2d_rows(&tensors, &tcnt, &tcap, key, tr, (size_t)widths[s], (size_t)in_dim, export_quant)) ok = 0;
                    free(tr);
                    col0 += widths[s];
                }
            } else {
                float *tr = (float*)malloc((size_t)out_dim * (size_t)in_dim * sizeof(float));
                if (!tr) ok = 0;
                else {
                    for (int r = 0; r < out_dim; r++)
                        for (int k = 0; k < in_dim; k++)
                            tr[(size_t)r * (size_t)in_dim + (size_t)k] = h_W[(size_t)k * (size_t)out_dim + (size_t)r];
                    snprintf(key, sizeof(key), "%s.weight", gguf_node_scope(g, nid));
                    if (!gguf_append_2d_rows(&tensors, &tcnt, &tcap, key, tr, (size_t)out_dim, (size_t)in_dim, export_quant)) ok = 0;
                    free(tr);
                }
            }
        }
        if (ok && h_bias) {
            if (n->op == OP_QKNORM && n->q_c > 0 && n->orig_fc_ids[0] >= 0) {
                int widths[3] = { n->q_c, n->k_c, n->v_c };
                int off = 0;
                for (int s = 0; s < 3 && ok; s++) {
                    int b_nid = n->orig_bias_ids[s] >= 0 ? n->orig_bias_ids[s] : n->orig_fc_ids[s];
                    snprintf(key, sizeof(key), "%s.bias", gguf_node_scope(g, b_nid));
                    if (!gguf_append_1d_f32(&tensors, &tcnt, &tcap, key, h_bias + off, (size_t)widths[s])) ok = 0;
                    off += widths[s];
                }
            } else {
                snprintf(key, sizeof(key), "%s.bias", gguf_node_scope(g, nid));
                if (!gguf_append_1d_f32(&tensors, &tcnt, &tcap, key, h_bias, (size_t)bn)) ok = 0;
            }
        }
        if (ok && h_w_vec) {
            if (n->op == OP_QKNORM && n->q_c > 0 && n->has_qknorm &&
                n->left_nodes[0] >= 0 && n->right_nodes[0] >= 0) {
                snprintf(key, sizeof(key), "%s.weight", gguf_node_scope(g, n->left_nodes[0]));
                if (!gguf_append_1d_f32(&tensors, &tcnt, &tcap, key, h_w_vec, (size_t)n->q_c)) ok = 0;
                snprintf(key, sizeof(key), "%s.weight", gguf_node_scope(g, n->right_nodes[0]));
                if (ok && !gguf_append_1d_f32(&tensors, &tcnt, &tcap, key, h_w_vec + n->q_c, (size_t)n->k_c)) ok = 0;
            } else {
                snprintf(key, sizeof(key), "%s.weight", gguf_node_scope(g, nid));
                if (!gguf_append_1d_f32(&tensors, &tcnt, &tcap, key, h_w_vec, (size_t)C)) ok = 0;
            }
        }
        if (ok && h_beta) {
            snprintf(key, sizeof(key), "%s.bias", gguf_node_scope(g, nid));
            if (!gguf_append_1d_f32(&tensors, &tcnt, &tcap, key, h_beta, (size_t)C)) ok = 0;
        }
        free(h_W); free(h_bias); free(h_w_vec); free(h_beta);
    }

    if (!ok) {
        for (size_t i = 0; i < tcnt; i++) free(tensors[i].data);
        free(tensors);
        return 0;
    }

    /* Build GGUF v3 metadata KVs */
    const char *arch = (meta && meta->arch && meta->arch[0]) ? meta->arch : "llama";
    GgufExportKv kvs[16];
    int nkvs = 0;
    snprintf(kvs[nkvs].key, sizeof(kvs[nkvs].key), "general.architecture");
    kvs[nkvs].vtype = GGUF_TYPE_STRING; snprintf(kvs[nkvs].sval, sizeof(kvs[nkvs].sval), "%s", arch); nkvs++;
    if (meta && meta->name && meta->name[0]) {
        snprintf(kvs[nkvs].key, sizeof(kvs[nkvs].key), "general.name");
        kvs[nkvs].vtype = GGUF_TYPE_STRING; snprintf(kvs[nkvs].sval, sizeof(kvs[nkvs].sval), "%s", meta->name); nkvs++;
    }
    snprintf(kvs[nkvs].key, sizeof(kvs[nkvs].key), "general.alignment");
    kvs[nkvs].vtype = GGUF_TYPE_UINT32; kvs[nkvs].u32 = 32u; nkvs++;
    snprintf(kvs[nkvs].key, sizeof(kvs[nkvs].key), "general.file_type");
    kvs[nkvs].vtype = GGUF_TYPE_UINT32;
    kvs[nkvs].u32 = (export_quant == TKM_QUANT_W4A16) ? 2u : ((export_quant == TKM_QUANT_W8A16) ? 7u : 1u);
    nkvs++;
    if (meta) {
        if (meta->context_length > 0) {
            snprintf(kvs[nkvs].key, sizeof(kvs[nkvs].key), "%s.context_length", arch);
            kvs[nkvs].vtype = GGUF_TYPE_UINT32; kvs[nkvs].u32 = (uint32_t)meta->context_length; nkvs++;
        }
        if (meta->embedding_length > 0) {
            snprintf(kvs[nkvs].key, sizeof(kvs[nkvs].key), "%s.embedding_length", arch);
            kvs[nkvs].vtype = GGUF_TYPE_UINT32; kvs[nkvs].u32 = (uint32_t)meta->embedding_length; nkvs++;
        }
        if (meta->block_count > 0) {
            snprintf(kvs[nkvs].key, sizeof(kvs[nkvs].key), "%s.block_count", arch);
            kvs[nkvs].vtype = GGUF_TYPE_UINT32; kvs[nkvs].u32 = (uint32_t)meta->block_count; nkvs++;
        }
        if (meta->head_count > 0) {
            snprintf(kvs[nkvs].key, sizeof(kvs[nkvs].key), "%s.attention.head_count", arch);
            kvs[nkvs].vtype = GGUF_TYPE_UINT32; kvs[nkvs].u32 = (uint32_t)meta->head_count; nkvs++;
        }
        if (meta->head_count_kv > 0) {
            snprintf(kvs[nkvs].key, sizeof(kvs[nkvs].key), "%s.attention.head_count_kv", arch);
            kvs[nkvs].vtype = GGUF_TYPE_UINT32; kvs[nkvs].u32 = (uint32_t)meta->head_count_kv; nkvs++;
        }
        if (meta->feed_forward_length > 0) {
            snprintf(kvs[nkvs].key, sizeof(kvs[nkvs].key), "%s.feed_forward_length", arch);
            kvs[nkvs].vtype = GGUF_TYPE_UINT32; kvs[nkvs].u32 = (uint32_t)meta->feed_forward_length; nkvs++;
        }
        if (meta->rms_norm_eps > 0.0f) {
            snprintf(kvs[nkvs].key, sizeof(kvs[nkvs].key), "%s.attention.layer_norm_rms_epsilon", arch);
            kvs[nkvs].vtype = GGUF_TYPE_FLOAT32; kvs[nkvs].f32 = meta->rms_norm_eps; nkvs++;
        }
        if (meta->rope_freq_base > 0.0f) {
            snprintf(kvs[nkvs].key, sizeof(kvs[nkvs].key), "%s.rope.freq_base", arch);
            kvs[nkvs].vtype = GGUF_TYPE_FLOAT32; kvs[nkvs].f32 = meta->rope_freq_base; nkvs++;
        }
    }

    uint64_t cur_off = 0;
    for (size_t i = 0; i < tcnt; i++) {
        cur_off = (cur_off + 31ULL) & ~31ULL;
        tensors[i].offset = cur_off;
        cur_off += (uint64_t)tensors[i].nbytes;
    }

    FILE *fp = fopen(path, "wb");
    if (!fp) ok = 0;
    if (ok) {
        const char magic[4] = {'G', 'G', 'U', 'F'};
        if (fwrite(magic, 1, 4, fp) != 4 ||
            !gguf_wr_u32(fp, 3u) ||
            !gguf_wr_u64(fp, (uint64_t)tcnt) ||
            !gguf_wr_u64(fp, (uint64_t)nkvs)) ok = 0;
    }
    for (int i = 0; i < nkvs && ok; i++) {
        if (!gguf_wr_str(fp, kvs[i].key) || !gguf_wr_u32(fp, kvs[i].vtype)) { ok = 0; break; }
        if (kvs[i].vtype == GGUF_TYPE_STRING)       ok = gguf_wr_str(fp, kvs[i].sval);
        else if (kvs[i].vtype == GGUF_TYPE_UINT32)  ok = gguf_wr_u32(fp, kvs[i].u32);
        else if (kvs[i].vtype == GGUF_TYPE_FLOAT32) ok = gguf_wr_f32(fp, kvs[i].f32);
    }
    for (size_t i = 0; i < tcnt && ok; i++) {
        if (!gguf_wr_str(fp, tensors[i].name) || !gguf_wr_u32(fp, (uint32_t)tensors[i].n_dims)) { ok = 0; break; }
        for (int d = 0; d < tensors[i].n_dims && ok; d++) ok = gguf_wr_u64(fp, tensors[i].ne[d]);
        if (ok && (!gguf_wr_u32(fp, tensors[i].ggml_type) || !gguf_wr_u64(fp, tensors[i].offset))) ok = 0;
    }
    if (ok) {
        uint8_t zeros[32] = {0};
        long pos = ftell(fp);
        size_t pad = (pos >= 0) ? ((32u - ((size_t)pos & 31u)) & 31u) : 0u;
        if (pad > 0 && fwrite(zeros, 1, pad, fp) != pad) ok = 0;
        uint64_t written_rel = 0;
        for (size_t i = 0; i < tcnt && ok; i++) {
            if (tensors[i].offset > written_rel) {
                size_t gap = (size_t)(tensors[i].offset - written_rel);
                if (fwrite(zeros, 1, gap, fp) != gap) { ok = 0; break; }
                written_rel += gap;
            }
            if (tensors[i].nbytes > 0 && fwrite(tensors[i].data, 1, tensors[i].nbytes, fp) != tensors[i].nbytes) {
                ok = 0;
                break;
            }
            written_rel += tensors[i].nbytes;
        }
    }
    if (fp) fclose(fp);
    for (size_t i = 0; i < tcnt; i++) free(tensors[i].data);
    free(tensors);
    if (ok) {
        printf("  [TKM GGUF] Exported %zu tensors to '%s' (quant=%d, merge_lora=%d)\n",
               tcnt, path, (int)export_quant, merge_lora);
    }
    return ok;
}
