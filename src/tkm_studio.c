// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/*
 * src/tkm_studio.c -- Zero-Dependency Pure-C Local Web Studio Server & JSON API
 *
 * Serves an embedded single-page HTML5/JS/Canvas UI (tkm_studio_ui.h) and
 * exposes JSON endpoints for:
 *   - GET  /api/info            GPU/CUDA environment & engine metadata
 *   - GET  /api/ops             Full operator registry with paper citations
 *   - POST /api/formula/analyze Symbolic auto-diff, DAG CSE CUDA, curves & Richardson gradcheck
 *   - POST /api/graph/compile   Safe DSL parse, fusion, liveness arena & CUDA codegen
 *   - POST /api/graph/bench     Live GPU NVRTC compile + execution benchmark
 */

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
typedef SOCKET tkm_sock_t;
#define TKM_INVALID_SOCK INVALID_SOCKET
#define TKM_CLOSE_SOCK(s) closesocket(s)
#else
#include <sys/types.h>
#include <sys/socket.h>
#include <sys/select.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <errno.h>
#include <time.h>
typedef int tkm_sock_t;
#define TKM_INVALID_SOCK (-1)
#define TKM_CLOSE_SOCK(s) close(s)
#endif

#include "tkm.h"
#include "tkm_formula.h"
#include "tkm_studio.h"
#include "tkm_studio_ui.h"

#include <cuda_runtime.h>
#include "tkm_measure.h"
#include <float.h>
#include <ctype.h>
#include <math.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TKM_STUDIO_VERSION      TKM_VERSION_STR
#define TKM_STUDIO_MAX_REQ_BODY (256 * 1024)
#define TKM_STUDIO_MAX_HDR_LEN  (16 * 1024)

/* =========================================================================
   1. Monotonic Timer & Graceful Stop Signal
   ========================================================================= */
static volatile sig_atomic_t g_studio_stop = 0;

static void studio_on_sigint(int sig) {
    (void)sig;
    g_studio_stop = 1;
}

static double studio_time_ms(void) {
#ifdef _WIN32
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
#endif
}

/* =========================================================================
   2. Dynamic String / JSON Builder
   ========================================================================= */
typedef struct {
    char  *data;
    size_t len;
    size_t cap;
    int    oom;
} StudioBuf;

static void sb_init(StudioBuf *b, size_t init_cap) {
    b->cap = init_cap > 64 ? init_cap : 64;
    b->data = (char *)malloc(b->cap);
    b->len = 0;
    b->oom = (b->data == NULL);
    if (b->data) b->data[0] = '\0';
}

static void sb_free(StudioBuf *b) {
    free(b->data);
    b->data = NULL;
    b->len = b->cap = 0;
}

static int sb_reserve(StudioBuf *b, size_t extra) {
    if (b->oom) return 0;
    if (b->len + extra + 1 <= b->cap) return 1;
    size_t ncap = b->cap ? b->cap * 2 : 256;
    while (ncap < b->len + extra + 1) {
        if (ncap > (size_t)128 * 1024 * 1024) { b->oom = 1; return 0; }
        ncap *= 2;
    }
    char *nb = (char *)realloc(b->data, ncap);
    if (!nb) { b->oom = 1; return 0; }
    b->data = nb;
    b->cap = ncap;
    return 1;
}

static void sb_append_n(StudioBuf *b, const char *s, size_t n) {
    if (!s || n == 0 || !sb_reserve(b, n)) return;
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
}

static void sb_append(StudioBuf *b, const char *s) {
    if (s) sb_append_n(b, s, strlen(s));
}

static void sb_append_char(StudioBuf *b, char c) {
    if (!sb_reserve(b, 1)) return;
    b->data[b->len++] = c;
    b->data[b->len] = '\0';
}

static void sb_printf(StudioBuf *b, const char *fmt, ...) {
    if (b->oom) return;
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need <= 0 || !sb_reserve(b, (size_t)need)) {
        va_end(ap2);
        return;
    }
    vsnprintf(b->data + b->len, (size_t)need + 1, fmt, ap2);
    va_end(ap2);
    b->len += (size_t)need;
}

static void sb_json_str(StudioBuf *b, const char *s) {
    sb_append_char(b, '"');
    if (s) {
        for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
            unsigned char c = *p;
            switch (c) {
                case '"':  sb_append_n(b, "\\\"", 2); break;
                case '\\': sb_append_n(b, "\\\\", 2); break;
                case '\b': sb_append_n(b, "\\b", 2);  break;
                case '\f': sb_append_n(b, "\\f", 2);  break;
                case '\n': sb_append_n(b, "\\n", 2);  break;
                case '\r': sb_append_n(b, "\\r", 2);  break;
                case '\t': sb_append_n(b, "\\t", 2);  break;
                default:
                    if (c < 0x20) sb_printf(b, "\\u%04x", (unsigned int)c);
                    else          sb_append_char(b, (char)c);
                    break;
            }
        }
    }
    sb_append_char(b, '"');
}

static void sb_json_num(StudioBuf *b, double v) {
    if (!isfinite(v)) sb_append(b, "null");
    else              sb_printf(b, "%.10g", v);
}

static void sb_append_c_float(StudioBuf *sb, double v) {
    if (!isfinite(v)) v = 0.0;
    char tmp[64];
    snprintf(tmp, sizeof(tmp), "%.6g", v);
    sb_append(sb, tmp);
    if (!strchr(tmp, '.') && !strchr(tmp, 'e') && !strchr(tmp, 'E')) {
        sb_append(sb, ".0");
    }
    sb_append_char(sb, 'f');
}

/* =========================================================================
   3. Minimal Safe JSON Object Extractor (Zero External Dependencies)
   ========================================================================= */
static const char *json_skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static const char *json_skip_string(const char *p, const char *end) {
    if (p >= end || *p != '"') return NULL;
    p++;
    while (p < end) {
        if (*p == '\\') {
            if (p + 1 >= end) return NULL;
            p += 2;
            continue;
        }
        if (*p == '"')  return p + 1;
        p++;
    }
    return NULL;
}

static const char *json_skip_value(const char *p, const char *end, int depth) {
    if (depth > 32) return NULL;
    p = json_skip_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') return json_skip_string(p, end);
    if (*p == '{' || *p == '[') {
        char close_ch = (*p == '{') ? '}' : ']';
        p++;
        p = json_skip_ws(p, end);
        if (p < end && *p == close_ch) return p + 1;
        while (p < end) {
            if (close_ch == '}') {
                p = json_skip_ws(p, end);
                p = json_skip_string(p, end);
                if (!p) return NULL;
                p = json_skip_ws(p, end);
                if (p >= end || *p != ':') return NULL;
                p++;
            }
            p = json_skip_value(p, end, depth + 1);
            if (!p) return NULL;
            p = json_skip_ws(p, end);
            if (p >= end) return NULL;
            if (*p == ',') { p++; continue; }
            if (*p == close_ch) return p + 1;
            return NULL;
        }
        return NULL;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' &&
           *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') {
        p++;
    }
    return p;
}

/* Locate the raw value pointer for a top-level key in a JSON object */
static const char *json_find_key(const char *json, size_t len, const char *key) {
    if (!json || !key) return NULL;
    const char *p = json;
    const char *end = json + len;
    size_t klen = strlen(key);
    p = json_skip_ws(p, end);
    if (p >= end || *p != '{') return NULL;
    p++;
    while (p < end) {
        p = json_skip_ws(p, end);
        if (p >= end || *p == '}') return NULL;
        if (*p != '"') return NULL;
        const char *ks = p + 1;
        const char *ke = json_skip_string(p, end);
        if (!ke) return NULL;
        size_t cur_klen = (size_t)((ke - 1) - ks);
        p = json_skip_ws(ke, end);
        if (p >= end || *p != ':') return NULL;
        p = json_skip_ws(p + 1, end);
        if (cur_klen == klen && memcmp(ks, key, klen) == 0) {
            return p;
        }
        p = json_skip_value(p, end, 0);
        if (!p) return NULL;
        p = json_skip_ws(p, end);
        if (p < end && *p == ',') p++;
    }
    return NULL;
}

static int json_hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

/* Extract a heap-allocated unescaped string for top-level `key`, or NULL if absent/non-string. */
static char *json_get_string_alloc(const char *json, size_t len, const char *key) {
    const char *end = json + len;
    const char *v = json_find_key(json, len, key);
    if (!v || v >= end || *v != '"') return NULL;
    v++;
    StudioBuf sb;
    sb_init(&sb, 128);
    while (v < end && *v != '"') {
        if (*v == '\\' && v + 1 < end) {
            v++;
            switch (*v) {
                case '"':  sb_append_char(&sb, '"');  break;
                case '\\': sb_append_char(&sb, '\\'); break;
                case '/':  sb_append_char(&sb, '/');  break;
                case 'b':  sb_append_char(&sb, '\b'); break;
                case 'f':  sb_append_char(&sb, '\f'); break;
                case 'n':  sb_append_char(&sb, '\n'); break;
                case 'r':  sb_append_char(&sb, '\r'); break;
                case 't':  sb_append_char(&sb, '\t'); break;
                case 'u':
                    if (v + 4 < end) {
                        int h0 = json_hex_val(v[1]), h1 = json_hex_val(v[2]);
                        int h2 = json_hex_val(v[3]), h3 = json_hex_val(v[4]);
                        if (h0 >= 0 && h1 >= 0 && h2 >= 0 && h3 >= 0) {
                            unsigned int cp = (unsigned int)((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                            if (cp < 0x80) {
                                sb_append_char(&sb, (char)cp);
                            } else if (cp < 0x800) {
                                sb_append_char(&sb, (char)(0xC0 | (cp >> 6)));
                                sb_append_char(&sb, (char)(0x80 | (cp & 0x3F)));
                            } else {
                                sb_append_char(&sb, (char)(0xE0 | (cp >> 12)));
                                sb_append_char(&sb, (char)(0x80 | ((cp >> 6) & 0x3F)));
                                sb_append_char(&sb, (char)(0x80 | (cp & 0x3F)));
                            }
                            v += 4;
                        }
                    }
                    break;
                default:
                    sb_append_char(&sb, *v);
                    break;
            }
            v++;
        } else {
            sb_append_char(&sb, *v++);
        }
    }
    if (v >= end || *v != '"') { sb_free(&sb); return NULL; }
    if (sb.oom) { sb_free(&sb); return NULL; }
    return sb.data;
}

static int json_get_double(const char *json, size_t len, const char *key, double *out) {
    const char *end = json + len;
    const char *v = json_find_key(json, len, key);
    if (!v || v >= end) return 0;
    char tmp[64];
    size_t i = 0;
    while (v + i < end && i + 1 < sizeof(tmp) &&
           (isdigit((unsigned char)v[i]) || v[i] == '-' || v[i] == '+' ||
            v[i] == '.' || v[i] == 'e' || v[i] == 'E')) {
        tmp[i] = v[i];
        i++;
    }
    if (i == 0) return 0;
    tmp[i] = '\0';
    char *ep = NULL;
    double val = strtod(tmp, &ep);
    const char *tail = json_skip_ws(v + i, end);
    if (!ep || ep == tmp || *ep || !isfinite(val) ||
        tail == end || (*tail != ',' && *tail != '}')) return 0;
    *out = val;
    return 1;
}

static int json_get_int(const char *json, size_t len, const char *key, int *out) {
    double d = 0.0;
    if (!json_get_double(json, len, key, &d)) return 0;
    *out = (int)d;
    return 1;
}

static int json_get_bool(const char *json, size_t len, const char *key, int *out) {
    const char *end = json + len;
    const char *v = json_find_key(json, len, key);
    if (!v || v >= end) return 0;
    if (end - v >= 4 && memcmp(v, "true", 4) == 0)  { *out = 1; return 1; }
    if (end - v >= 5 && memcmp(v, "false", 5) == 0) { *out = 0; return 1; }
    int iv = 0;
    if (json_get_int(json, len, key, &iv)) { *out = (iv != 0); return 1; }
    return 0;
}

/* =========================================================================
   4. Helper Utilities
   ========================================================================= */
static const char *cat_name(TkmOpCat c) {
    switch (c) {
        case CAT_ANCHOR:  return "Anchor";
        case CAT_NORM:    return "Norm";
        case CAT_FLUID:   return "Fluid";
        case CAT_SPATIAL: return "Spatial";
        case CAT_COORD:   return "Coord";
        default:          return "Other";
    }
}

static int graph_has_loss_sink(const TkmGraph *g) {
    for (int i = 0; i < g->num_nodes; i++) {
        if (!g->nodes[i].dead &&
            (g->nodes[i].op == OP_SOFTMAX_CE ||
             g->nodes[i].op == OP_SOFTMAX_FOCAL ||
             g->nodes[i].op == OP_SOFTMAX_MSE ||
             g->nodes[i].op == OP_MSE_LOSS)) {
            return 1;
        }
    }
    return 0;
}

static void sanitize_op_ident(const char *raw, char *out, size_t cap) {
    size_t j = 0;
    if (raw) {
        for (size_t i = 0; raw[i] && j + 1 < cap; i++) {
            unsigned char c = (unsigned char)raw[i];
            if (j == 0) {
                if (isalpha(c) || c == '_') out[j++] = (char)c;
            } else {
                if (isalnum(c) || c == '_') out[j++] = (char)c;
            }
        }
    }
    if (j == 0) snprintf(out, cap, "MyOp");
    else        out[j] = '\0';
}

static int studio_return_json(StudioBuf *sb, int status,
                              const char **out_ct, char **out_body, size_t *out_len) {
    *out_ct = "application/json; charset=utf-8";
    if (sb->oom || !sb->data) {
        sb_free(sb);
        const char *oom_msg = "{\"ok\":false,\"error\":\"Out of host memory.\"}";
        *out_len = strlen(oom_msg);
        *out_body = (char *)malloc(*out_len + 1);
        if (*out_body) memcpy(*out_body, oom_msg, *out_len + 1);
        return 500;
    }
    *out_body = sb->data;
    *out_len = sb->len;
    return status;
}

/* =========================================================================
   5. API Handlers
   ========================================================================= */
static int handle_api_info(int auth_required, const char **out_ct, char **out_body, size_t *out_len) {
    StudioBuf sb;
    sb_init(&sb, 512);

    TkmDoctorReport rep;
    (void)tkm_diagnose_env(&rep);
    int has_gpu = (rep.driver_ok && rep.gpu_count > 0);
    const char *gpu_name = (has_gpu && rep.gpu_name[0])
                         ? rep.gpu_name
                         : "No CUDA GPU detected (CPU / Headless mode)";

    int fusion_rules = 0;
    (void)tkm_get_fusion_rules(&fusion_rules);

    char nvrtc_ver[32];
    snprintf(nvrtc_ver, sizeof(nvrtc_ver), "%d.%d", rep.nvrtc_major, rep.nvrtc_minor);

    sb_append(&sb, "{\"ok\":true,\"version\":");
    sb_json_str(&sb, TKM_STUDIO_VERSION);
    sb_printf(&sb, ",\"cuda_runtime_version\":%d,\"cuda_driver_version\":%d,\"nvrtc_version\":",
              rep.cuda_runtime_version, rep.cuda_driver_version);
    sb_json_str(&sb, nvrtc_ver);
    sb_printf(&sb, ",\"has_gpu\":%s,\"gpu_count\":%d,\"gpu_name\":",
              has_gpu ? "true" : "false", has_gpu ? rep.gpu_count : 0);
    sb_json_str(&sb, gpu_name);
    sb_printf(&sb, ",\"sm_major\":%d,\"sm_minor\":%d,\"sm_count\":%d",
              rep.sm_major, rep.sm_minor, rep.sm_count);
    sb_printf(&sb, ",\"vram_total_mb\":%.1f,\"vram_free_mb\":%.1f",
              rep.vram_total_mb, rep.vram_free_mb);
    sb_printf(&sb, ",\"spec_count\":%d,\"fusion_rule_count\":%d,\"auth_required\":%s}",
              tkm_get_spec_count(), fusion_rules, auth_required ? "true" : "false");

    return studio_return_json(&sb, 200, out_ct, out_body, out_len);
}

static int handle_api_ops(const char **out_ct, char **out_body, size_t *out_len) {
    StudioBuf sb;
    sb_init(&sb, 8192);
    sb_append(&sb, "{\"ok\":true,\"ops\":[");

    int total = tkm_get_spec_count();
    int first = 1;
    for (int i = 0; i < total; i++) {
        const TkmOpSpec *s = tkm_find_spec_by_index(i);
        if (!s || s->op == OP_NONE || s->op == OP_INPUT) continue;
        if (!first) sb_append_char(&sb, ',');
        first = 0;

        sb_append(&sb, "{\"name\":");
        sb_json_str(&sb, s->dsl_name);
        sb_append(&sb, ",\"category\":");
        sb_json_str(&sb, (s->op == OP_USER_FLUID) ? "Formula" : cat_name(s->cat));
        sb_printf(&sb, ",\"has_weight\":%s,\"default_fval\":",
                  (s->res_flags & RES_PARAM_WEIGHT) ? "true" : "false");
        sb_json_num(&sb, (double)s->default_fval);
        sb_printf(&sb, ",\"is_formula\":%s,\"fwd_expr\":",
                  s->fwd_expr ? "true" : "false");
        if (s->fwd_expr) sb_json_str(&sb, s->fwd_expr);
        else             sb_append(&sb, "null");
        sb_append(&sb, ",\"citation\":");
        if (s->citation) sb_json_str(&sb, s->citation);
        else             sb_append(&sb, "null");
        sb_append_char(&sb, '}');
    }
    sb_append(&sb, "]}");
    return studio_return_json(&sb, 200, out_ct, out_body, out_len);
}

static int handle_api_formula_analyze(const char *body, size_t len,
                                      const char **out_ct, char **out_body, size_t *out_len) {
    StudioBuf sb;
    sb_init(&sb, 8192);

    char *expr = json_get_string_alloc(body, len, "expr");
    if (!expr || !expr[0]) {
        free(expr);
        sb_append(&sb, "{\"ok\":false,\"error\":\"Missing 'expr' formula string.\"}");
        return studio_return_json(&sb, 400, out_ct, out_body, out_len);
    }

    char *raw_name = json_get_string_alloc(body, len, "name");
    char op_name[64];
    sanitize_op_ident(raw_name, op_name, sizeof(op_name));
    free(raw_name);

    char *raw_mode = json_get_string_alloc(body, len, "mode");
    const char *mode = (raw_mode && raw_mode[0]) ? raw_mode : "pointwise";

    double w_val = 1.0, fval = 1.0, xmin = -4.0, xmax = 4.0;
    int has_w = 0, samples = 201;
    json_get_double(body, len, "w", &w_val);
    json_get_double(body, len, "fval", &fval);
    json_get_double(body, len, "xmin", &xmin);
    json_get_double(body, len, "xmax", &xmax);
    json_get_bool(body, len, "has_w", &has_w);
    json_get_int(body, len, "samples", &samples);

    if (samples < 16) samples = 16;
    if (samples > 512) samples = 512;
    if (xmax <= xmin) { xmin = -4.0; xmax = 4.0; }

    /* Configure variable table & default fixed values by Hook mode */
    const char *vnames[TKM_FORMULA_MAX_VARS];
    double base_vals[TKM_FORMULA_MAX_VARS];
    int n_vars = 0;
    int primary_idx = 0;
    int w_idx = -1;
    int diff_all_data = 0;
    if (!strcmp(mode, "epilogue")) {
        vnames[0] = "g"; base_vals[0] = 0.0;
        vnames[1] = "u"; base_vals[1] = 0.7;
        vnames[2] = "r"; base_vals[2] = 0.3;
        n_vars = 3; diff_all_data = 1;
        if (has_w) { vnames[3] = "w"; base_vals[3] = w_val; w_idx = 3; n_vars = 4; }
    } else if (!strcmp(mode, "attn_score") || !strcmp(mode, "attn_norm")) {
        vnames[0] = "s";   base_vals[0] = 0.0;
        vnames[1] = "q";   base_vals[1] = 8.0;
        vnames[2] = "k";   base_vals[2] = 3.0;
        vnames[3] = "h";   base_vals[3] = 1.0;
        vnames[4] = "nh";  base_vals[4] = 8.0;
        vnames[5] = "seq"; base_vals[5] = 64.0;
        n_vars = 6;
        if (has_w) { vnames[6] = "w"; base_vals[6] = w_val; w_idx = 6; n_vars = 7; }
    } else if (!strcmp(mode, "attn_mask")) {
        vnames[0] = "q";   base_vals[0] = 0.0;
        vnames[1] = "k";   base_vals[1] = 0.0;
        vnames[2] = "h";   base_vals[2] = 0.0;
        vnames[3] = "nh";  base_vals[3] = 8.0;
        vnames[4] = "seq"; base_vals[4] = 64.0;
        n_vars = 5; has_w = 0;
    } else if (!strcmp(mode, "ssm_decay")) {
        vnames[0] = "a"; base_vals[0] = 0.0;
        n_vars = 1;
        if (has_w) { vnames[1] = "w"; base_vals[1] = w_val; w_idx = 1; n_vars = 2; }
    } else if (!strcmp(mode, "ssm_state")) {
        vnames[0] = "s"; base_vals[0] = 0.0;
        vnames[1] = "k"; base_vals[1] = 0.5;
        vnames[2] = "v"; base_vals[2] = 0.8;
        vnames[3] = "u"; base_vals[3] = 0.2;
        vnames[4] = "g"; base_vals[4] = 0.9;
        vnames[5] = "b"; base_vals[5] = 0.4;
        n_vars = 6; has_w = 0; diff_all_data = 1;
    } else {
        mode = "pointwise";
        vnames[0] = "x"; base_vals[0] = 0.0;
        vnames[1] = "w"; base_vals[1] = w_val;
        w_idx = 1; n_vars = 2;
    }
    const char *pvar = vnames[primary_idx];

    /* Validate syntax */
    char err_buf[256] = "";
    if (!tkm_formula_validate_vars(expr, vnames, n_vars, err_buf, sizeof(err_buf))) {
        sb_append(&sb, "{\"ok\":false,\"error\":");
        sb_json_str(&sb, err_buf[0] ? err_buf : "Invalid formula syntax.");
        sb_append_char(&sb, '}');
        free(raw_mode); free(expr);
        return studio_return_json(&sb, 200, out_ct, out_body, out_len);
    }

    /* Symbolic differentiation w.r.t. primary variable & optional w / extra inputs */
    char *bwd_x = tkm_formula_diff_vars_string(expr, vnames, n_vars, pvar, err_buf, sizeof(err_buf));
    if (!bwd_x) {
        sb_append(&sb, "{\"ok\":false,\"error\":");
        sb_json_str(&sb, err_buf[0] ? err_buf : "Symbolic differentiation failed.");
        sb_append_char(&sb, '}');
        free(raw_mode); free(expr);
        return studio_return_json(&sb, 200, out_ct, out_body, out_len);
    }

    char *bwd_w = NULL;
    if (has_w && w_idx >= 0) {
        bwd_w = tkm_formula_diff_vars_string(expr, vnames, n_vars, "w", err_buf, sizeof(err_buf));
        if (!bwd_w) {
            sb_append(&sb, "{\"ok\":false,\"error\":");
            sb_json_str(&sb, err_buf[0] ? err_buf : "Symbolic differentiation w.r.t. w failed.");
            sb_append_char(&sb, '}');
            free(bwd_x); free(raw_mode); free(expr);
            return studio_return_json(&sb, 200, out_ct, out_body, out_len);
        }
    }

    /* Extra partial derivatives for multi-var modes */
    char *partials[TKM_FORMULA_MAX_VARS];
    for (int i = 0; i < TKM_FORMULA_MAX_VARS; i++) partials[i] = NULL;
    partials[0] = bwd_x;
    if (diff_all_data) {
        for (int i = 1; i < n_vars; i++) {
            if (i == w_idx) continue;
            partials[i] = tkm_formula_diff_vars_string(expr, vnames, n_vars, vnames[i], NULL, 0);
        }
    }

    /* DAG CSE CUDA previews */
    const char *fwd_e[1] = { expr };
    const char *fwd_d[1] = { "val" };
    const char *fwd_a[1] = { "=" };
    char *cuda_fwd = tkm_formula_emit_cuda_vars_cse(fwd_e, fwd_d, fwd_a, 1, vnames, vnames, n_vars, "    ");

    const char *bwd_e[TKM_FORMULA_MAX_STMTS];
    const char *bwd_d[TKM_FORMULA_MAX_STMTS];
    const char *bwd_a[TKM_FORMULA_MAX_STMTS];
    char dst_buf[TKM_FORMULA_MAX_STMTS][24];
    int nb = 0;
    if (has_w && bwd_w) {
        bwd_e[nb] = bwd_w; bwd_d[nb] = "dw"; bwd_a[nb] = "+= grad *"; nb++;
    }
    if (diff_all_data) {
        for (int i = 0; i < n_vars && nb < TKM_FORMULA_MAX_STMTS; i++) {
            if (i == w_idx || !partials[i]) continue;
            snprintf(dst_buf[nb], sizeof(dst_buf[nb]), "d_%s", vnames[i]);
            bwd_e[nb] = partials[i]; bwd_d[nb] = dst_buf[nb]; bwd_a[nb] = "= grad *"; nb++;
        }
    } else {
        bwd_e[nb] = bwd_x; bwd_d[nb] = "grad"; bwd_a[nb] = "*="; nb++;
    }
    char *cuda_bwd = tkm_formula_emit_cuda_vars_cse(bwd_e, bwd_d, bwd_a, nb, vnames, vnames, n_vars, "    ");

    /* Build JSON response */
    sb_append(&sb, "{\"ok\":true,\"mode\":");
    sb_json_str(&sb, mode);
    sb_append(&sb, ",\"primary_var\":");
    sb_json_str(&sb, pvar);
    sb_append(&sb, ",\"name\":");
    sb_json_str(&sb, op_name);
    sb_append(&sb, ",\"expr\":");
    sb_json_str(&sb, expr);
    sb_append(&sb, ",\"bwd_x\":");
    sb_json_str(&sb, bwd_x);
    sb_append(&sb, ",\"bwd_w\":");
    if (bwd_w) sb_json_str(&sb, bwd_w);
    else       sb_append(&sb, "null");
    sb_append(&sb, ",\"partials\":[");
    int pcnt = 0;
    for (int i = 0; i < n_vars; i++) {
        const char *pe = (i == w_idx) ? bwd_w : partials[i];
        if (!pe) continue;
        if (pcnt++ > 0) sb_append_char(&sb, ',');
        sb_append(&sb, "{\"var\":");
        sb_json_str(&sb, vnames[i]);
        sb_append(&sb, ",\"expr\":");
        sb_json_str(&sb, pe);
        sb_append_char(&sb, '}');
    }
    sb_append(&sb, "],\"cuda_fwd\":");
    sb_json_str(&sb, cuda_fwd ? cuda_fwd : "");
    sb_append(&sb, ",\"cuda_bwd\":");
    sb_json_str(&sb, cuda_bwd ? cuda_bwd : "");

    /* Ready-to-copy DSL & C API snippets */
    StudioBuf dsl_snip, c_snip;
    sb_init(&dsl_snip, 256);
    sb_init(&c_snip, 256);
    sb_printf(&dsl_snip, "defop %s(", op_name);
    int d_n = 0;
    for (int i = 0; i < n_vars; i++) {
        if (i == w_idx && !has_w) continue;
        if (d_n++ > 0) sb_append(&dsl_snip, ", ");
        if (i == w_idx) sb_printf(&dsl_snip, "w=%.6g", w_val);
        else            sb_append(&dsl_snip, vnames[i]);
    }
    sb_printf(&dsl_snip, ") = %s", expr);
    if (!strcmp(mode, "attn_score"))
        sb_printf(&dsl_snip, "\n# Usage: GQA(q=8, kv=2, d=64, score=%s)", op_name);
    else if (!strcmp(mode, "attn_mask"))
        sb_printf(&dsl_snip, "\n# Usage: GQA(q=8, kv=2, d=64, mask=%s)", op_name);
    else if (!strcmp(mode, "attn_norm"))
        sb_printf(&dsl_snip, "\n# Usage: GQA(q=8, kv=2, d=64, attn_norm=%s)", op_name);
    else if (!strcmp(mode, "ssm_decay"))
        sb_printf(&dsl_snip, "\n# Usage: GatedDeltaNet(heads=4, d=32, decay=%s)", op_name);
    else if (!strcmp(mode, "ssm_state"))
        sb_printf(&dsl_snip, "\n# Usage: GatedDeltaNet(heads=4, d=32, state_update=%s)", op_name);
    else if (!strcmp(mode, "epilogue"))
        sb_printf(&dsl_snip, "\n# Usage: { gate: FC(128); up: FC(128); skip: Identity } -> %s", op_name);

    if (!strcmp(mode, "pointwise")) {
        sb_printf(&c_snip, "tkm_register_formula_op(\"%s\", \"%s\", NULL, NULL, %d, ", op_name, expr, has_w ? 1 : 0);
        sb_append_c_float(&c_snip, has_w ? w_val : fval);
        sb_append(&c_snip, ", \"Custom\");");
    } else {
        sb_printf(&c_snip, "const char *vars[] = {");
        int cn = 0;
        for (int i = 0; i < n_vars; i++) {
            if (i == w_idx) continue;
            if (cn++ > 0) sb_append(&c_snip, ",");
            sb_printf(&c_snip, "\"%s\"", vnames[i]);
        }
        sb_printf(&c_snip, "};\ntkm_graph_register_multivar_op(&g, \"%s\", vars, %d, \"%s\", %d, ",
                  op_name, cn, expr, has_w ? 1 : 0);
        sb_append_c_float(&c_snip, has_w ? w_val : fval);
        sb_append(&c_snip, ", \"Custom\");");
    }
    if (dsl_snip.oom || c_snip.oom) sb.oom = 1;
    sb_append(&sb, ",\"dsl_snippet\":");
    sb_json_str(&sb, dsl_snip.data ? dsl_snip.data : "");
    sb_append(&sb, ",\"c_api_snippet\":");
    sb_json_str(&sb, c_snip.data ? c_snip.data : "");
    sb_free(&dsl_snip);
    sb_free(&c_snip);

    /* Sample curve arrays along primary variable */
    double eval_v[TKM_FORMULA_MAX_VARS];
    for (int i = 0; i < n_vars; i++) eval_v[i] = base_vals[i];

    sb_append(&sb, ",\"curve\":{\"x\":[");
    for (int i = 0; i < samples; i++) {
        double x = xmin + (xmax - xmin) * (double)i / (double)(samples - 1);
        if (i > 0) sb_append_char(&sb, ',');
        sb_json_num(&sb, x);
    }
    sb_append(&sb, "],\"y\":[");
    for (int i = 0; i < samples; i++) {
        eval_v[primary_idx] = xmin + (xmax - xmin) * (double)i / (double)(samples - 1);
        double y = 0.0;
        if (i > 0) sb_append_char(&sb, ',');
        if (tkm_formula_eval_vars_f64(expr, vnames, eval_v, n_vars, fval, &y) && isfinite(y)) sb_json_num(&sb, y);
        else sb_append(&sb, "null");
    }
    sb_append(&sb, "],\"dy\":[");
    for (int i = 0; i < samples; i++) {
        eval_v[primary_idx] = xmin + (xmax - xmin) * (double)i / (double)(samples - 1);
        double dy = 0.0;
        if (i > 0) sb_append_char(&sb, ',');
        if (tkm_formula_eval_vars_f64(bwd_x, vnames, eval_v, n_vars, fval, &dy) && isfinite(dy)) sb_json_num(&sb, dy);
        else sb_append(&sb, "null");
    }
    sb_append(&sb, "]");
    if (bwd_w) {
        sb_append(&sb, ",\"dw\":[");
        for (int i = 0; i < samples; i++) {
            eval_v[primary_idx] = xmin + (xmax - xmin) * (double)i / (double)(samples - 1);
            double dw = 0.0;
            if (i > 0) sb_append_char(&sb, ',');
            if (tkm_formula_eval_vars_f64(bwd_w, vnames, eval_v, n_vars, fval, &dw) && isfinite(dw)) sb_json_num(&sb, dw);
            else sb_append(&sb, "null");
        }
        sb_append_char(&sb, ']');
    }
    sb_append_char(&sb, '}');

    /* 4th-order central finite-difference (Richardson) verification across 5 probes */
    static const double probes[5] = { -1.73, -0.61, 0.37, 1.19, 2.41 };
    const double h = 1e-4;
    int tested = 0, passed = 1;
    double max_err = 0.0;

    StudioBuf pbuf;
    sb_init(&pbuf, 512);
    sb_append_char(&pbuf, '[');
    int pfirst = 1;
    for (int i = 0; i < 5; i++) {
        double xp = probes[i];
        double fp = 0.0, fm = 0.0, fp2 = 0.0, fm2 = 0.0, anal = 0.0;
        eval_v[primary_idx] = xp + h;       int ok1 = tkm_formula_eval_vars_f64(expr, vnames, eval_v, n_vars, fval, &fp);
        eval_v[primary_idx] = xp - h;       int ok2 = tkm_formula_eval_vars_f64(expr, vnames, eval_v, n_vars, fval, &fm);
        eval_v[primary_idx] = xp + 2.0 * h; int ok3 = tkm_formula_eval_vars_f64(expr, vnames, eval_v, n_vars, fval, &fp2);
        eval_v[primary_idx] = xp - 2.0 * h; int ok4 = tkm_formula_eval_vars_f64(expr, vnames, eval_v, n_vars, fval, &fm2);
        eval_v[primary_idx] = xp;           int ok5 = tkm_formula_eval_vars_f64(bwd_x, vnames, eval_v, n_vars, fval, &anal);
        if (!(ok1 && ok2 && ok3 && ok4 && ok5) ||
            !isfinite(fp) || !isfinite(fm) || !isfinite(fp2) || !isfinite(fm2) || !isfinite(anal)) {
            continue;
        }
        double num = (-fp2 + 8.0 * fp - 8.0 * fm + fm2) / (12.0 * h);
        double err = fabs(anal - num);
        double tol = 1e-4 * (1.0 + fabs(num));
        if (err > max_err) max_err = err;
        if (err > tol) passed = 0;
        tested++;

        if (!pfirst) sb_append_char(&pbuf, ',');
        pfirst = 0;
        sb_append(&pbuf, "{\"x\":");
        sb_json_num(&pbuf, xp);
        sb_append(&pbuf, ",\"analytical\":");
        sb_json_num(&pbuf, anal);
        sb_append(&pbuf, ",\"numerical\":");
        sb_json_num(&pbuf, num);
        sb_append(&pbuf, ",\"abs_err\":");
        sb_json_num(&pbuf, err);
        sb_printf(&pbuf, ",\"pass\":%s}", (err <= tol) ? "true" : "false");
    }
    sb_append_char(&pbuf, ']');
    if (tested == 0) passed = 0;

    sb_printf(&sb, ",\"gradcheck\":{\"passed\":%s,\"tested\":%d,\"max_abs_err\":",
              passed ? "true" : "false", tested);
    sb_json_num(&sb, max_err);
    if (pbuf.oom) sb.oom = 1;
    sb_append(&sb, ",\"probes\":");
    sb_append(&sb, pbuf.data ? pbuf.data : "[]");
    sb_append(&sb, "}}");

    sb_free(&pbuf);
    free(cuda_fwd);
    free(cuda_bwd);
    for (int i = 1; i < n_vars; i++) free(partials[i]);
    free(bwd_w);
    free(bwd_x);
    free(raw_mode);
    free(expr);
    return studio_return_json(&sb, 200, out_ct, out_body, out_len);
}

static int handle_api_graph_compile(const char *body, size_t len,
                                    const char **out_ct, char **out_body, size_t *out_len) {
    StudioBuf sb;
    sb_init(&sb, 16384);

    char *dsl = json_get_string_alloc(body, len, "dsl");
    if (!dsl || !dsl[0]) {
        free(dsl);
        sb_append(&sb, "{\"ok\":false,\"error\":\"Missing 'dsl' source text.\"}");
        return studio_return_json(&sb, 400, out_ct, out_body, out_len);
    }

    int batch = 16;
    json_get_int(body, len, "batch", &batch);
    if (batch < 1) batch = 1;
    if (batch > 4096) batch = 4096;

    int emit_cuda = 1;
    json_get_bool(body, len, "emit_cuda", &emit_cuda);

    char *mode_str = json_get_string_alloc(body, len, "mode");
    int req_mode = -1; /* -1=auto, 0=train, 1=infer */
    if (mode_str) {
        if (strcmp(mode_str, "train") == 0) req_mode = 0;
        else if (strcmp(mode_str, "infer") == 0 || strcmp(mode_str, "inference") == 0) req_mode = 1;
        free(mode_str);
    }

    TkmGraph g, g_raw;
    memset(&g, 0, sizeof(g));
    memset(&g_raw, 0, sizeof(g_raw));
    char err_buf[512] = "";
    if (!tkm_parse_dsl_safe(&g, dsl, batch, err_buf, sizeof(err_buf))) {
        free(dsl);
        sb_append(&sb, "{\"ok\":false,\"error\":");
        sb_json_str(&sb, err_buf);
        sb_append_char(&sb, '}');
        return studio_return_json(&sb, 200, out_ct, out_body, out_len);
    }
    free(dsl);

    int has_raw = tkm_graph_clone(&g_raw, &g);

    if (!tkm_optimize_and_bind_safe(&g, err_buf, sizeof(err_buf))) {
        if (has_raw) tkm_graph_free(&g_raw);
        tkm_graph_free(&g);
        sb_append(&sb, "{\"ok\":false,\"error\":");
        sb_json_str(&sb, err_buf);
        sb_append_char(&sb, '}');
        return studio_return_json(&sb, 200, out_ct, out_body, out_len);
    }
    if (has_raw) {
        tkm_infer_shapes(&g_raw);
    }

    int has_loss = graph_has_loss_sink(&g);
    int train_mode = (req_mode == 1) ? 0 : ((req_mode == 0) ? 1 : has_loss);
    tkm_plan_memory_ex(&g, train_mode);

    char *cuda_src = NULL;
    if (emit_cuda) {
        cuda_src = tkm_codegen_cuda_string_ex(&g, train_mode);
    }

    /* Map each node to its owning PlasmaGroup */
    int *node_grp = (int *)malloc((size_t)(g.num_nodes > 0 ? g.num_nodes : 1) * sizeof(int));
    if (node_grp) {
        for (int i = 0; i < g.num_nodes; i++) node_grp[i] = -1;
        for (int gi = 0; gi < g.num_groups; gi++) {
            const PlasmaGroup *pg = &g.groups[gi];
            for (int k = 0; k < pg->count; k++) {
                int nid = pg->node_ids[k];
                if (nid >= 0 && nid < g.num_nodes) node_grp[nid] = pg->id;
            }
        }
    }

    int live_nodes = 0, dead_nodes = 0;
    for (int i = 0; i < g.num_nodes; i++) {
        if (g.nodes[i].dead) dead_nodes++;
        else                 live_nodes++;
    }
    int unique_kernels = 0, dedup_groups = 0, vec4_groups = 0;
    for (int gi = 0; gi < g.num_groups; gi++) {
        if (g.groups[gi].dup_of_group >= 0) dedup_groups++;
        else                                unique_kernels++;
        if (g.groups[gi].is_vec4_pointwise) vec4_groups++;
    }

    double arena_save_pct = 0.0;
    if (g.naive_arena_bytes > 0 && g.total_arena_bytes <= g.naive_arena_bytes) {
        arena_save_pct = 100.0 * (double)(g.naive_arena_bytes - g.total_arena_bytes) /
                         (double)g.naive_arena_bytes;
    }

    sb_append(&sb, "{\"ok\":true,\"summary\":{");
    sb_printf(&sb, "\"batch\":%d,\"total_nodes\":%d,\"live_nodes\":%d,\"dead_nodes\":%d",
              g.batch_size, g.num_nodes, live_nodes, dead_nodes);
    sb_printf(&sb, ",\"num_groups\":%d,\"unique_kernels\":%d,\"dedup_groups\":%d,\"vec4_groups\":%d",
              g.num_groups, unique_kernels, dedup_groups, vec4_groups);
    sb_printf(&sb, ",\"custom_ops\":%d,\"train_mode\":%s,\"has_loss_sink\":%s",
              g.num_custom_ops, train_mode ? "true" : "false", has_loss ? "true" : "false");
    sb_printf(&sb, ",\"arena_bytes\":%llu,\"grad_arena_bytes\":%llu,\"naive_arena_bytes\":%llu,\"arena_savings_pct\":%.1f",
              (unsigned long long)g.total_arena_bytes,
              (unsigned long long)g.grad_arena_bytes,
              (unsigned long long)g.naive_arena_bytes,
              arena_save_pct);
    sb_append(&sb, ",\"compute_dtype\":");
    sb_json_str(&sb, (g.compute_dtype == TKM_DTYPE_BF16) ? "bf16" : "fp16");
    sb_append(&sb, "},\"nodes\":[");

    for (int i = 0; i < g.num_nodes; i++) {
        const TkmNode *n = &g.nodes[i];
        const TkmOpSpec *sp = tkm_find_spec_for_node(&g, n);
        if (i > 0) sb_append_char(&sb, ',');
        sb_printf(&sb, "{\"id\":%d,\"name\":", n->id);
        sb_json_str(&sb, n->scope_name[0] ? n->scope_name : (n->tag[0] ? n->tag : ""));
        sb_append(&sb, ",\"op\":");
        sb_json_str(&sb, sp ? sp->dsl_name : "Unknown");
        sb_append(&sb, ",\"cat\":");
        sb_json_str(&sb, (n->op == OP_USER_FLUID) ? "Formula" : cat_name(n->cat));
        sb_printf(&sb, ",\"H\":%d,\"W\":%d,\"C\":%d,\"in0\":%d,\"in1\":%d,\"in2\":%d",
                  n->H, n->W, n->C, n->in0, n->in1, n->in2);
        sb_printf(&sb, ",\"group_id\":%d,\"dead\":%s,\"ckpt_id\":%d,\"out_buf_id\":%d,\"out_offset\":%llu,\"grad_offset\":%llu,\"out_bytes\":%llu,\"live_birth\":%d,\"live_death\":%d,\"is_custom\":%s}",
                  node_grp ? node_grp[i] : -1,
                  n->dead ? "true" : "false",
                  n->ckpt_id,
                  n->out_buf_id,
                  (unsigned long long)n->out_offset,
                  (unsigned long long)n->grad_offset,
                  (unsigned long long)n->out_bytes,
                  n->live_birth,
                  n->live_death,
                  (n->op == OP_USER_FLUID) ? "true" : "false");
    }
    sb_append(&sb, "],\"groups\":[");

    for (int gi = 0; gi < g.num_groups; gi++) {
        const PlasmaGroup *pg = &g.groups[gi];
        if (gi > 0) sb_append_char(&sb, ',');
        sb_printf(&sb, "{\"id\":%d,\"anchor_id\":%d,\"out_node_id\":%d,\"count\":%d,\"H\":%d,\"W\":%d,\"C\":%d",
                  pg->id, pg->anchor_id, pg->out_node_id, pg->count, pg->H, pg->W, pg->C);
        sb_printf(&sb, ",\"has_norm\":%s,\"is_twin_epilogue\":%s,\"is_vec4\":%s,\"dup_of\":%d,\"fwd_func\":",
                  pg->has_norm ? "true" : "false",
                  pg->is_twin_epilogue ? "true" : "false",
                  pg->is_vec4_pointwise ? "true" : "false",
                  pg->dup_of_group);
        sb_json_str(&sb, pg->fwd_sig.func_name);
        sb_append(&sb, ",\"bwd_func\":");
        sb_json_str(&sb, train_mode ? pg->bwd_sig.func_name : "");
        sb_append(&sb, ",\"node_ids\":[");
        for (int k = 0; k < pg->count; k++) {
            if (k > 0) sb_append_char(&sb, ',');
            sb_printf(&sb, "%d", pg->node_ids[k]);
        }
        sb_append(&sb, "]}");
    }

    sb_append(&sb, "],\"raw_nodes\":[");
    if (has_raw) {
        for (int i = 0; i < g_raw.num_nodes; i++) {
            const TkmNode *n = &g_raw.nodes[i];
            const TkmOpSpec *sp = tkm_find_spec_for_node(&g_raw, n);
            if (i > 0) sb_append_char(&sb, ',');
            sb_printf(&sb, "{\"id\":%d,\"name\":", n->id);
            sb_json_str(&sb, n->scope_name[0] ? n->scope_name : (n->tag[0] ? n->tag : ""));
            sb_append(&sb, ",\"op\":");
            sb_json_str(&sb, sp ? sp->dsl_name : "Unknown");
            sb_append(&sb, ",\"cat\":");
            sb_json_str(&sb, (n->op == OP_USER_FLUID) ? "Formula" : cat_name(n->cat));
            sb_printf(&sb, ",\"H\":%d,\"W\":%d,\"C\":%d,\"in0\":%d,\"in1\":%d,\"in2\":%d",
                      n->H, n->W, n->C, n->in0, n->in1, n->in2);
            sb_printf(&sb, ",\"c_out\":%d,\"k\":%d,\"s\":%d,\"p\":%d,\"fval\":",
                      n->c_out, n->k, n->s, n->p);
            sb_json_num(&sb, (double)n->fval);
            sb_printf(&sb, ",\"fval_explicit\":%s,\"q_heads\":%d,\"kv_heads\":%d,\"head_dim\":%d,\"vocab_size\":%d,\"norm_groups\":%d,\"causal\":%s,\"no_bias\":%s,\"is_custom\":%s,\"is_token_input\":%s,\"conv_groups\":%d,\"pad_r\":%d,\"pad_b\":%d,\"moe_experts\":%d,\"moe_top_k\":%d,\"moe_interm\":%d,\"moe_norm_topk\":%s,\"moe_shared_interm\":%d,\"moe_shared_gate\":%s,\"sliding_window\":%d,\"ctx_dim\":%d,\"rope_2d\":%s,\"upsample_mode\":%d,\"adaln_rms\":%s,\"pos2d_mode\":%d,\"is_ext_cond\":%s,\"time_flip_sin_to_cos\":%s,\"attn_softcap\":",
                      n->fval_explicit ? "true" : "false",
                      n->q_heads, n->kv_heads, n->head_dim, n->vocab_size, n->norm_groups,
                      n->causal ? "true" : "false",
                      n->no_bias ? "true" : "false",
                      (n->op == OP_USER_FLUID) ? "true" : "false",
                      n->is_token_input ? "true" : "false",
                      n->conv_groups, n->pad_r, n->pad_b,
                      n->moe_experts, n->moe_top_k, n->moe_interm,
                      n->moe_norm_topk ? "true" : "false",
                      n->moe_shared_interm,
                      n->moe_shared_gate ? "true" : "false",
                      n->sliding_window, n->ctx_dim,
                      n->rope_2d ? "true" : "false",
                      n->upsample_mode,
                      n->adaln_rms ? "true" : "false",
                      n->pos2d_mode,
                      n->is_ext_cond ? "true" : "false",
                      n->time_flip_sin_to_cos ? "true" : "false");
            sb_json_num(&sb, (double)n->attn_softcap);
            sb_append(&sb, ",\"rope_theta\":"); sb_json_num(&sb, (double)n->rope_theta);
            sb_append(&sb, ",\"rope_scale\":"); sb_json_num(&sb, (double)n->rope_scale);
            {
                const TkmOpSpec *h_sc = TKM_HAS_HOOK(n->attn_score_spec_id) ? tkm_find_spec_by_id(&g_raw, n->attn_score_spec_id) : NULL;
                const TkmOpSpec *h_mk = TKM_HAS_HOOK(n->attn_mask_spec_id)  ? tkm_find_spec_by_id(&g_raw, n->attn_mask_spec_id)  : NULL;
                const TkmOpSpec *h_nm = TKM_HAS_HOOK(n->attn_norm_spec_id)  ? tkm_find_spec_by_id(&g_raw, n->attn_norm_spec_id)  : NULL;
                const TkmOpSpec *h_dc = TKM_HAS_HOOK(n->ssm_decay_spec_id)  ? tkm_find_spec_by_id(&g_raw, n->ssm_decay_spec_id)  : NULL;
                const TkmOpSpec *h_bt = TKM_HAS_HOOK(n->ssm_beta_spec_id)   ? tkm_find_spec_by_id(&g_raw, n->ssm_beta_spec_id)   : NULL;
                const TkmOpSpec *h_st = TKM_HAS_HOOK(n->ssm_state_spec_id)  ? tkm_find_spec_by_id(&g_raw, n->ssm_state_spec_id)  : NULL;
                sb_append(&sb, ",\"score_hook\":"); sb_json_str(&sb, h_sc ? h_sc->dsl_name : "");
                sb_append(&sb, ",\"mask_hook\":");  sb_json_str(&sb, h_mk ? h_mk->dsl_name : "");
                sb_append(&sb, ",\"norm_hook\":");  sb_json_str(&sb, h_nm ? h_nm->dsl_name : "");
                sb_append(&sb, ",\"decay_hook\":"); sb_json_str(&sb, h_dc ? h_dc->dsl_name : "");
                sb_append(&sb, ",\"beta_hook\":");  sb_json_str(&sb, h_bt ? h_bt->dsl_name : "");
                sb_append(&sb, ",\"state_hook\":"); sb_json_str(&sb, h_st ? h_st->dsl_name : "");
            }
            sb_append_char(&sb, '}');
        }
    }
    sb_append(&sb, "],\"custom_ops\":[");
    for (int i = 0; i < g.num_custom_ops; i++) {
        const TkmOpSpec *cs = &g.custom_ops[i];
        if (i > 0) sb_append_char(&sb, ',');
        sb_append(&sb, "{\"name\":");
        sb_json_str(&sb, cs->dsl_name);
        sb_append(&sb, ",\"fwd_expr\":");
        sb_json_str(&sb, cs->fwd_expr ? cs->fwd_expr : "");
        sb_printf(&sb, ",\"has_weight\":%s,\"num_inputs\":%d,\"params\":[",
                  (cs->res_flags & RES_PARAM_WEIGHT) ? "true" : "false", cs->num_inputs);
        for (int k = 0; k < cs->num_params; k++) {
            if (k > 0) sb_append_char(&sb, ',');
            sb_json_str(&sb, cs->param_names[k]);
        }
        sb_append(&sb, "],\"default_fval\":");
        sb_json_num(&sb, (double)cs->default_fval);
        sb_append_char(&sb, '}');
    }

    sb_append(&sb, "],\"cuda_src\":");
    sb_json_str(&sb, cuda_src ? cuda_src : "");
    sb_append_char(&sb, '}');

    free(node_grp);
    free(cuda_src);
    if (has_raw) tkm_graph_free(&g_raw);
    tkm_graph_free(&g);
    return studio_return_json(&sb, 200, out_ct, out_body, out_len);
}

static int handle_api_graph_bench(const char *body, size_t len,
                                  const char **out_ct, char **out_body, size_t *out_len) {
    StudioBuf sb;
    sb_init(&sb, 1024);

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        sb_append(&sb, "{\"ok\":false,\"error\":\"No CUDA GPU available for live benchmark.\"}");
        return studio_return_json(&sb, 200, out_ct, out_body, out_len);
    }

    char *dsl = json_get_string_alloc(body, len, "dsl");
    if (!dsl || !dsl[0]) {
        free(dsl);
        sb_append(&sb, "{\"ok\":false,\"error\":\"Missing 'dsl' source text.\"}");
        return studio_return_json(&sb, 400, out_ct, out_body, out_len);
    }

    int batch = 32, steps = 20, warmup = 3;
    double lr = 1e-3;
    const char *keys[] = {"batch", "steps", "warmup"};
    int *values[] = {&batch, &steps, &warmup};
    const int limits[] = {512, 200, 20};
    int valid = 1;
    for (int field = 0; field < 3; ++field) {
        if (!json_find_key(body, len, keys[field])) continue;
        double x;
        if (!json_get_double(body, len, keys[field], &x) || x < (field == 2 ? 0 : 1)
            || x > limits[field] || x != floor(x)) {
            valid = 0;
            break;
        }
        *values[field] = (int)x;
    }
    if (json_find_key(body, len, "lr") &&
        (!json_get_double(body, len, "lr", &lr) || fabs(lr) > FLT_MAX)) valid = 0;
    char *mode_str = json_get_string_alloc(body, len, "mode");
    int req_mode = -1;
    if (mode_str) {
        if (!strcmp(mode_str, "train")) req_mode = 0;
        else if (!strcmp(mode_str, "infer") || !strcmp(mode_str, "inference")) req_mode = 1;
        else if (strcmp(mode_str, "auto")) valid = 0;
        free(mode_str);
    } else if (json_find_key(body, len, "mode")) valid = 0;
    if (!valid) {
        free(dsl);
        sb_append(&sb, "{\"ok\":false,\"error\":\"Invalid benchmark parameters.\"}");
        return studio_return_json(&sb, 400, out_ct, out_body, out_len);
    }

    TkmGraph g;
    memset(&g, 0, sizeof(g));
    char err_buf[512] = "";
    if (!tkm_parse_dsl_safe(&g, dsl, batch, err_buf, sizeof(err_buf))) {
        free(dsl);
        sb_append(&sb, "{\"ok\":false,\"error\":");
        sb_json_str(&sb, err_buf);
        sb_append_char(&sb, '}');
        return studio_return_json(&sb, 200, out_ct, out_body, out_len);
    }
    free(dsl);

    if (!tkm_optimize_and_bind_safe(&g, err_buf, sizeof(err_buf))) {
        tkm_graph_free(&g);
        sb_append(&sb, "{\"ok\":false,\"error\":");
        sb_json_str(&sb, err_buf);
        sb_append_char(&sb, '}');
        return studio_return_json(&sb, 200, out_ct, out_body, out_len);
    }

    int has_loss = graph_has_loss_sink(&g);
    int train_mode = (req_mode == 1) ? 0 : ((req_mode == 0) ? 1 : has_loss);
    if (train_mode && !has_loss) {
        tkm_graph_free(&g);
        sb_append(&sb, "{\"ok\":false,\"error\":\"Training benchmarks require a loss sink.\"}");
        return studio_return_json(&sb, 200, out_ct, out_body, out_len);
    }
    if (req_mode == 1 && has_loss) {
        tkm_graph_free(&g);
        sb_append(&sb, "{\"ok\":false,\"error\":\"Inference requires a tensor output without a loss sink.\"}");
        return studio_return_json(&sb, 200, out_ct, out_body, out_len);
    }
    tkm_plan_memory_ex(&g, train_mode);
    double t_c0 = studio_time_ms();
    char *cuda_src = tkm_codegen_cuda_string_ex(&g, train_mode);
    TkmRuntime *rt = !cuda_src ? NULL : train_mode
        ? tkm_runtime_ignite(&g, cuda_src)
        : tkm_runtime_ignite_inference(&g, cuda_src);
    double compile_ms = studio_time_ms() - t_c0;
    tkm_free_string(cuda_src);
    if (!rt) {
        tkm_graph_free(&g);
        sb_append(&sb, "{\"ok\":false,\"error\":\"Code generation or runtime initialization failed.\"}");
        return studio_return_json(&sb, 200, out_ct, out_body, out_len);
    }

    float *input = NULL, *output = NULL;
    size_t count = 0;
    if (!train_mode) {
        size_t inputs = tkm_runtime_input_elements(rt);
        count = tkm_runtime_output_elements(rt);
        if (inputs && count && inputs <= SIZE_MAX / sizeof(float) && count <= SIZE_MAX / sizeof(float)) {
            input = (float*)calloc(inputs, sizeof(float));
            output = (float*)malloc(count * sizeof(float));
        }
    }
    double exec_ms = 0.0;
    int ok = (train_mode || (input && output)) && isfinite(compile_ms) && compile_ms >= 0.0
        && tkm_measure_steps(rt, (float)lr, input, output, count,
                             warmup, steps, studio_time_ms, &exec_ms);
    size_t free_b, total_b;
    int has_memory = ok && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
    const char *precision = g.compute_dtype == TKM_DTYPE_BF16 ? "bf16" : "fp16";
    free(input);
    free(output);
    tkm_runtime_free(rt);
    tkm_graph_free(&g);
    if (!ok) {
        sb_append(&sb, "{\"ok\":false,\"error\":\"Could not complete the requested benchmark.\"}");
        return studio_return_json(&sb, 200, out_ct, out_body, out_len);
    }
    /* compile_ms remains for clients that used the original aggregate field. */
    sb_append(&sb, "{\"ok\":true,\"source\":\"live\",\"timing_version\":1,\"mode\":");
    sb_json_str(&sb, train_mode ? "train" : "inference");
    sb_printf(&sb, ",\"batch\":%d,\"steps\":%d,\"warmup\":%d,\"precision\":\"%s\"",
              batch, steps, warmup, precision);
    sb_printf(&sb, ",\"compile_ms\":%.12g,\"codegen_ignite_ms\":%.12g,\"exec_ms\":%.12g",
              compile_ms, compile_ms, exec_ms);
    sb_printf(&sb, ",\"ms_per_step\":%.12g,\"samples_per_sec\":%.12g",
              exec_ms / steps, 1000.0 * steps * batch / exec_ms);
    /* Resident training enqueues work without copying loss back to the host. */
    sb_append(&sb, ",\"last_loss\":null,\"vram_free_mb\":");
    if (has_memory) sb_json_num(&sb, (double)free_b / (1024.0 * 1024.0));
    else sb_append(&sb, "null");
    sb_append_char(&sb, '}');
    return studio_return_json(&sb, 200, out_ct, out_body, out_len);
}

/* Constant-time token comparison to avoid timing side channels */
static int studio_ct_equal(const char *a, const char *b) {
    if (!a || !b) return 0;
    size_t la = strlen(a), lb = strlen(b);
    size_t maxl = (la > lb) ? la : lb;
    unsigned char diff = (unsigned char)(la != lb);
    for (size_t i = 0; i < maxl; i++) {
        unsigned char ca = (i < la) ? (unsigned char)a[i] : 0;
        unsigned char cb = (i < lb) ? (unsigned char)b[i] : 0;
        diff |= (unsigned char)(ca ^ cb);
    }
    return diff == 0;
}

/* =========================================================================
   6. Pure-Logic API Router
   ========================================================================= */
int tkm_studio_dispatch_api_ex(const char *method, const char *path,
                               const char *req_body, size_t req_len,
                               const char *provided_token,
                               const char *expected_token,
                               const char **out_content_type,
                               char **out_body, size_t *out_len) {
    if (!method || !path || !out_content_type || !out_body || !out_len) return 500;
    *out_content_type = "application/json; charset=utf-8";
    *out_body = NULL;
    *out_len = 0;

    /* Strip query string if present */
    char clean_path[256];
    const char *q = strchr(path, '?');
    size_t plen = q ? (size_t)(q - path) : strlen(path);
    if (plen >= sizeof(clean_path)) plen = sizeof(clean_path) - 1;
    memcpy(clean_path, path, plen);
    clean_path[plen] = '\0';

    if (strcmp(method, "OPTIONS") == 0) {
        *out_body = (char *)malloc(1);
        if (*out_body) (*out_body)[0] = '\0';
        *out_len = 0;
        return 204;
    }

    int auth_required = (expected_token && expected_token[0] != '\0');
    if (auth_required && strncmp(clean_path, "/api/", 5) == 0) {
        if (!provided_token || !studio_ct_equal(provided_token, expected_token)) {
            StudioBuf sb;
            sb_init(&sb, 128);
            sb_append(&sb, "{\"ok\":false,\"auth_required\":true,\"error\":\"Unauthorized: valid studio token required.\"}");
            return studio_return_json(&sb, 401, out_content_type, out_body, out_len);
        }
    }

    if (strcmp(method, "GET") == 0) {
        if (strcmp(clean_path, "/") == 0 || strcmp(clean_path, "/index.html") == 0) {
            *out_content_type = "text/html; charset=utf-8";
            StudioBuf sb;
            sb_init(&sb, 16384);
            for (size_t i = 0; TKM_STUDIO_UI_CHUNKS[i] != NULL; i++) {
                sb_append(&sb, TKM_STUDIO_UI_CHUNKS[i]);
            }
            if (sb.oom || !sb.data) { sb_free(&sb); return 500; }
            *out_body = sb.data;
            *out_len = sb.len;
            return 200;
        }
        if (strcmp(clean_path, "/api/info") == 0) {
            return handle_api_info(auth_required, out_content_type, out_body, out_len);
        }
        if (strcmp(clean_path, "/api/ops") == 0) {
            return handle_api_ops(out_content_type, out_body, out_len);
        }
        StudioBuf sb;
        sb_init(&sb, 64);
        sb_append(&sb, "{\"ok\":false,\"error\":\"Not found.\"}");
        return studio_return_json(&sb, 404, out_content_type, out_body, out_len);
    }

    if (strcmp(method, "POST") == 0) {
        if (req_len > TKM_STUDIO_MAX_REQ_BODY) {
            StudioBuf sb;
            sb_init(&sb, 96);
            sb_append(&sb, "{\"ok\":false,\"error\":\"Request body exceeds 256 KB limit.\"}");
            return studio_return_json(&sb, 413, out_content_type, out_body, out_len);
        }
        if (strcmp(clean_path, "/api/formula/analyze") == 0) {
            return handle_api_formula_analyze(req_body ? req_body : "", req_len,
                                              out_content_type, out_body, out_len);
        }
        if (strcmp(clean_path, "/api/graph/compile") == 0) {
            return handle_api_graph_compile(req_body ? req_body : "", req_len,
                                            out_content_type, out_body, out_len);
        }
        if (strcmp(clean_path, "/api/graph/bench") == 0) {
            return handle_api_graph_bench(req_body ? req_body : "", req_len,
                                          out_content_type, out_body, out_len);
        }
        StudioBuf sb;
        sb_init(&sb, 64);
        sb_append(&sb, "{\"ok\":false,\"error\":\"Not found.\"}");
        return studio_return_json(&sb, 404, out_content_type, out_body, out_len);
    }

    StudioBuf sb;
    sb_init(&sb, 64);
    sb_append(&sb, "{\"ok\":false,\"error\":\"Method not allowed.\"}");
    return studio_return_json(&sb, 405, out_content_type, out_body, out_len);
}

int tkm_studio_dispatch_api(const char *method, const char *path,
                            const char *req_body, size_t req_len,
                            const char **out_content_type,
                            char **out_body, size_t *out_len) {
    return tkm_studio_dispatch_api_ex(method, path, req_body, req_len, NULL, NULL,
                                      out_content_type, out_body, out_len);
}

/* =========================================================================
   7. Minimal HTTP/1.1 Socket Transport (WinSock2 + POSIX)
   ========================================================================= */
static int sock_send_all(tkm_sock_t s, const char *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        int chunk = (len - sent > 65536) ? 65536 : (int)(len - sent);
        int n = (int)send(s, buf + sent, chunk, 0);
        if (n <= 0) return 0;
        sent += (size_t)n;
    }
    return 1;
}

static const char *http_status_text(int code) {
    switch (code) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 415: return "Unsupported Media Type";
        case 431: return "Request Header Fields Too Large";
        default:  return "Internal Server Error";
    }
}

static int ascii_ci_contains(const char *hay, size_t hay_len, const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0 || hay_len < nlen) return 0;
    for (size_t i = 0; i + nlen <= hay_len; i++) {
        size_t j = 0;
        while (j < nlen && tolower((unsigned char)hay[i + j]) == tolower((unsigned char)needle[j])) j++;
        if (j == nlen) return 1;
    }
    return 0;
}

static void studio_copy_trimmed(const char *src, size_t len, char *dst, size_t dst_cap) {
    while (len > 0 && (*src == ' ' || *src == '\t')) { src++; len--; }
    while (len > 0 && (src[len - 1] == ' ' || src[len - 1] == '\t' || src[len - 1] == '\r')) len--;
    if (len >= dst_cap) len = dst_cap - 1;
    memcpy(dst, src, len);
    dst[len] = '\0';
}

static int g_studio_loopback_only = 1;

static int strncasecmp_studio(const char *a, const char *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        int x = tolower((unsigned char)a[i]), y = tolower((unsigned char)b[i]);
        if (x != y) return x < y ? -1 : 1;
    }
    return 0;
}

/* Exact MIME essence match: "application/json" optionally followed by ';' params. */
static int studio_ct_is_json(const char *v, size_t len) {
    while (len > 0 && (*v == ' ' || *v == '\t')) { v++; len--; }
    const char *m = "application/json";
    size_t n = strlen(m);
    if (len < n) return 0;
    for (size_t i = 0; i < n; i++)
        if (tolower((unsigned char)v[i]) != m[i]) return 0;
    v += n; len -= n;
    while (len > 0 && (*v == ' ' || *v == '\t')) { v++; len--; }
    return len == 0 || *v == ';' || *v == '\r';
}

/* Extract host part (no port, no brackets) from a Host value or an origin URL. */
static void studio_host_only(const char *s, char *out, size_t cap) {
    const char *sc = strstr(s, "://");
    if (sc) s = sc + 3;
    size_t n = 0;
    if (*s == '[') {
        s++;
        while (*s && *s != ']' && n + 1 < cap) out[n++] = (char)tolower((unsigned char)*s++);
    } else {
        while (*s && *s != ':' && *s != '/' && n + 1 < cap) out[n++] = (char)tolower((unsigned char)*s++);
    }
    out[n] = '\0';
}

static int studio_host_is_loopback(const char *h) {
    if (strcmp(h, "localhost") == 0 || strcmp(h, "::1") == 0) return 1;
    if (strncmp(h, "127.", 4) != 0) return 0;
    /* Strict IPv4 127.a.b.c check — rejects DNS rebinding hosts like 127.evil.com */
    const char *p = h + 4;
    for (int oct = 0; oct < 3; oct++) {
        if (*p < '0' || *p > '9') return 0;
        int val = 0;
        int digits = 0;
        while (*p >= '0' && *p <= '9') {
            val = val * 10 + (*p - '0');
            p++;
            digits++;
            if (digits > 3 || val > 255) return 0;
        }
        if (oct < 2) {
            if (*p != '.') return 0;
            p++;
        }
    }
    return (*p == '\0') ? 1 : 0;
}

static int studio_request_origin_ok(const char *host_hdr, const char *origin_hdr, const char *sfs_hdr) {
    char h[256];
    studio_host_only(host_hdr, h, sizeof(h));
    if (g_studio_loopback_only && !studio_host_is_loopback(h)) return 0;
    if (sfs_hdr[0] && strcmp(sfs_hdr, "same-origin") != 0 && strcmp(sfs_hdr, "none") != 0) return 0;
    if (origin_hdr[0]) {
        if (strcmp(origin_hdr, "null") == 0) return 0;
        const char *sc = strstr(origin_hdr, "://");
        const char *oh = sc ? sc + 3 : origin_hdr;
        /* compare authority (host[:port]) exactly with Host header */
        size_t n = strcspn(oh, "/");
        size_t hn = strlen(host_hdr);
        if (n != hn || strncasecmp_studio(oh, host_hdr, n) != 0) return 0;
    }
    return 1;
}

static void handle_client_socket(tkm_sock_t client, const char *expected_token) {
#ifdef _WIN32
    DWORD tv = 5000;
    setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, (const char *)&tv, sizeof(tv));
    setsockopt(client, SOL_SOCKET, SO_SNDTIMEO, (const char *)&tv, sizeof(tv));
#else
    struct timeval tv;
    tv.tv_sec = 5;
    tv.tv_usec = 0;
    setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(client, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif

    size_t cap = 4096, len = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) return;

    int has_hdr = 0;
    int bad_request = 0;
    double req_start_ms = studio_time_ms();
    size_t body_off = 0;
    size_t content_length = 0;
    int has_content_length = 0;
    int payload_too_large = 0;
    int hdr_too_large = 0;
    int has_json_ct = 0;
    int has_studio_hdr = 0;
    char host_hdr[256] = "", origin_hdr[256] = "", sfs_hdr[32] = "";
    char auth_tok[256] = "";

    while (len < TKM_STUDIO_MAX_HDR_LEN + TKM_STUDIO_MAX_REQ_BODY + 1) {
        if (studio_time_ms() - req_start_ms > 10000.0) break;
        if (len + 1024 >= cap) {
            size_t ncap = cap * 2;
            if (ncap > TKM_STUDIO_MAX_HDR_LEN + TKM_STUDIO_MAX_REQ_BODY + 16)
                ncap = TKM_STUDIO_MAX_HDR_LEN + TKM_STUDIO_MAX_REQ_BODY + 16;
            if (ncap <= cap) break;
            char *nb = (char *)realloc(buf, ncap);
            if (!nb) { free(buf); return; }
            buf = nb;
            cap = ncap;
        }
        int r = (int)recv(client, buf + len, (int)(cap - len - 1), 0);
        if (r <= 0) break;
        len += (size_t)r;
        buf[len] = '\0';

        if (!has_hdr) {
            const char *hdr_end = strstr(buf, "\r\n\r\n");
            if (hdr_end) {
                has_hdr = 1;
                body_off = (size_t)((hdr_end + 4) - buf);
                /* Parse Content-Length, Content-Type, X-Tokamak-Studio, and Auth headers */
                const char *p = buf;
                while (p < hdr_end) {
                    const char *eol = strstr(p, "\r\n");
                    if (!eol || eol > hdr_end) eol = hdr_end;
                    size_t line_len = (size_t)(eol - p);
                    if (line_len >= 5) {
                        char prefix[20];
                        size_t plen = line_len < 18 ? line_len : 18;
                        for (size_t k = 0; k < plen; k++) prefix[k] = (char)tolower((unsigned char)p[k]);
                        prefix[plen] = '\0';
                        if (strncmp(prefix, "content-length:", 15) == 0) {
                            const char *cl_p = p + 15;
                            while (cl_p < eol && (*cl_p == ' ' || *cl_p == '\t')) cl_p++;
                            if (cl_p >= eol || *cl_p < '0' || *cl_p > '9') {
                                bad_request = 1;
                                break;
                            }
                            char *cl_end = NULL;
                            unsigned long long raw_cl = strtoull(cl_p, &cl_end, 10);
                            while (cl_end && cl_end < eol && (*cl_end == ' ' || *cl_end == '\t' || *cl_end == '\r')) cl_end++;
                            if (!cl_end || cl_end != eol) {
                                bad_request = 1;
                                break;
                            }
                            if (has_content_length && raw_cl != (unsigned long long)content_length) {
                                bad_request = 1;
                                break;
                            }
                            has_content_length = 1;
                            if (raw_cl > (unsigned long long)TKM_STUDIO_MAX_REQ_BODY + 1ULL)
                                raw_cl = (unsigned long long)TKM_STUDIO_MAX_REQ_BODY + 1ULL;
                            content_length = (size_t)raw_cl;
                        } else if (strncmp(prefix, "content-type:", 13) == 0) {
                            if (studio_ct_is_json(p + 13, line_len - 13))
                                has_json_ct = 1;
                        } else if (strncmp(prefix, "host:", 5) == 0) {
                            studio_copy_trimmed(p + 5, line_len - 5, host_hdr, sizeof(host_hdr));
                        } else if (strncmp(prefix, "origin:", 7) == 0) {
                            studio_copy_trimmed(p + 7, line_len - 7, origin_hdr, sizeof(origin_hdr));
                        } else if (strncmp(prefix, "sec-fetch-site:", 15) == 0) {
                            studio_copy_trimmed(p + 15, line_len - 15, sfs_hdr, sizeof(sfs_hdr));
                        } else if (strncmp(prefix, "x-tokamak-studio:", 17) == 0) {
                            has_studio_hdr = 1;
                        } else if (strncmp(prefix, "x-tokamak-token:", 16) == 0) {
                            studio_copy_trimmed(p + 16, line_len - 16, auth_tok, sizeof(auth_tok));
                        } else if (strncmp(prefix, "authorization:", 14) == 0 && auth_tok[0] == '\0') {
                            const char *val = p + 14;
                            size_t vlen = line_len - 14;
                            while (vlen > 0 && (*val == ' ' || *val == '\t')) { val++; vlen--; }
                            if (vlen >= 7) {
                                char bp[8];
                                for (size_t k = 0; k < 7; k++) bp[k] = (char)tolower((unsigned char)val[k]);
                                bp[7] = '\0';
                                if (strcmp(bp, "bearer ") == 0) {
                                    studio_copy_trimmed(val + 7, vlen - 7, auth_tok, sizeof(auth_tok));
                                }
                            }
                        }
                    }
                    p = eol + 2;
                }
                if (bad_request) break;
                if (has_content_length && content_length > TKM_STUDIO_MAX_REQ_BODY) {
                    payload_too_large = 1;
                    break;
                }
            } else if (len > TKM_STUDIO_MAX_HDR_LEN) {
                hdr_too_large = 1;
                break;
            }
        }
        if (has_hdr) {
            if (bad_request) break;
            size_t body_have = len - body_off;
            if (body_have > TKM_STUDIO_MAX_REQ_BODY) {
                payload_too_large = 1;
                break;
            }
            if (has_content_length && body_have >= content_length) break;
            if (!has_content_length) break;
        }
    }

    const char *ct = "application/json; charset=utf-8";
    char *resp_body = NULL;
    size_t resp_len = 0;
    int status = 200;

    if (bad_request) {
        StudioBuf eb; sb_init(&eb, 96);
        sb_append(&eb, "{\"ok\":false,\"error\":\"Invalid Content-Length header.\"}");
        status = studio_return_json(&eb, 400, &ct, &resp_body, &resp_len);
    } else if (!has_hdr) {
        if (hdr_too_large) {
            StudioBuf eb; sb_init(&eb, 96);
            sb_append(&eb, "{\"ok\":false,\"error\":\"Request headers exceed limit.\"}");
            status = studio_return_json(&eb, 431, &ct, &resp_body, &resp_len);
        } else {
            free(buf);
            return;
        }
    } else {
        char method[16] = "", path[256] = "";
        if (sscanf(buf, "%15s %255s", method, path) != 2) {
            free(buf);
            return;
        }

        const char *req_body = buf + body_off;
        size_t body_avail = len - body_off;

        if (payload_too_large || body_avail > TKM_STUDIO_MAX_REQ_BODY) {
            StudioBuf eb; sb_init(&eb, 96);
            sb_append(&eb, "{\"ok\":false,\"error\":\"Request body exceeds 256 KB limit.\"}");
            status = studio_return_json(&eb, 413, &ct, &resp_body, &resp_len);
        } else if (has_content_length && body_avail < content_length) {
            StudioBuf eb; sb_init(&eb, 96);
            sb_append(&eb, "{\"ok\":false,\"error\":\"Incomplete request body.\"}");
            status = studio_return_json(&eb, 400, &ct, &resp_body, &resp_len);
        } else if (!studio_request_origin_ok(host_hdr, origin_hdr, sfs_hdr)) {
            /* DNS rebinding / cross-site request guard */
            StudioBuf eb; sb_init(&eb, 96);
            sb_append(&eb, "{\"ok\":false,\"error\":\"Forbidden host or origin.\"}");
            status = studio_return_json(&eb, 403, &ct, &resp_body, &resp_len);
        } else if (strcmp(method, "POST") == 0 && strncmp(path, "/api/", 5) == 0 &&
                   !has_json_ct && !has_studio_hdr) {
            /* Block drive-by localhost CSRF via text/plain / no-cors simple POST */
            StudioBuf eb; sb_init(&eb, 128);
            sb_append(&eb, "{\"ok\":false,\"error\":\"POST /api/* requires Content-Type: application/json or X-Tokamak-Studio header.\"}");
            status = studio_return_json(&eb, 415, &ct, &resp_body, &resp_len);
        } else {
            size_t req_len = has_content_length ? content_length : body_avail;
            status = tkm_studio_dispatch_api_ex(method, path, req_body, req_len,
                                                auth_tok[0] ? auth_tok : NULL,
                                                expected_token,
                                                &ct, &resp_body, &resp_len);
        }
    }

    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %llu\r\n"
        "Cache-Control: no-store\r\n"
        "X-Content-Type-Options: nosniff\r\n"
        "Connection: close\r\n"
        "\r\n",
        status, http_status_text(status), ct, (unsigned long long)resp_len);

    if (hlen > 0) {
        sock_send_all(client, hdr, (size_t)hlen);
        if (resp_body && resp_len > 0) {
            sock_send_all(client, resp_body, resp_len);
        }
    }

    free(resp_body);
    free(buf);
}

int tkm_studio_run(const TkmStudioConfig *cfg) {
    const char *host = (cfg && cfg->host && cfg->host[0]) ? cfg->host : "127.0.0.1";
    int port = (cfg && cfg->port > 0 && cfg->port <= 65535) ? cfg->port : 8080;
    g_studio_loopback_only = (strcmp(host, "localhost") == 0 || strncmp(host, "127.", 4) == 0 || strcmp(host, "::1") == 0);
    int open_browser = (cfg && cfg->open_browser);
    const char *expected_token = (cfg && cfg->token && cfg->token[0]) ? cfg->token : NULL;

#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        fprintf(stderr, "[Tokamak Studio] WSAStartup failed.\n");
        return 1;
    }
#else
    signal(SIGPIPE, SIG_IGN);
#endif

    tkm_sock_t srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv == TKM_INVALID_SOCK) {
        fprintf(stderr, "[Tokamak Studio] Failed to create TCP socket.\n");
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }

    int opt = 1;
#ifdef _WIN32
    setsockopt(srv, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char *)&opt, sizeof(opt));
#else
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, (const char *)&opt, sizeof(opt));
#endif

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (strcmp(host, "0.0.0.0") == 0) {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (strcmp(host, "localhost") == 0) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    } else if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        fprintf(stderr, "[Tokamak Studio] Invalid bind host '%s' (use 127.0.0.1 or 0.0.0.0).\n", host);
        TKM_CLOSE_SOCK(srv);
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }

    if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        fprintf(stderr, "[Tokamak Studio] Failed to bind %s:%d (port may be in use).\n", host, port);
        TKM_CLOSE_SOCK(srv);
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }

    if (listen(srv, 16) != 0) {
        fprintf(stderr, "[Tokamak Studio] listen() failed.\n");
        TKM_CLOSE_SOCK(srv);
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }

    g_studio_stop = 0;
    signal(SIGINT, studio_on_sigint);
#ifdef SIGTERM
    signal(SIGTERM, studio_on_sigint);
#endif

    const char *disp_host = (strcmp(host, "0.0.0.0") == 0) ? "127.0.0.1" : host;
    printf("===================================================================\n");
    printf("  Tokamak Studio v%s  (Zero-Dependency Pure-C Local Web GUI)\n", TKM_STUDIO_VERSION);
    printf("  Listening on : http://%s:%d/\n", disp_host, port);
    printf("  Auth         : %s\n", expected_token
           ? "Enabled (Authorization: Bearer / X-Tokamak-Token)"
           : "Disabled (local use)");
    printf("  SSH Tunnel   : ssh -N -L %d:127.0.0.1:%d <user>@<remote-host>\n", port, port);
    if (strcmp(host, "0.0.0.0") == 0) {
        printf("  Bound to     : 0.0.0.0 (remote / LAN access enabled)\n");
        if (!expected_token) {
            printf("  [WARN] Bound to 0.0.0.0 without --token / TKM_STUDIO_TOKEN!\n");
            printf("         Prefer SSH port forwarding on 127.0.0.1 or set --token.\n");
        }
    }
    printf("  Press Ctrl+C to stop.\n");
    printf("===================================================================\n");
    fflush(stdout);

    if (open_browser) {
        char cmd[128];
#ifdef _WIN32
        snprintf(cmd, sizeof(cmd), "start \"\" \"http://127.0.0.1:%d/\"", port);
#elif defined(__APPLE__)
        snprintf(cmd, sizeof(cmd), "open \"http://127.0.0.1:%d/\"", port);
#else
        snprintf(cmd, sizeof(cmd), "xdg-open \"http://127.0.0.1:%d/\" >/dev/null 2>&1 &", port);
#endif
        (void)system(cmd);
    }

    while (!g_studio_stop) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(srv, &rfds);
        struct timeval tv;
        tv.tv_sec = 0;
        tv.tv_usec = 250000; /* 250ms poll for responsive Ctrl+C */

        int sel = select((int)srv + 1, &rfds, NULL, NULL, &tv);
        if (sel <= 0) continue;

        struct sockaddr_in caddr;
        socklen_t clen = (socklen_t)sizeof(caddr);
        tkm_sock_t client = accept(srv, (struct sockaddr *)&caddr, &clen);
        if (client == TKM_INVALID_SOCK) continue;

        handle_client_socket(client, expected_token);
        TKM_CLOSE_SOCK(client);
    }

    printf("\n[Tokamak Studio] Shutting down cleanly.\n");
    TKM_CLOSE_SOCK(srv);
#ifdef _WIN32
    WSACleanup();
#endif
    return 0;
}
