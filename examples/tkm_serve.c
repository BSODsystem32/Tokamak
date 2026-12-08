// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 Tokamak Authors
// Pure-C OpenAI-Compatible Inference Server (v7.2.0: SSE, JSON Schema, Prefix KV, Hot LoRA, Speculative)

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <process.h>
typedef SOCKET tkm_sock_t;
#define TKM_INVALID_SOCK INVALID_SOCKET
#define tkm_close_sock closesocket
#else
#include <sys/types.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <pthread.h>
#include <signal.h>
typedef int tkm_sock_t;
#define TKM_INVALID_SOCK (-1)
#define tkm_close_sock close
#endif

#include <time.h>
#include "hf_vlm_common.h"
#include "tkm_grammar.h"

/* =========================================================================
   Portable Mutex / Condition Variable
   ========================================================================= */
#ifdef _WIN32
typedef struct { CRITICAL_SECTION cs; } SrvMutex;
typedef struct { CONDITION_VARIABLE cv; } SrvCond;
static void srv_mutex_init(SrvMutex *m) { InitializeCriticalSection(&m->cs); }
static void srv_mutex_free(SrvMutex *m) { DeleteCriticalSection(&m->cs); }
static void srv_mutex_lock(SrvMutex *m) { EnterCriticalSection(&m->cs); }
static void srv_mutex_unlock(SrvMutex *m) { LeaveCriticalSection(&m->cs); }
static void srv_cond_init(SrvCond *c) { InitializeConditionVariable(&c->cv); }
static void srv_cond_free(SrvCond *c) { (void)c; }
static void srv_cond_wait(SrvCond *c, SrvMutex *m) { SleepConditionVariableCS(&c->cv, &m->cs, INFINITE); }
static void srv_cond_signal(SrvCond *c) { WakeConditionVariable(&c->cv); }
static void srv_cond_broadcast(SrvCond *c) { WakeAllConditionVariable(&c->cv); }
#else
typedef struct { pthread_mutex_t mu; } SrvMutex;
typedef struct { pthread_cond_t cv; } SrvCond;
static void srv_mutex_init(SrvMutex *m) { pthread_mutex_init(&m->mu, NULL); }
static void srv_mutex_free(SrvMutex *m) { pthread_mutex_destroy(&m->mu); }
static void srv_mutex_lock(SrvMutex *m) { pthread_mutex_lock(&m->mu); }
static void srv_mutex_unlock(SrvMutex *m) { pthread_mutex_unlock(&m->mu); }
static void srv_cond_init(SrvCond *c) { pthread_cond_init(&c->cv, NULL); }
static void srv_cond_free(SrvCond *c) { pthread_cond_destroy(&c->cv); }
static void srv_cond_wait(SrvCond *c, SrvMutex *m) { pthread_cond_wait(&c->cv, &m->mu); }
static void srv_cond_signal(SrvCond *c) { pthread_cond_signal(&c->cv); }
static void srv_cond_broadcast(SrvCond *c) { pthread_cond_broadcast(&c->cv); }
#endif

/* =========================================================================
   JSON Helpers (Strict Unescaping & Dynamic String Buffer)
   ========================================================================= */
typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} SrvBuf;

static int sbuf_reserve(SrvBuf *b, size_t need) {
    if (need <= b->cap) return 1;
    size_t nc = b->cap ? b->cap : 512;
    while (nc < need) nc *= 2;
    char *p = (char*)realloc(b->data, nc);
    if (!p) return 0;
    b->data = p;
    b->cap  = nc;
    return 1;
}

static void sbuf_append_n(SrvBuf *b, const char *s, size_t n) {
    if (!s || n == 0) return;
    if (!sbuf_reserve(b, b->len + n + 1)) return;
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
}

static void sbuf_append(SrvBuf *b, const char *s) {
    if (s) sbuf_append_n(b, s, strlen(s));
}

static void sbuf_append_json_str(SrvBuf *b, const char *s, size_t n) {
    sbuf_append_n(b, "\"", 1);
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"':  sbuf_append(b, "\\\""); break;
            case '\\': sbuf_append(b, "\\\\"); break;
            case '\b': sbuf_append(b, "\\b");  break;
            case '\f': sbuf_append(b, "\\f");  break;
            case '\n': sbuf_append(b, "\\n");  break;
            case '\r': sbuf_append(b, "\\r");  break;
            case '\t': sbuf_append(b, "\\t");  break;
            default:
                if (c < 0x20) {
                    char esc[8];
                    snprintf(esc, sizeof(esc), "\\u%04x", (unsigned)c);
                    sbuf_append(b, esc);
                } else {
                    sbuf_append_n(b, (const char*)&c, 1);
                }
                break;
        }
    }
    sbuf_append_n(b, "\"", 1);
}

static const char *skip_ws(const char *p) {
    while (p && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    return p;
}

static const char *skip_json_value(const char *p);

static const char *parse_json_str_alloc(const char *p, char **out_s, size_t *out_len) {
    p = skip_ws(p);
    if (!p || *p != '"') return NULL;
    p++;
    SrvBuf b = {NULL, 0, 0};
    sbuf_reserve(&b, 64);
    if (b.data) b.data[0] = '\0';
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) {
            p++;
            char c = *p++;
            switch (c) {
                case '"': case '\\': case '/': sbuf_append_n(&b, &c, 1); break;
                case 'b': { char ch = '\b'; sbuf_append_n(&b, &ch, 1); break; }
                case 'f': { char ch = '\f'; sbuf_append_n(&b, &ch, 1); break; }
                case 'n': { char ch = '\n'; sbuf_append_n(&b, &ch, 1); break; }
                case 'r': { char ch = '\r'; sbuf_append_n(&b, &ch, 1); break; }
                case 't': { char ch = '\t'; sbuf_append_n(&b, &ch, 1); break; }
                case 'u': {
                    unsigned cp = 0;
                    for (int k = 0; k < 4 && isxdigit((unsigned char)*p); k++, p++) {
                        int d = isdigit((unsigned char)*p) ? (*p - '0') : (tolower((unsigned char)*p) - 'a' + 10);
                        cp = (cp << 4) | (unsigned)d;
                    }
                    char u8[4];
                    if (cp < 0x80) {
                        u8[0] = (char)cp;
                        sbuf_append_n(&b, u8, 1);
                    } else if (cp < 0x800) {
                        u8[0] = (char)(0xC0 | (cp >> 6));
                        u8[1] = (char)(0x80 | (cp & 0x3F));
                        sbuf_append_n(&b, u8, 2);
                    } else {
                        u8[0] = (char)(0xE0 | (cp >> 12));
                        u8[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
                        u8[2] = (char)(0x80 | (cp & 0x3F));
                        sbuf_append_n(&b, u8, 3);
                    }
                    break;
                }
                default: sbuf_append_n(&b, &c, 1); break;
            }
        } else {
            sbuf_append_n(&b, p, 1);
            p++;
        }
    }
    if (*p != '"') { free(b.data); return NULL; }
    *out_s = b.data ? b.data : (char*)calloc(1, 1);
    if (out_len) *out_len = b.len;
    return p + 1;
}

static const char *skip_json_value(const char *p) {
    p = skip_ws(p);
    if (!p || !*p) return NULL;
    if (*p == '"') {
        p++;
        while (*p && *p != '"') {
            if (*p == '\\' && p[1]) p += 2;
            else p++;
        }
        return *p == '"' ? p + 1 : NULL;
    }
    if (*p == '{' || *p == '[') {
        char open_c = *p, close_c = (*p == '{') ? '}' : ']';
        int depth = 1, in_str = 0, esc = 0;
        p++;
        while (*p && depth > 0) {
            char c = *p++;
            if (esc) { esc = 0; continue; }
            if (in_str) {
                if (c == '\\') esc = 1;
                else if (c == '"') in_str = 0;
            } else {
                if (c == '"') in_str = 1;
                else if (c == open_c) depth++;
                else if (c == close_c) depth--;
            }
        }
        return depth == 0 ? p : NULL;
    }
    while (*p && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') p++;
    return p;
}

/* Top-level object field lookup (does NOT descend into nested arrays/objects) */
static const char *find_top_key(const char *obj, const char *key) {
    const char *p = skip_ws(obj);
    if (!p || *p != '{') return NULL;
    p = skip_ws(p + 1);
    while (p && *p && *p != '}') {
        if (*p == ',') { p = skip_ws(p + 1); continue; }
        char *kname = NULL;
        const char *after_k = parse_json_str_alloc(p, &kname, NULL);
        if (!after_k) break;
        const char *colon = skip_ws(after_k);
        if (!colon || *colon != ':') { free(kname); break; }
        const char *val = skip_ws(colon + 1);
        int match = (kname && !strcmp(kname, key));
        free(kname);
        if (match) return val;
        const char *next = skip_json_value(val);
        if (!next) break;
        p = skip_ws(next);
    }
    return NULL;
}

/* =========================================================================
   Server State & Request Queue
   ========================================================================= */
#define SRV_QUEUE_CAP 32
#define SRV_MAX_LORAS 16

typedef struct {
    char name[64];
    char weights_file[1024];
} SrvLoraEntry;

typedef struct {
    tkm_sock_t sock;
    char      *body;
    size_t     body_len;
} SrvJob;

typedef struct {
    SrvJob   items[SRV_QUEUE_CAP];
    int      head;
    int      tail;
    int      count;
    int      shutdown;
    int      active_exit;
    int      completed_reqs;
    int      max_requests;
    SrvMutex mu;
    SrvCond  not_empty;
} SrvQueue;

typedef struct {
    char             model_id[128];
    HfModelConfig    mcfg;
    TkmTokenizer    *tok;
    TkmRuntime      *rt;
    TkmRuntime      *draft_rt;
    TkmChatTemplate  tmpl;
    int              is_qwen3;
    int              no_think;
    int              max_seq;
    int              chunk_seq;
    int              spec_k;
    int              spec_ngram;
    TkmSampleCfg     def_scfg;

    /* Named Hot LoRA adapters */
    SrvLoraEntry     loras[SRV_MAX_LORAS];
    int              num_loras;
    int              has_default_lora;
    char             active_lora[64];

    /* Optional Vision Encoder (VLM OpenAI image_url) */
    HfVisionConfig   vcfg;
    TkmRuntime      *vision_rt;
    int              do_img_split;
    uint64_t         cached_img_hash;

    /* Automatic Prefix KV-Cache tracking */
    int32_t         *cached_tokens;
    int              cached_len;

    SrvQueue         queue;
} SrvEngine;

/* =========================================================================
   Socket Helpers & OpenAI Response Writers
   ========================================================================= */
static int send_all(tkm_sock_t sock, const char *data, size_t len) {
    size_t off = 0;
    while (off < len) {
#ifdef _WIN32
        int n = send(sock, data + off, (int)(len - off), 0);
#else
        ssize_t n = send(sock, data + off, len - off, 0);
#endif
        if (n <= 0) return 0;
        off += (size_t)n;
    }
    return 1;
}

static void send_http_json(tkm_sock_t sock, int status_code, const char *status_text, const char *json_body) {
    size_t blen = json_body ? strlen(json_body) : 0;
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Connection: close\r\n\r\n",
        status_code, status_text, blen);
    if (hlen > 0) send_all(sock, hdr, (size_t)hlen);
    if (blen > 0) send_all(sock, json_body, blen);
}

static void send_sse_chunk(tkm_sock_t sock, const char *req_id, long created, const char *model,
                           int is_first, const char *delta_text, const char *finish_reason) {
    SrvBuf b = {NULL, 0, 0};
    char pfx[256];
    snprintf(pfx, sizeof(pfx),
        "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":",
        req_id, created);
    sbuf_append(&b, pfx);
    sbuf_append_json_str(&b, model, strlen(model));
    sbuf_append(&b, ",\"choices\":[{\"index\":0,\"delta\":{");
    if (is_first) {
        sbuf_append(&b, "\"role\":\"assistant\",\"content\":");
        sbuf_append_json_str(&b, delta_text ? delta_text : "", delta_text ? strlen(delta_text) : 0);
    } else if (delta_text && delta_text[0]) {
        sbuf_append(&b, "\"content\":");
        sbuf_append_json_str(&b, delta_text, strlen(delta_text));
    }
    sbuf_append(&b, "},\"finish_reason\":");
    if (finish_reason) sbuf_append_json_str(&b, finish_reason, strlen(finish_reason));
    else               sbuf_append(&b, "null");
    sbuf_append(&b, "}]}\n\n");
    if (b.data) {
        send_all(sock, b.data, b.len);
        free(b.data);
    }
}

/* =========================================================================
   Chat Request Parser & Prompt Builder
   ========================================================================= */
typedef struct {
    char         model[128];
    char         lora_req[64];
    int          stream;
    int          max_tokens;
    TkmSampleCfg scfg;
    int          gram_kind;   /* 0=none, 1=json_object, 2=json_schema, 3=ebnf */
    char        *gram_spec;
    size_t       gram_len;
    char        *prompt_text;
    float       *vision_embeds;
    int          num_vis_tokens;
    uint64_t     img_hash;
} ParsedChatReq;

static uint64_t srv_fnv1a_bytes(uint64_t h, const void *data, size_t n) {
    const uint8_t *p = (const uint8_t*)data;
    if (h == 0) h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static int decode_vision_url(const char *url, size_t url_len, TkmImage *out_img) {
    if (!url || url_len == 0 || !out_img) return 0;
    if (url_len >= 5 && strncmp(url, "data:", 5) == 0) {
        return tkm_image_load_base64(url, url_len, out_img);
    }
    if ((url_len >= 7 && strncmp(url, "http://", 7) == 0) ||
        (url_len >= 8 && strncmp(url, "https://", 8) == 0)) {
        return 0;
    }
    const char *path = url;
    if (url_len >= 7 && strncmp(url, "file://", 7) == 0) {
        path = url + 7;
#ifdef _WIN32
        if (path[0] == '/' && isalpha((unsigned char)path[1]) && path[2] == ':') path++;
#endif
    }
    return tkm_image_load_file(path, out_img);
}

static void free_parsed_chat_req(ParsedChatReq *r) {
    free(r->gram_spec);
    free(r->prompt_text);
    free(r->vision_embeds);
    memset(r, 0, sizeof(*r));
}

static void append_chat_message(SrvBuf *pb, TkmChatTemplate tmpl, const char *role, const char *content) {
    if (tmpl == TKM_CHAT_CHATML) {
        sbuf_append(pb, "<|im_start|>");
        sbuf_append(pb, role ? role : "user");
        sbuf_append(pb, "\n");
        sbuf_append(pb, content ? content : "");
        sbuf_append(pb, "<|im_end|>\n");
    } else if (tmpl == TKM_CHAT_LLAMA3) {
        if (pb->len == 0) sbuf_append(pb, "<|begin_of_text|>");
        sbuf_append(pb, "<|start_header_id|>");
        sbuf_append(pb, role ? role : "user");
        sbuf_append(pb, "<|end_header_id|>\n\n");
        sbuf_append(pb, content ? content : "");
        sbuf_append(pb, "<|eot_id|>");
    } else if (tmpl == TKM_CHAT_IDEFICS3) {
        if (pb->len == 0) sbuf_append(pb, "<|im_start|>");
        if (role && !strcmp(role, "system")) {
            sbuf_append(pb, "System: ");
            sbuf_append(pb, content ? content : "");
            sbuf_append(pb, "<end_of_utterance>\n");
        } else if (role && !strcmp(role, "assistant")) {
            sbuf_append(pb, "Assistant: ");
            sbuf_append(pb, content ? content : "");
            sbuf_append(pb, "<end_of_utterance>\n");
        } else {
            sbuf_append(pb, "User:");
            if (content && content[0] && content[0] != '<' && !isspace((unsigned char)content[0])) {
                sbuf_append(pb, " ");
            }
            sbuf_append(pb, content ? content : "");
            sbuf_append(pb, "<end_of_utterance>\n");
        }
    } else {
        if (role && strcmp(role, "user") != 0) {
            sbuf_append(pb, "[");
            sbuf_append(pb, role);
            sbuf_append(pb, "] ");
        }
        sbuf_append(pb, content ? content : "");
        sbuf_append(pb, "\n");
    }
}

static int parse_openai_chat_request(const SrvEngine *eng, const char *body, ParsedChatReq *out) {
    memset(out, 0, sizeof(*out));
    snprintf(out->model, sizeof(out->model), "%s", eng->model_id);
    out->max_tokens = 512;
    out->scfg       = eng->def_scfg;

    const char *v = NULL;
    if ((v = find_top_key(body, "model")) != NULL && *v == '"') {
        char *ms = NULL;
        if (parse_json_str_alloc(v, &ms, NULL)) {
            snprintf(out->model, sizeof(out->model), "%s", ms);
            const char *colon = strchr(ms, ':');
            if (colon && colon[1]) {
                snprintf(out->lora_req, sizeof(out->lora_req), "%s", colon + 1);
            }
            free(ms);
        }
    }
    if ((v = find_top_key(body, "lora")) != NULL && *v == '"') {
        char *ls = NULL;
        if (parse_json_str_alloc(v, &ls, NULL)) {
            snprintf(out->lora_req, sizeof(out->lora_req), "%s", ls);
            free(ls);
        }
    }
    if ((v = find_top_key(body, "stream")) != NULL) {
        if (!strncmp(v, "true", 4)) out->stream = 1;
    }
    if ((v = find_top_key(body, "max_tokens")) != NULL ||
        (v = find_top_key(body, "max_completion_tokens")) != NULL) {
        if (isdigit((unsigned char)*v)) out->max_tokens = (int)strtol(v, NULL, 10);
    }
    if (out->max_tokens <= 0) out->max_tokens = 1;
    if (out->max_tokens > eng->max_seq - 4) out->max_tokens = eng->max_seq - 4;

    if ((v = find_top_key(body, "temperature")) != NULL && (isdigit((unsigned char)*v) || *v == '-' || *v == '.')) {
        out->scfg.temperature = strtof(v, NULL);
    }
    if ((v = find_top_key(body, "top_k")) != NULL && isdigit((unsigned char)*v)) {
        out->scfg.top_k = (int)strtol(v, NULL, 10);
    }
    if ((v = find_top_key(body, "top_p")) != NULL && (isdigit((unsigned char)*v) || *v == '.')) {
        out->scfg.top_p = strtof(v, NULL);
    }
    if ((v = find_top_key(body, "repetition_penalty")) != NULL && (isdigit((unsigned char)*v) || *v == '.')) {
        out->scfg.repetition_penalty = strtof(v, NULL);
    }
    if ((v = find_top_key(body, "seed")) != NULL && isdigit((unsigned char)*v)) {
        out->scfg.seed = (uint64_t)strtoull(v, NULL, 10);
    }

    if ((v = find_top_key(body, "response_format")) != NULL && *v == '{') {
        const char *tf = find_top_key(v, "type");
        if (tf && *tf == '"') {
            char *tname = NULL;
            parse_json_str_alloc(tf, &tname, NULL);
            if (tname && !strcmp(tname, "json_object")) {
                out->gram_kind = 1;
            } else if (tname && !strcmp(tname, "json_schema")) {
                const char *js = find_top_key(v, "json_schema");
                const char *sch = (js && *js == '{') ? find_top_key(js, "schema") : find_top_key(v, "schema");
                if (sch && *sch == '{') {
                    const char *sendp = hf_find_json_obj_end(sch);
                    if (sendp) {
                        size_t slen = (size_t)(sendp - sch + 1);
                        out->gram_spec = (char*)malloc(slen + 1);
                        if (out->gram_spec) {
                            memcpy(out->gram_spec, sch, slen);
                            out->gram_spec[slen] = '\0';
                            out->gram_len  = slen;
                            out->gram_kind = 2;
                        }
                    }
                }
            } else if (tname && !strcmp(tname, "ebnf")) {
                const char *ef = find_top_key(v, "ebnf");
                if (ef && *ef == '"') {
                    parse_json_str_alloc(ef, &out->gram_spec, &out->gram_len);
                    out->gram_kind = 3;
                }
            }
            free(tname);
        }
    }

    const char *msgs = find_top_key(body, "messages");
    if (!msgs || *msgs != '[') {
        const char *pr = find_top_key(body, "prompt");
        if (pr && *pr == '"') {
            parse_json_str_alloc(pr, &out->prompt_text, NULL);
            return out->prompt_text != NULL;
        }
        return 0;
    }

    SrvBuf pb = {NULL, 0, 0};
    const char *p = skip_ws(msgs + 1);
    while (p && *p && *p != ']') {
        if (*p == ',') { p = skip_ws(p + 1); continue; }
        if (*p != '{') break;
        const char *m_end = hf_find_json_obj_end(p);
        if (!m_end) break;
        size_t mlen = (size_t)(m_end - p + 1);
        char *mobj = (char*)malloc(mlen + 1);
        if (!mobj) break;
        memcpy(mobj, p, mlen);
        mobj[mlen] = '\0';

        char *role = NULL, *content = NULL;
        const char *rv = find_top_key(mobj, "role");
        const char *cv = find_top_key(mobj, "content");
        if (rv && *rv == '"') parse_json_str_alloc(rv, &role, NULL);
        if (cv && *cv == '"') {
            parse_json_str_alloc(cv, &content, NULL);
        } else if (cv && *cv == '[') {
            SrvBuf cb = {NULL, 0, 0};
            const char *cp = skip_ws(cv + 1);
            int part_err = 0;
            while (cp && *cp && *cp != ']') {
                if (*cp == ',') { cp = skip_ws(cp + 1); continue; }
                if (*cp != '{') break;
                const char *pend = hf_find_json_obj_end(cp);
                if (!pend) { part_err = 1; break; }
                size_t plen = (size_t)(pend - cp + 1);
                char *pobj = (char*)malloc(plen + 1);
                if (!pobj) { part_err = 1; break; }
                memcpy(pobj, cp, plen);
                pobj[plen] = '\0';

                char *ptype = NULL;
                const char *ptv = find_top_key(pobj, "type");
                if (ptv && *ptv == '"') parse_json_str_alloc(ptv, &ptype, NULL);
                if (ptype && !strcmp(ptype, "text")) {
                    const char *tv = find_top_key(pobj, "text");
                    if (tv && *tv == '"') {
                        char *tstr = NULL;
                        parse_json_str_alloc(tv, &tstr, NULL);
                        if (tstr) {
                            sbuf_append(&cb, tstr);
                            free(tstr);
                        }
                    }
                } else if (ptype && (!strcmp(ptype, "image_url") || !strcmp(ptype, "input_image"))) {
                    if (!eng->vision_rt || !eng->vcfg.has_vision) {
                        free(ptype); free(pobj); part_err = 1; break;
                    }
                    char *iurl = NULL;
                    size_t iurl_len = 0;
                    const char *iv = find_top_key(pobj, "image_url");
                    if (iv && *iv == '{') {
                        const char *iend = hf_find_json_obj_end(iv);
                        if (iend) {
                            size_t ilen = (size_t)(iend - iv + 1);
                            char *iobj = (char*)malloc(ilen + 1);
                            if (iobj) {
                                memcpy(iobj, iv, ilen);
                                iobj[ilen] = '\0';
                                const char *uv = find_top_key(iobj, "url");
                                if (uv && *uv == '"') parse_json_str_alloc(uv, &iurl, &iurl_len);
                                free(iobj);
                            }
                        }
                    } else if (iv && *iv == '"') {
                        parse_json_str_alloc(iv, &iurl, &iurl_len);
                    } else {
                        const char *uv = find_top_key(pobj, "url");
                        if (uv && *uv == '"') parse_json_str_alloc(uv, &iurl, &iurl_len);
                    }
                    TkmImage img;
                    memset(&img, 0, sizeof(img));
                    if (!iurl || !decode_vision_url(iurl, iurl_len, &img)) {
                        free(iurl); free(ptype); free(pobj); part_err = 1; break;
                    }
                    free(iurl);

                    int dims[3] = { img.width, img.height, img.channels };
                    out->img_hash = srv_fnv1a_bytes(out->img_hash, dims, sizeof(dims));
                    out->img_hash = srv_fnv1a_bytes(out->img_hash, img.pixels,
                                                    (size_t)img.width * (size_t)img.height * (size_t)img.channels);

                    float *v_emb = NULL;
                    int n_vis = 0, irows = 0, icols = 0;
                    int enc_ok = hf_vlm_encode_image(eng->vision_rt, &eng->vcfg, &img, eng->do_img_split,
                                                     &v_emb, &n_vis, &irows, &icols);
                    tkm_image_free(&img);
                    if (!enc_ok || n_vis <= 0 || !v_emb) {
                        free(v_emb); free(ptype); free(pobj); part_err = 1; break;
                    }

                    size_t hidden = (size_t)eng->mcfg.hidden_size;
                    size_t new_elems = (size_t)(out->num_vis_tokens + n_vis) * hidden;
                    float *grown = (float*)realloc(out->vision_embeds, new_elems * sizeof(float));
                    if (!grown) {
                        free(v_emb); free(ptype); free(pobj); part_err = 1; break;
                    }
                    memcpy(grown + (size_t)out->num_vis_tokens * hidden, v_emb, (size_t)n_vis * hidden * sizeof(float));
                    out->vision_embeds = grown;
                    out->num_vis_tokens += n_vis;
                    free(v_emb);

                    size_t tag_cap = (size_t)n_vis * 16u + 4096u;
                    char *tag_buf = (char*)malloc(tag_cap);
                    if (tag_buf) {
                        hf_vlm_format_image_tag(&eng->vcfg, irows, icols, tag_buf, tag_cap);
                        sbuf_append(&cb, tag_buf);
                        free(tag_buf);
                    }
                }
                free(ptype);
                free(pobj);
                cp = skip_ws(pend + 1);
            }
            if (part_err) {
                free(cb.data);
                free(role);
                free(mobj);
                free(pb.data);
                free_parsed_chat_req(out);
                return 0;
            }
            content = cb.data;
        }
        append_chat_message(&pb, eng->tmpl, role ? role : "user", content ? content : "");
        free(role);
        free(content);
        free(mobj);
        p = skip_ws(m_end + 1);
    }
    if (eng->tmpl == TKM_CHAT_CHATML) sbuf_append(&pb, "<|im_start|>assistant\n");
    else if (eng->tmpl == TKM_CHAT_LLAMA3) sbuf_append(&pb, "<|start_header_id|>assistant<|end_header_id|>\n\n");
    else if (eng->tmpl == TKM_CHAT_IDEFICS3) sbuf_append(&pb, "Assistant:");
    if (eng->is_qwen3 && eng->no_think) sbuf_append(&pb, "<think>\n\n</think>\n\n");

    out->prompt_text = pb.data ? pb.data : (char*)calloc(1, 1);
    return 1;
}

/* =========================================================================
   GPU Execution + Prefix KV-Cache Reuse + Hot LoRA Swap + Grammar / Spec
   ========================================================================= */
static void append_cached_tok(SrvEngine *eng, int32_t id) {
    if (eng->cached_len < eng->max_seq) {
        eng->cached_tokens[eng->cached_len++] = id;
    }
}

static void apply_hot_lora(SrvEngine *eng, const char *req_lora) {
    if (eng->mcfg.lora_r <= 0) return;

    if (req_lora && req_lora[0] &&
        (!strcmp(req_lora, "none") || !strcmp(req_lora, "off") || !strcmp(req_lora, "base"))) {
        if (strcmp(eng->active_lora, "__none__") != 0) {
            tkm_runtime_set_lora_scale(eng->rt, 0.0f);
            snprintf(eng->active_lora, sizeof(eng->active_lora), "__none__");
            eng->cached_len = 0;
            eng->cached_img_hash = 0;
        }
        return;
    }

    if (req_lora && req_lora[0]) {
        for (int i = 0; i < eng->num_loras; i++) {
            if (!strcmp(eng->loras[i].name, req_lora)) {
                if (strcmp(eng->active_lora, req_lora) != 0) {
                    HfWeightMap wmap = hf_build_weight_map(&eng->mcfg);
                    if (tkm_load_lora_safetensors(eng->rt, eng->loras[i].weights_file, wmap.entries, wmap.count)) {
                        tkm_runtime_set_lora_scale(eng->rt, 1.0f);
                        snprintf(eng->active_lora, sizeof(eng->active_lora), "%s", req_lora);
                        eng->cached_len = 0;
                        eng->cached_img_hash = 0;
                    }
                    hf_free_weight_map(&wmap);
                }
                return;
            }
        }
    }

    if (eng->has_default_lora && strcmp(eng->active_lora, "default") != 0) {
        if (eng->num_loras > 0) {
            HfWeightMap wmap = hf_build_weight_map(&eng->mcfg);
            tkm_load_lora_safetensors(eng->rt, eng->loras[0].weights_file, wmap.entries, wmap.count);
            hf_free_weight_map(&wmap);
        }
        tkm_runtime_set_lora_scale(eng->rt, 1.0f);
        snprintf(eng->active_lora, sizeof(eng->active_lora), "default");
        eng->cached_len = 0;
        eng->cached_img_hash = 0;
    }
}

static void process_chat_job(SrvEngine *eng, SrvJob *job) {
    ParsedChatReq req;
    if (!parse_openai_chat_request(eng, job->body, &req)) {
        send_http_json(job->sock, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON chat request\"}}");
        tkm_close_sock(job->sock);
        return;
    }

    apply_hot_lora(eng, req.lora_req);
    tkm_runtime_set_sample_cfg(eng->rt, &req.scfg);
    if (eng->draft_rt) tkm_runtime_set_sample_cfg(eng->draft_rt, &req.scfg);

    int32_t *prompt_ids = (int32_t*)malloc((size_t)eng->max_seq * sizeof(int32_t));
    size_t n_prompt = tkm_tokenizer_encode(eng->tok, req.prompt_text,
                                           (eng->tmpl == TKM_CHAT_RAW && eng->mcfg.bos_id >= 0) ? 1 : 0,
                                           eng->tmpl != TKM_CHAT_RAW,
                                           prompt_ids, (size_t)eng->max_seq);
    if (n_prompt == 0) {
        prompt_ids[0] = (eng->mcfg.bos_id >= 0) ? eng->mcfg.bos_id : 0;
        n_prompt = 1;
    }
    if ((int)n_prompt > eng->max_seq - 8) n_prompt = (size_t)(eng->max_seq - 8);

    /* Optional grammar compilation */
    TkmGrammar *gram = NULL;
    uint32_t *bitmask = NULL;
    if (req.gram_kind == 1) gram = tkm_grammar_json_object(eng->tok);
    else if (req.gram_kind == 2 && req.gram_spec) gram = tkm_grammar_from_json_schema(eng->tok, req.gram_spec, req.gram_len);
    else if (req.gram_kind == 3 && req.gram_spec) gram = tkm_grammar_from_ebnf(eng->tok, req.gram_spec);

    if (req.gram_kind != 0 && !gram) {
        free(prompt_ids);
        free_parsed_chat_req(&req);
        send_http_json(job->sock, 400, "Bad Request", "{\"error\":{\"message\":\"Failed to compile response_format grammar\"}}");
        tkm_close_sock(job->sock);
        return;
    }
    if (gram) {
        int words = (eng->mcfg.vocab_size + 31) / 32;
        bitmask = (uint32_t*)calloc((size_t)words, sizeof(uint32_t));
        tkm_grammar_compute_bitmask(gram, bitmask, eng->mcfg.vocab_size);
        tkm_runtime_set_vocab_bitmask(eng->rt, bitmask, eng->mcfg.vocab_size);
    }

    /* Automatic Prefix KV-Cache reuse + Vision image-hash validation */
    int lcp = 0;
    int vis_prefix = 0;
    if (req.img_hash != eng->cached_img_hash) {
        eng->cached_len = 0;
        eng->cached_img_hash = req.img_hash;
    } else {
        while (lcp < eng->cached_len && lcp + 1 < (int)n_prompt &&
               eng->cached_tokens[lcp] == prompt_ids[lcp]) {
            lcp++;
        }
    }
    if (req.num_vis_tokens > 0) {
        for (int i = 0; i < lcp; i++) {
            if (prompt_ids[i] == eng->vcfg.image_token_id) vis_prefix++;
        }
        if (vis_prefix > req.num_vis_tokens) {
            lcp = 0;
            vis_prefix = 0;
            eng->cached_len = 0;
        }
    }
    tkm_runtime_set_kv_cache_pos(eng->rt, lcp);
    if (eng->draft_rt) tkm_runtime_set_kv_cache_pos(eng->draft_rt, lcp);
    eng->cached_len = lcp;
    for (int i = lcp; i < (int)n_prompt; i++) append_cached_tok(eng, prompt_ids[i]);

    char req_id[48];
    long created = (long)time(NULL);
    snprintf(req_id, sizeof(req_id), "chatcmpl-%ld%04d", created, eng->queue.completed_reqs + 1);

    if (req.stream) {
        const char *sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n";
        send_all(job->sock, sse_hdr, strlen(sse_hdr));
        send_sse_chunk(job->sock, req_id, created, req.model, 1, "", NULL);
    }

    int32_t next_tok = 0;
    int pre_ok = 0;
    if (req.num_vis_tokens > vis_prefix && req.vision_embeds) {
        const float *vis_ptr = req.vision_embeds + (size_t)vis_prefix * (size_t)eng->mcfg.hidden_size;
        pre_ok = tkm_runtime_prefill_multimodal_sample(
            eng->rt, prompt_ids + lcp, (int)n_prompt - lcp,
            eng->vcfg.image_token_id, vis_ptr, req.num_vis_tokens - vis_prefix, &next_tok);
    } else {
        pre_ok = tkm_runtime_prefill_sample_tokens(eng->rt, prompt_ids + lcp, (int)n_prompt - lcp, &next_tok);
    }
    if (pre_ok && eng->draft_rt) {
        int32_t dummy_d = 0;
        tkm_runtime_prefill_sample_tokens(eng->draft_rt, prompt_ids + lcp, (int)n_prompt - lcp, &dummy_d);
    }

    TkmUtf8Stream utf8;
    tkm_utf8_stream_init(&utf8);
    SrvBuf full_out = {NULL, 0, 0};
    int gen_cnt = 0;
    const char *finish_reason = "length";
    int use_spec = (!gram && (eng->draft_rt != NULL || eng->spec_ngram > 0)) ? 1 : 0;

    if (pre_ok && req.max_tokens > 0 && !hf_is_stop_token(&eng->mcfg, next_tok)) {
        char piece[512];
        if (tkm_tokenizer_decode_stream(eng->tok, &utf8, next_tok, 1, piece, sizeof(piece)) > 0 && piece[0]) {
            if (req.stream) send_sse_chunk(job->sock, req_id, created, req.model, 0, piece, NULL);
            else            sbuf_append(&full_out, piece);
        }
        append_cached_tok(eng, next_tok);
        gen_cnt = 1;

        int gram_done = 0;
        if (gram) {
            tkm_grammar_accept_token(gram, next_tok);
            if (tkm_grammar_is_complete(gram)) { gram_done = 1; finish_reason = "stop"; }
        }

        while (!gram_done && gen_cnt < req.max_tokens) {
            if (tkm_runtime_get_kv_cache_pos(eng->rt) >= eng->max_seq - 2) break;

            if (gram) {
                tkm_grammar_compute_bitmask(gram, bitmask, eng->mcfg.vocab_size);
                tkm_runtime_set_vocab_bitmask(eng->rt, bitmask, eng->mcfg.vocab_size);
                int32_t prev_tok = next_tok;
                if (!tkm_runtime_decode_sample_token(eng->rt, &prev_tok, &next_tok)) break;
                if (hf_is_stop_token(&eng->mcfg, next_tok)) { finish_reason = "stop"; break; }
                if (tkm_tokenizer_decode_stream(eng->tok, &utf8, next_tok, 1, piece, sizeof(piece)) > 0 && piece[0]) {
                    if (req.stream) send_sse_chunk(job->sock, req_id, created, req.model, 0, piece, NULL);
                    else            sbuf_append(&full_out, piece);
                }
                append_cached_tok(eng, next_tok);
                gen_cnt++;
                tkm_grammar_accept_token(gram, next_tok);
                if (tkm_grammar_is_complete(gram)) { finish_reason = "stop"; break; }
            } else if (use_spec) {
                int cur_kv = tkm_runtime_get_kv_cache_pos(eng->rt);
                int avail  = eng->max_seq - cur_kv - 2;
                int k_req  = eng->draft_rt ? eng->spec_k : eng->spec_ngram;
                if (k_req > TKM_MAX_SPEC_DRAFT) k_req = TKM_MAX_SPEC_DRAFT;
                if (k_req > avail) k_req = avail;

                int32_t draft[TKM_MAX_SPEC_DRAFT];
                int k = 0;
                if (k_req > 0) {
                    if (eng->draft_rt) {
                        int32_t d_in = next_tok;
                        for (int s = 0; s < k_req; s++) {
                            int32_t d_out = 0;
                            if (!tkm_runtime_decode_sample_token(eng->draft_rt, &d_in, &d_out)) break;
                            draft[k++] = d_out;
                            if (hf_is_stop_token(&eng->mcfg, d_out)) break;
                            d_in = d_out;
                        }
                    } else {
                        k = tkm_speculative_ngram_propose(eng->cached_tokens, eng->cached_len, 2, 5, k_req, draft);
                    }
                }

                if (k <= 0) {
                    int32_t prev_tok = next_tok;
                    if (!tkm_runtime_decode_sample_token(eng->rt, &prev_tok, &next_tok)) break;
                    if (hf_is_stop_token(&eng->mcfg, next_tok)) { finish_reason = "stop"; break; }
                    if (tkm_tokenizer_decode_stream(eng->tok, &utf8, next_tok, 1, piece, sizeof(piece)) > 0 && piece[0]) {
                        if (req.stream) send_sse_chunk(job->sock, req_id, created, req.model, 0, piece, NULL);
                        else            sbuf_append(&full_out, piece);
                    }
                    append_cached_tok(eng, next_tok);
                    gen_cnt++;
                    if (eng->draft_rt) {
                        int tpos = tkm_runtime_get_kv_cache_pos(eng->rt);
                        int dpos = tkm_runtime_get_kv_cache_pos(eng->draft_rt);
                        if (dpos < tpos) {
                            int32_t dummy_d = 0;
                            tkm_runtime_decode_sample_token(eng->draft_rt, &prev_tok, &dummy_d);
                        }
                    }
                } else {
                    int32_t verify_buf[TKM_MAX_SPEC_DRAFT + 1];
                    verify_buf[0] = next_tok;
                    for (int s = 0; s < k; s++) verify_buf[1 + s] = draft[s];
                    int32_t emitted[TKM_MAX_SPEC_DRAFT + 1];
                    int n_emit = 0;
                    if (!tkm_runtime_verify_speculative_tokens(eng->rt, verify_buf, k, emitted, &n_emit) || n_emit <= 0) break;

                    int stopped = 0;
                    for (int e = 0; e < n_emit; e++) {
                        int32_t te = emitted[e];
                        if (hf_is_stop_token(&eng->mcfg, te)) {
                            int want = cur_kv + 1 + e;
                            tkm_runtime_set_kv_cache_pos(eng->rt, want);
                            if (eng->draft_rt) {
                                int dpos = tkm_runtime_get_kv_cache_pos(eng->draft_rt);
                                if (dpos > want) {
                                    tkm_runtime_set_kv_cache_pos(eng->draft_rt, want);
                                } else if (dpos < want) {
                                    int32_t dummy_d = 0;
                                    tkm_runtime_decode_sample_token(eng->draft_rt, &draft[k - 1], &dummy_d);
                                }
                            }
                            finish_reason = "stop";
                            stopped = 1;
                            break;
                        }
                        if (tkm_tokenizer_decode_stream(eng->tok, &utf8, te, 1, piece, sizeof(piece)) > 0 && piece[0]) {
                            if (req.stream) send_sse_chunk(job->sock, req_id, created, req.model, 0, piece, NULL);
                            else            sbuf_append(&full_out, piece);
                        }
                        append_cached_tok(eng, te);
                        gen_cnt++;
                        next_tok = te;
                        if (gen_cnt >= req.max_tokens) {
                            if (e + 1 < n_emit) tkm_runtime_set_kv_cache_pos(eng->rt, cur_kv + 1 + e);
                            stopped = 1;
                            break;
                        }
                    }
                    if (stopped) break;
                    if (eng->draft_rt) {
                        int tpos = tkm_runtime_get_kv_cache_pos(eng->rt);
                        int dpos = tkm_runtime_get_kv_cache_pos(eng->draft_rt);
                        if (dpos > tpos) tkm_runtime_set_kv_cache_pos(eng->draft_rt, tpos);
                        else if (dpos < tpos) {
                            int32_t dummy_d = 0;
                            tkm_runtime_decode_sample_token(eng->draft_rt, &emitted[n_emit - 2], &dummy_d);
                        }
                    }
                }
            } else {
                int32_t prev_tok = next_tok;
                if (!tkm_runtime_decode_sample_token(eng->rt, &prev_tok, &next_tok)) break;
                if (hf_is_stop_token(&eng->mcfg, next_tok)) { finish_reason = "stop"; break; }
                if (tkm_tokenizer_decode_stream(eng->tok, &utf8, next_tok, 1, piece, sizeof(piece)) > 0 && piece[0]) {
                    if (req.stream) send_sse_chunk(job->sock, req_id, created, req.model, 0, piece, NULL);
                    else            sbuf_append(&full_out, piece);
                }
                append_cached_tok(eng, next_tok);
                gen_cnt++;
            }
        }
    } else if (pre_ok && hf_is_stop_token(&eng->mcfg, next_tok)) {
        finish_reason = "stop";
    }

    if (gram) {
        tkm_runtime_set_vocab_bitmask(eng->rt, NULL, 0);
        tkm_grammar_free(gram);
        free(bitmask);
    }

    int valid_kv = tkm_runtime_get_kv_cache_pos(eng->rt);
    if (eng->draft_rt) {
        int d_kv = tkm_runtime_get_kv_cache_pos(eng->draft_rt);
        if (d_kv < valid_kv) valid_kv = d_kv;
    }
    if (eng->cached_len > valid_kv) eng->cached_len = valid_kv;

    char tail[512];
    if (tkm_utf8_stream_flush(&utf8, tail, sizeof(tail)) > 0 && tail[0]) {
        if (req.stream) send_sse_chunk(job->sock, req_id, created, req.model, 0, tail, NULL);
        else            sbuf_append(&full_out, tail);
    }

    if (req.stream) {
        send_sse_chunk(job->sock, req_id, created, req.model, 0, NULL, finish_reason);
        send_all(job->sock, "data: [DONE]\n\n", 14);
    } else {
        SrvBuf resp = {NULL, 0, 0};
        char head[256];
        snprintf(head, sizeof(head),
            "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":", req_id, created);
        sbuf_append(&resp, head);
        sbuf_append_json_str(&resp, req.model, strlen(req.model));
        sbuf_append(&resp, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        sbuf_append_json_str(&resp, full_out.data ? full_out.data : "", full_out.len);
        sbuf_append(&resp, "},\"finish_reason\":");
        sbuf_append_json_str(&resp, finish_reason, strlen(finish_reason));
        char usage[256];
        snprintf(usage, sizeof(usage),
            "}],\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu,"
            "\"prompt_tokens_details\":{\"cached_tokens\":%d}}}",
            n_prompt, gen_cnt, n_prompt + (size_t)gen_cnt, lcp);
        sbuf_append(&resp, usage);
        send_http_json(job->sock, 200, "OK", resp.data ? resp.data : "{}");
        free(resp.data);
    }

    free(full_out.data);
    free(prompt_ids);
    free_parsed_chat_req(&req);
    tkm_close_sock(job->sock);
}

#ifdef _WIN32
static unsigned __stdcall worker_thread_main(void *arg)
#else
static void *worker_thread_main(void *arg)
#endif
{
    SrvEngine *eng = (SrvEngine*)arg;
    for (;;) {
        SrvJob job;
        memset(&job, 0, sizeof(job));
        srv_mutex_lock(&eng->queue.mu);
        while (eng->queue.count == 0 && !eng->queue.shutdown) {
            srv_cond_wait(&eng->queue.not_empty, &eng->queue.mu);
        }
        if (eng->queue.shutdown && eng->queue.count == 0) {
            srv_mutex_unlock(&eng->queue.mu);
            break;
        }
        job = eng->queue.items[eng->queue.head];
        eng->queue.head = (eng->queue.head + 1) % SRV_QUEUE_CAP;
        eng->queue.count--;
        srv_mutex_unlock(&eng->queue.mu);

        process_chat_job(eng, &job);
        free(job.body);

        srv_mutex_lock(&eng->queue.mu);
        eng->queue.completed_reqs++;
        if (eng->queue.max_requests > 0 && eng->queue.completed_reqs >= eng->queue.max_requests) {
            eng->queue.shutdown = 1;
            eng->queue.active_exit = 1;
        }
        srv_mutex_unlock(&eng->queue.mu);
    }
#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}

/* =========================================================================
   HTTP Socket Reader & Dispatcher
   ========================================================================= */
static int find_ci_header_int(const char *hdr, const char *name, size_t *out_val) {
    size_t nlen = strlen(name);
    for (const char *p = hdr; *p; p++) {
        int match = 1;
        for (size_t i = 0; i < nlen; i++) {
            char a = (char)tolower((unsigned char)p[i]);
            char b = (char)tolower((unsigned char)name[i]);
            if (a != b) { match = 0; break; }
        }
        if (match && (p == hdr || p[-1] == '\n')) {
            const char *q = p + nlen;
            while (*q == ' ' || *q == '\t') q++;
            *out_val = (size_t)strtoull(q, NULL, 10);
            return 1;
        }
    }
    return 0;
}

static int read_http_request(tkm_sock_t sock, char *method, size_t mcap, char *path, size_t pcap,
                             char **out_body, size_t *out_blen) {
    size_t cap = 16384, len = 0;
    char *buf = (char*)malloc(cap);
    if (!buf) return 0;

    char *hdr_end = NULL;
    while (!hdr_end) {
        if (len + 4096 >= cap) {
            if (cap >= 4 * 1024 * 1024) { free(buf); return 0; }
            cap *= 2;
            char *nb = (char*)realloc(buf, cap);
            if (!nb) { free(buf); return 0; }
            buf = nb;
        }
#ifdef _WIN32
        int n = recv(sock, buf + len, 4095, 0);
#else
        ssize_t n = recv(sock, buf + len, 4095, 0);
#endif
        if (n <= 0) { free(buf); return 0; }
        len += (size_t)n;
        buf[len] = '\0';
        hdr_end = strstr(buf, "\r\n\r\n");
    }

    *hdr_end = '\0';
    size_t hdr_bytes = (size_t)(hdr_end - buf) + 4;
    if (sscanf(buf, "%15s %255s", method, path) != 2) {
        (void)mcap; (void)pcap;
        free(buf);
        return 0;
    }

    size_t clen = 0;
    find_ci_header_int(buf, "content-length:", &clen);
    if (clen > 16ULL * 1024ULL * 1024ULL) { free(buf); return 0; }

    size_t have_body = (len > hdr_bytes) ? (len - hdr_bytes) : 0;
    char *body = (char*)malloc(clen + 1);
    if (!body) { free(buf); return 0; }
    if (have_body > 0) {
        size_t cp = have_body < clen ? have_body : clen;
        memcpy(body, buf + hdr_bytes, cp);
        have_body = cp;
    }
    free(buf);

    while (have_body < clen) {
#ifdef _WIN32
        int n = recv(sock, body + have_body, (int)(clen - have_body), 0);
#else
        ssize_t n = recv(sock, body + have_body, clen - have_body, 0);
#endif
        if (n <= 0) { free(body); return 0; }
        have_body += (size_t)n;
    }
    body[clen] = '\0';
    *out_body = body;
    *out_blen = clen;
    return 1;
}

static void print_usage(const char *prog) {
    printf("Tokamak v8.0.0 Pure-C OpenAI Vision & Text Server\n"
           "Usage: %s --model-dir <dir> [options]\n"
           "Options:\n"
           "  --model-dir <dir>         Base HuggingFace model/VLM folder\n"
           "  --host <ip>               Bind host IP (default 127.0.0.1)\n"
           "  --port <port>             Listen TCP port (default 8080)\n"
           "  --model-id <name>         Model identifier exposed in /v1/models\n"
           "  --quant <mode>            Weight quant: auto|w4a16|w8a16|fp16\n"
           "  --emb-quant <mode>        Embedding quant: fp16|w8a16|w4a16\n"
           "  --kv-quant <mode>         KV-Cache quant: fp16|int8|int4\n"
           "  --group-size <N>          Quantization group size (default 128)\n"
           "  --split                   Enable dynamic VLM high-res tile splitting\n"
           "  --no-split                Force fast 1-crop global VLM encoding (default)\n"
           "  --max-seq <N>             KV-Cache context capacity (default 2048)\n"
           "  --chunk-seq <N>           Prefill chunk window (default 64)\n"
           "  --lora <path>             Default LoRA adapter folder\n"
           "  --lora-named <name=path>  Register named adapter for hot-swapping\n"
           "  --draft-model <dir>       Optional smaller draft model for speculative decode\n"
           "  --draft-quant <mode>      Draft quantization: auto|w4a16|w8a16|fp16\n"
           "  --spec-k <N>              Draft lookahead steps (default 5)\n"
           "  --spec-ngram [N]          N-gram prompt-lookup speculation (default N=5)\n"
           "  --no-think                Default Qwen3 fast direct mode\n"
           "  --max-requests <N>        Exit cleanly after serving N chat completions\n",
           prog);
}

int main(int argc, char **argv) {
    hf_setup_utf8_console(&argc, &argv);

    const char *model_dir       = NULL;
    const char *draft_dir       = NULL;
    const char *host            = "127.0.0.1";
    const char *model_id_arg    = NULL;
    const char *quant_cli       = "auto";
    const char *draft_quant_cli = "auto";
    const char *emb_quant_cli   = "fp16";
    const char *kv_quant_cli    = "fp16";
    const char *lora_def_arg    = NULL;
    const char *named_lora_args[SRV_MAX_LORAS];
    int         n_named_loras   = 0;
    int         port            = 8080;
    int         group_override  = 0;
    int         max_seq         = 2048;
    int         chunk_seq       = 64;
    int         spec_k          = 5;
    int         spec_ngram      = 0;
    int         no_think        = 0;
    int         do_split        = 0;
    int         max_requests    = 0;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--model-dir") && i + 1 < argc)        model_dir = argv[++i];
        else if (!strcmp(argv[i], "--draft-model") && i + 1 < argc) draft_dir = argv[++i];
        else if (!strcmp(argv[i], "--host") && i + 1 < argc)        host = argv[++i];
        else if (!strcmp(argv[i], "--port") && i + 1 < argc)        port = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--model-id") && i + 1 < argc)    model_id_arg = argv[++i];
        else if (!strcmp(argv[i], "--quant") && i + 1 < argc)       quant_cli = argv[++i];
        else if (!strcmp(argv[i], "--draft-quant") && i + 1 < argc) draft_quant_cli = argv[++i];
        else if (!strcmp(argv[i], "--emb-quant") && i + 1 < argc)   emb_quant_cli = argv[++i];
        else if (!strcmp(argv[i], "--kv-quant") && i + 1 < argc)    kv_quant_cli = argv[++i];
        else if (!strcmp(argv[i], "--group-size") && i + 1 < argc)  group_override = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-seq") && i + 1 < argc)     max_seq = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--chunk-seq") && i + 1 < argc)   chunk_seq = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--lora") && i + 1 < argc)        lora_def_arg = argv[++i];
        else if (!strcmp(argv[i], "--lora-named") && i + 1 < argc) {
            if (n_named_loras < SRV_MAX_LORAS) named_lora_args[n_named_loras++] = argv[++i];
        }
        else if (!strcmp(argv[i], "--spec-k") && i + 1 < argc)      spec_k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--spec-ngram")) {
            spec_ngram = 5;
            if (i + 1 < argc && isdigit((unsigned char)argv[i + 1][0])) spec_ngram = atoi(argv[++i]);
        }
        else if (!strcmp(argv[i], "--no-think"))                    no_think = 1;
        else if (!strcmp(argv[i], "--split"))                       do_split = 1;
        else if (!strcmp(argv[i], "--no-split"))                    do_split = 0;
        else if (!strcmp(argv[i], "--max-requests") && i + 1 < argc) max_requests = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            print_usage(argv[0]);
            return 0;
        }
    }
    if (!model_dir) {
        print_usage(argv[0]);
        return 1;
    }

#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        fprintf(stderr, "[Error] WSAStartup failed.\n");
        return 1;
    }
#else
    signal(SIGPIPE, SIG_IGN);
#endif

    SrvEngine *eng = (SrvEngine*)calloc(1, sizeof(SrvEngine));
    eng->max_seq    = max_seq;
    eng->chunk_seq  = chunk_seq;
    eng->spec_k     = spec_k;
    eng->spec_ngram = spec_ngram;
    eng->no_think   = no_think;
    eng->def_scfg   = tkm_sample_cfg_default();
    eng->def_scfg.repetition_penalty = 1.05f;
    eng->queue.max_requests = max_requests;
    srv_mutex_init(&eng->queue.mu);
    srv_cond_init(&eng->queue.not_empty);

    char cfg_path[512], tok_path[512];
    snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", model_dir);
    snprintf(tok_path, sizeof(tok_path), "%s/tokenizer.json", model_dir);
    if (!hf_parse_config_json(cfg_path, &eng->mcfg)) {
        fprintf(stderr, "[Error] Failed to parse config: %s\n", cfg_path);
        return 1;
    }
    hf_inspect_safetensors_dir(model_dir, &eng->mcfg);
    hf_apply_quant_flags(&eng->mcfg, quant_cli, emb_quant_cli, kv_quant_cli, group_override);

    if (model_id_arg) {
        snprintf(eng->model_id, sizeof(eng->model_id), "%s", model_id_arg);
    } else {
        const char *s1 = strrchr(model_dir, '/');
        const char *s2 = strrchr(model_dir, '\\');
        const char *base = (s1 && s2) ? (s1 > s2 ? s1 + 1 : s2 + 1) : (s1 ? s1 + 1 : (s2 ? s2 + 1 : model_dir));
        snprintf(eng->model_id, sizeof(eng->model_id), "%s", base[0] ? base : eng->mcfg.model_type);
    }

    char init_lora_file[1024] = "";
    if (lora_def_arg) {
        eng->has_default_lora = 1;
        hf_resolve_lora_paths(lora_def_arg, &eng->mcfg, init_lora_file, sizeof(init_lora_file));
        snprintf(eng->loras[0].name, sizeof(eng->loras[0].name), "default");
        snprintf(eng->loras[0].weights_file, sizeof(eng->loras[0].weights_file), "%s", init_lora_file);
        eng->num_loras = 1;
        snprintf(eng->active_lora, sizeof(eng->active_lora), "default");
    }
    for (int i = 0; i < n_named_loras && eng->num_loras < SRV_MAX_LORAS; i++) {
        const char *eq = strchr(named_lora_args[i], '=');
        if (!eq || eq == named_lora_args[i]) continue;
        SrvLoraEntry *le = &eng->loras[eng->num_loras];
        size_t nlen = (size_t)(eq - named_lora_args[i]);
        if (nlen >= sizeof(le->name)) nlen = sizeof(le->name) - 1;
        memcpy(le->name, named_lora_args[i], nlen);
        le->name[nlen] = '\0';
        hf_resolve_lora_paths(eq + 1, &eng->mcfg, le->weights_file, sizeof(le->weights_file));
        if (!init_lora_file[0]) {
            snprintf(init_lora_file, sizeof(init_lora_file), "%s", le->weights_file);
            snprintf(eng->active_lora, sizeof(eng->active_lora), "%s", le->name);
        }
        eng->num_loras++;
    }

    eng->tok = tkm_tokenizer_load(tok_path);
    if (!eng->tok) {
        fprintf(stderr, "[Error] Failed to load tokenizer: %s\n", tok_path);
        return 1;
    }
    hf_register_stop_tokens(eng->tok, &eng->mcfg);
    eng->tmpl     = tkm_tokenizer_detect_chat_template(eng->tok);
    eng->is_qwen3 = (!strcmp(eng->mcfg.model_type, "qwen3")) ? 1 : 0;

    printf("=== [Tokamak v8.0.0 Pure-C OpenAI Vision & Text Server] ===\n");
    printf("  Model      : %s (%s, %dL, H=%d, V=%d)\n",
           eng->model_id, eng->mcfg.model_type, eng->mcfg.num_hidden_layers,
           eng->mcfg.hidden_size, eng->mcfg.vocab_size);
    double t0 = hf_now_ms();
    eng->rt = hf_compile_and_load_runtime(model_dir, &eng->mcfg, chunk_seq, max_seq, init_lora_file, NULL);
    if (!eng->rt) {
        fprintf(stderr, "[Error] Failed to ignite Tokamak runtime.\n");
        return 1;
    }
    if (hf_parse_vision_config(cfg_path, &eng->mcfg, &eng->vcfg)) {
        eng->vision_rt = hf_compile_and_load_vision_runtime(model_dir, &eng->vcfg, NULL);
        if (!eng->vision_rt) {
            fprintf(stderr, "[Error] Failed to ignite vision runtime.\n");
            return 1;
        }
        eng->do_img_split = do_split;
        printf("  Vision     : ViT+PixelShuffle (%dL, %dx%d, patch=%d, sf=%d, %d vis-tok/crop)\n",
               eng->vcfg.vision_layers, eng->vcfg.image_size, eng->vcfg.image_size,
               eng->vcfg.patch_size, eng->vcfg.scale_factor, eng->vcfg.image_seq_len);
    }
    printf("  Ready in   : %.1f ms | Endpoint: http://%s:%d/v1/chat/completions\n", hf_now_ms() - t0, host, port);
    fflush(stdout);

    if (draft_dir) {
        char dcfg_path[512];
        snprintf(dcfg_path, sizeof(dcfg_path), "%s/config.json", draft_dir);
        HfModelConfig dcfg;
        if (hf_parse_config_json(dcfg_path, &dcfg)) {
            hf_inspect_safetensors_dir(draft_dir, &dcfg);
            hf_apply_quant_flags(&dcfg, draft_quant_cli, "fp16", kv_quant_cli, group_override);
            eng->draft_rt = hf_compile_and_load_runtime(draft_dir, &dcfg, chunk_seq, max_seq, NULL, NULL);
        }
    }

    eng->cached_tokens = (int32_t*)malloc((size_t)max_seq * sizeof(int32_t));

#ifdef _WIN32
    HANDLE worker_thr = (HANDLE)_beginthreadex(NULL, 0, worker_thread_main, eng, 0, NULL);
#else
    pthread_t worker_thr;
    pthread_create(&worker_thr, NULL, worker_thread_main, eng);
#endif

    tkm_sock_t lsock = socket(AF_INET, SOCK_STREAM, 0);
    if (lsock == TKM_INVALID_SOCK) {
        fprintf(stderr, "[Error] socket() failed.\n");
        return 1;
    }
    int opt_yes = 1;
    setsockopt(lsock, SOL_SOCKET, SO_REUSEADDR, (const char*)&opt_yes, sizeof(opt_yes));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) <= 0) addr.sin_addr.s_addr = htonl(INADDR_ANY);

    if (bind(lsock, (struct sockaddr*)&addr, sizeof(addr)) != 0 || listen(lsock, 64) != 0) {
        fprintf(stderr, "[Error] Failed to bind/listen on %s:%d.\n", host, port);
        tkm_close_sock(lsock);
        return 1;
    }

    for (;;) {
        srv_mutex_lock(&eng->queue.mu);
        int exit_now = eng->queue.active_exit;
        srv_mutex_unlock(&eng->queue.mu);
        if (exit_now) break;

        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(lsock, &rfds);
        struct timeval tv;
        tv.tv_sec  = 0;
        tv.tv_usec = 100000;
        int sel = select((int)lsock + 1, &rfds, NULL, NULL, &tv);
        if (sel <= 0) continue;

        tkm_sock_t csock = accept(lsock, NULL, NULL);
        if (csock == TKM_INVALID_SOCK) continue;
        setsockopt(csock, IPPROTO_TCP, TCP_NODELAY, (const char*)&opt_yes, sizeof(opt_yes));

        char method[16] = "", path[256] = "";
        char *body = NULL;
        size_t blen = 0;
        if (!read_http_request(csock, method, sizeof(method), path, sizeof(path), &body, &blen)) {
            tkm_close_sock(csock);
            continue;
        }

        if (!strcmp(method, "OPTIONS")) {
            const char *opt_resp =
                "HTTP/1.1 204 No Content\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                "Connection: close\r\n\r\n";
            send_all(csock, opt_resp, strlen(opt_resp));
            free(body);
            tkm_close_sock(csock);
            continue;
        }
        if (!strcmp(method, "GET") && !strcmp(path, "/health")) {
            char hbuf[256];
            snprintf(hbuf, sizeof(hbuf), "{\"status\":\"ok\",\"model\":\"%s\",\"kv_pos\":%d}",
                     eng->model_id, tkm_runtime_get_kv_cache_pos(eng->rt));
            send_http_json(csock, 200, "OK", hbuf);
            free(body);
            tkm_close_sock(csock);
            continue;
        }
        if (!strcmp(method, "GET") && !strcmp(path, "/v1/models")) {
            SrvBuf mb = {NULL, 0, 0};
            sbuf_append(&mb, "{\"object\":\"list\",\"data\":[{\"id\":");
            sbuf_append_json_str(&mb, eng->model_id, strlen(eng->model_id));
            sbuf_append(&mb, ",\"object\":\"model\",\"owned_by\":\"tokamak\"}");
            for (int i = 0; i < eng->num_loras; i++) {
                char lid[200];
                snprintf(lid, sizeof(lid), "%s:%s", eng->model_id, eng->loras[i].name);
                sbuf_append(&mb, ",{\"id\":");
                sbuf_append_json_str(&mb, lid, strlen(lid));
                sbuf_append(&mb, ",\"object\":\"model\",\"owned_by\":\"tokamak-lora\"}");
            }
            sbuf_append(&mb, "]}");
            send_http_json(csock, 200, "OK", mb.data ? mb.data : "{}");
            free(mb.data);
            free(body);
            tkm_close_sock(csock);
            continue;
        }
        if (!strcmp(method, "POST") && !strcmp(path, "/v1/chat/completions")) {
            srv_mutex_lock(&eng->queue.mu);
            if (eng->queue.count >= SRV_QUEUE_CAP) {
                srv_mutex_unlock(&eng->queue.mu);
                send_http_json(csock, 503, "Service Unavailable", "{\"error\":{\"message\":\"Server queue full\"}}");
                free(body);
                tkm_close_sock(csock);
                continue;
            }
            eng->queue.items[eng->queue.tail].sock     = csock;
            eng->queue.items[eng->queue.tail].body     = body;
            eng->queue.items[eng->queue.tail].body_len = blen;
            eng->queue.tail = (eng->queue.tail + 1) % SRV_QUEUE_CAP;
            eng->queue.count++;
            srv_cond_signal(&eng->queue.not_empty);
            srv_mutex_unlock(&eng->queue.mu);
            continue;
        }

        send_http_json(csock, 404, "Not Found", "{\"error\":{\"message\":\"Endpoint not found\"}}");
        free(body);
        tkm_close_sock(csock);
    }

    tkm_close_sock(lsock);
    srv_mutex_lock(&eng->queue.mu);
    eng->queue.shutdown = 1;
    srv_cond_broadcast(&eng->queue.not_empty);
    srv_mutex_unlock(&eng->queue.mu);

#ifdef _WIN32
    WaitForSingleObject(worker_thr, INFINITE);
    CloseHandle(worker_thr);
    WSACleanup();
#else
    pthread_join(worker_thr, NULL);
#endif

    free(eng->cached_tokens);
    if (eng->vision_rt) tkm_runtime_free(eng->vision_rt);
    if (eng->draft_rt) tkm_runtime_free(eng->draft_rt);
    tkm_runtime_free(eng->rt);
    tkm_tokenizer_free(eng->tok);
    srv_cond_free(&eng->queue.not_empty);
    srv_mutex_free(&eng->queue.mu);
    free(eng);
    return 0;
}
