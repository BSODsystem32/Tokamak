// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 Tokamak Authors
// Pure-C OpenAI-Compatible Inference Server (v10.0.0: GGUF, MoE, Multi-Slot KV, Embeddings, Tools, Vision)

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
#include <poll.h>
typedef int tkm_sock_t;
#define TKM_INVALID_SOCK (-1)
#define tkm_close_sock close
#endif

#include <time.h>
#include <math.h>
#include <errno.h>
#include <limits.h>
#include "hf_vlm_common.h"
#include "hf_whisper_common.h"
#include "hf_diffusion_common.h"
#include "tkm_grammar.h"

/* =========================================================================
   v12.3.0 Graceful Shutdown Signal Handler & Non-Blocking Disconnect Probe
   ========================================================================= */
static volatile int g_srv_stop_requested = 0;

#ifdef _WIN32
static BOOL WINAPI srv_win_ctrl_handler(DWORD ctrl_type) {
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT ||
        ctrl_type == CTRL_CLOSE_EVENT || ctrl_type == CTRL_SHUTDOWN_EVENT) {
        g_srv_stop_requested = 1;
        return TRUE;
    }
    return FALSE;
}
#else
static void srv_posix_sig_handler(int sig) {
    (void)sig;
    g_srv_stop_requested = 1;
}
#endif

static int srv_sock_is_disconnected(tkm_sock_t sock) {
    if (sock == TKM_INVALID_SOCK) return 1;
#ifdef _WIN32
    WSAPOLLFD pfd;
    pfd.fd      = sock;
    pfd.events  = POLLRDNORM;
    pfd.revents = 0;
    int rc = WSAPoll(&pfd, 1, 0);
    if (rc < 0) return 1;
    if (rc == 0) return 0;
    if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) return 1;
    if (pfd.revents & POLLRDNORM) {
        char tmp;
        int n = recv(sock, &tmp, 1, MSG_PEEK);
        if (n == 0) return 1;
        if (n < 0 && WSAGetLastError() != WSAEWOULDBLOCK) return 1;
    }
    return 0;
#else
    struct pollfd pfd;
    pfd.fd      = sock;
    pfd.events  = POLLIN;
    pfd.revents = 0;
    int rc = poll(&pfd, 1, 0);
    if (rc < 0) return (errno == EINTR) ? 0 : 1;
    if (rc == 0) return 0;
    if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) return 1;
    if (pfd.revents & POLLIN) {
        char tmp;
        ssize_t n = recv(sock, &tmp, 1, MSG_PEEK);
        if (n == 0) return 1;
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return 1;
    }
    return 0;
#endif
}

static int srv_consttime_eq(const char *a, const char *b) {
    size_t la = strlen(a), lb = strlen(b);
    size_t n = la < lb ? la : lb;
    unsigned char diff = (unsigned char)(la ^ lb);
    for (size_t i = 0; i < n; i++) diff |= (unsigned char)(a[i] ^ b[i]);
    return diff == 0;
}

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
#define SRV_QUEUE_CAP    32
#define SRV_MAX_LORAS    16
#define SRV_MAX_KV_SLOTS 16
#define SRV_MAX_TOOLS    16
#define SRV_MAX_TCALLS   8

enum {
    SRV_JOB_CHAT               = 0,
    SRV_JOB_EMBEDDINGS         = 1,
    SRV_JOB_AUDIO_TRANSCRIBE   = 2,
    SRV_JOB_AUDIO_TRANSLATE    = 3,
    SRV_JOB_IMAGE_GEN          = 4,
    SRV_JOB_IMAGE_EDIT         = 5
};

enum {
    SRV_TOOL_NONE      = 0,
    SRV_TOOL_AUTO      = 1,
    SRV_TOOL_REQUIRED  = 2,
    SRV_TOOL_FORCED_FN = 3
};

typedef struct {
    char name[64];
    char weights_file[1024];
} SrvLoraEntry;

typedef struct {
    int            used;
    int            dirty_on_gpu;
    uint64_t       lru_tick;
    char           lora_name[64];
    uint64_t       img_hash;
    int32_t       *tokens;
    int            len;
    TkmKvSnapshot *snap;
    TkmKvSnapshot *draft_snap;
} SrvKvSlot;

typedef struct {
    tkm_sock_t sock;
    char      *body;
    size_t     body_len;
    char       content_type[256];
    int        job_kind;
    double     queued_ms;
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
    uint64_t requests_total;
    uint64_t requests_completed;
    uint64_t requests_cancelled;
    uint64_t requests_auth_failed;
    uint64_t requests_503;
    uint64_t prompt_tokens_total;
    uint64_t completion_tokens_total;
    uint64_t prefill_chunks_total;
    double   ttft_ms_sum;
    uint64_t ttft_count;
    double   tpot_ms_sum;
    uint64_t tpot_count;
    int      active_prefill_slots;
    int      active_decode_slots;
} SrvMetrics;

typedef struct {
    char             model_id[128];
    char             api_key[4096];
    HfModelConfig    mcfg;
    TkmTokenizer    *tok;
    TkmVocabTrie    *vocab_trie;
    TkmRuntime      *rt;
    TkmRuntime      *draft_rt;
    TkmChatTemplate  tmpl;
    int              is_qwen3;
    int              no_think;
    int              max_seq;
    int              chunk_seq;
    int              prefill_chunk;
    int              spec_k;
    int              spec_ngram;
    TkmSampleCfg     def_scfg;
    int32_t          tool_open_id;
    int32_t          tool_close_id;

    /* Named Hot LoRA adapters */
    SrvLoraEntry     loras[SRV_MAX_LORAS];
    int              num_loras;
    int              has_default_lora;
    char             active_lora[64];

    /* Optional Vision Encoder (VLM OpenAI image_url) */
    HfVisionConfig   vcfg;
    TkmRuntime      *vision_rt;
    int              do_img_split;

    /* v11.0.0 Paged KV-Cache Continuous Batching & Whisper ASR */
    int              paged_kv_enabled;
    int              max_batch;
    int              kv_blocks;
    int              has_whisper;
    char             whisper_id[128];
    HfWhisperContext whisper;

    /* v12.0.0 Generative Diffusion & Flow-Matching Pipeline (/v1/images/generations) */
    int                 has_diffusion;
    char                diffusion_id[128];
    HfDiffusionPipeline diffusion;

    /* Multi-Slot LRU Prefix KV-Cache */
    SrvKvSlot        slots[SRV_MAX_KV_SLOTS];
    int              num_kv_slots;
    int              active_slot;
    uint64_t         slot_clock;

    SrvMetrics       metrics;
    SrvQueue         queue;
    int                bench_trace;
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
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Connection: close\r\n\r\n",
        status_code, status_text, blen);
    if (hlen > 0) send_all(sock, hdr, (size_t)hlen);
    if (blen > 0) send_all(sock, json_body, blen);
}

static void send_http_text(tkm_sock_t sock, int status_code, const char *status_text,
                           const char *content_type, const char *body) {
    size_t blen = body ? strlen(body) : 0;
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n\r\n",
        status_code, status_text, content_type, blen);
    if (hlen > 0) send_all(sock, hdr, (size_t)hlen);
    if (blen > 0) send_all(sock, body, blen);
}

static int srv_check_api_key(const SrvEngine *eng, const char *auth_hdr) {
    if (!eng->api_key[0]) return 1;
    if (!auth_hdr || !auth_hdr[0]) return 0;
    const char *p = auth_hdr;
    if (tolower((unsigned char)p[0]) == 'b' && tolower((unsigned char)p[1]) == 'e' &&
        tolower((unsigned char)p[2]) == 'a' && tolower((unsigned char)p[3]) == 'r' &&
        tolower((unsigned char)p[4]) == 'e' && tolower((unsigned char)p[5]) == 'r' &&
        (p[6] == ' ' || p[6] == '\t')) {
        p += 7;
        while (*p == ' ' || *p == '\t') p++;
    }
    return srv_consttime_eq(p, eng->api_key);
}

static void srv_base64_encode(const uint8_t *in, size_t len, SrvBuf *out) {
    static const char b64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = ((uint32_t)in[i]) << 16;
        if (i + 1 < len) v |= ((uint32_t)in[i + 1]) << 8;
        if (i + 2 < len) v |= (uint32_t)in[i + 2];
        char q[4];
        q[0] = b64[(v >> 18) & 0x3Fu];
        q[1] = b64[(v >> 12) & 0x3Fu];
        q[2] = (i + 1 < len) ? b64[(v >> 6) & 0x3Fu] : '=';
        q[3] = (i + 2 < len) ? b64[v & 0x3Fu] : '=';
        sbuf_append_n(out, q, 4);
    }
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

typedef struct {
    char *name;
    char *description;
    char *params_json;
    char *raw_def_json;
} SrvToolDef;

typedef struct {
    char  id[80];
    char *name;
    char *arguments_json;
} SrvEmittedToolCall;

static void send_sse_tool_call_chunk(tkm_sock_t sock, const char *req_id, long created, const char *model,
                                     int tc_idx, const SrvEmittedToolCall *tc) {
    SrvBuf b = {NULL, 0, 0};
    char pfx[256];
    snprintf(pfx, sizeof(pfx),
        "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":",
        req_id, created);
    sbuf_append(&b, pfx);
    sbuf_append_json_str(&b, model, strlen(model));
    char hdr[160];
    snprintf(hdr, sizeof(hdr), ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":%d,\"id\":", tc_idx);
    sbuf_append(&b, hdr);
    sbuf_append_json_str(&b, tc->id, strlen(tc->id));
    sbuf_append(&b, ",\"type\":\"function\",\"function\":{\"name\":");
    sbuf_append_json_str(&b, tc->name ? tc->name : "", tc->name ? strlen(tc->name) : 0);
    sbuf_append(&b, ",\"arguments\":");
    const char *args = tc->arguments_json ? tc->arguments_json : "{}";
    sbuf_append_json_str(&b, args, strlen(args));
    sbuf_append(&b, "}}]},\"finish_reason\":null}]}\n\n");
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
    SrvToolDef   tools[SRV_MAX_TOOLS];
    int          num_tools;
    int          tool_mode;
    int          forced_tool_idx;
    char        *tool_schema_json;
    size_t       tool_schema_len;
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
    /* Security: remote clients must not read server-local files (or UNC/FIFO paths).
       Local paths are only honored when explicitly enabled by the operator. */
    const char *allow = getenv("TKM_ALLOW_LOCAL_IMAGES");
    if (!allow || allow[0] != '1') return 0;
    const char *path = url;
    if (url_len >= 7 && strncmp(url, "file://", 7) == 0) {
        path = url + 7;
#ifdef _WIN32
        if (path[0] == '/' && isalpha((unsigned char)path[1]) && path[2] == ':') path++;
#endif
    }
    if ((path[0] == '/' && path[1] == '/') || (path[0] == '\\' && path[1] == '\\')) return 0;
    return tkm_image_load_file(path, out_img);
}

static void free_parsed_chat_req(ParsedChatReq *r) {
    free(r->gram_spec);
    free(r->prompt_text);
    free(r->vision_embeds);
    free(r->tool_schema_json);
    for (int i = 0; i < r->num_tools; i++) {
        free(r->tools[i].name);
        free(r->tools[i].description);
        free(r->tools[i].params_json);
        free(r->tools[i].raw_def_json);
    }
    memset(r, 0, sizeof(*r));
}

static char *srv_strdup_n(const char *s, size_t n) {
    char *p = (char*)malloc(n + 1);
    if (!p) return NULL;
    if (n > 0) memcpy(p, s, n);
    p[n] = '\0';
    return p;
}

static void append_tool_schema_branch(SrvBuf *sb, const SrvToolDef *td) {
    sbuf_append(sb, "{\"type\":\"object\",\"properties\":{\"name\":{\"const\":");
    sbuf_append_json_str(sb, td->name ? td->name : "", td->name ? strlen(td->name) : 0);
    sbuf_append(sb, "},\"arguments\":");
    sbuf_append(sb, (td->params_json && td->params_json[0]) ? td->params_json : "{\"type\":\"object\"}");
    sbuf_append(sb, "},\"required\":[\"name\",\"arguments\"],\"additionalProperties\":false}");
}

static void build_tools_system_block(const ParsedChatReq *req, SrvBuf *out) {
    sbuf_append(out,
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>\n");
    for (int i = 0; i < req->num_tools; i++) {
        if (req->tool_mode == SRV_TOOL_FORCED_FN && i != req->forced_tool_idx) continue;
        sbuf_append(out, req->tools[i].raw_def_json ? req->tools[i].raw_def_json : "{}");
        sbuf_append(out, "\n");
    }
    sbuf_append(out,
        "</tools>\n\n"
        "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
        "<tool_call>\n"
        "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
        "</tool_call>");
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

    if ((v = find_top_key(body, "tools")) != NULL && *v == '[') {
        const char *tp = skip_ws(v + 1);
        while (tp && *tp && *tp != ']' && out->num_tools < SRV_MAX_TOOLS) {
            if (*tp == ',') { tp = skip_ws(tp + 1); continue; }
            if (*tp != '{') break;
            const char *t_end = hf_find_json_obj_end(tp);
            if (!t_end) break;
            size_t tlen = (size_t)(t_end - tp + 1);
            char *tobj = srv_strdup_n(tp, tlen);
            if (!tobj) break;

            const char *fn_v = find_top_key(tobj, "function");
            if (fn_v && *fn_v == '{') {
                const char *fn_end = hf_find_json_obj_end(fn_v);
                if (fn_end) {
                    char *fobj = srv_strdup_n(fn_v, (size_t)(fn_end - fn_v + 1));
                    if (fobj) {
                        char *tname = NULL;
                        const char *nv = find_top_key(fobj, "name");
                        if (nv && *nv == '"') parse_json_str_alloc(nv, &tname, NULL);
                        if (tname && tname[0]) {
                            SrvToolDef *td = &out->tools[out->num_tools++];
                            td->name = tname;
                            const char *dv = find_top_key(fobj, "description");
                            if (dv && *dv == '"') parse_json_str_alloc(dv, &td->description, NULL);
                            const char *pv = find_top_key(fobj, "parameters");
                            if (pv && *pv == '{') {
                                const char *pend = hf_find_json_obj_end(pv);
                                if (pend) td->params_json = srv_strdup_n(pv, (size_t)(pend - pv + 1));
                            }
                            if (!td->params_json) td->params_json = srv_strdup_n("{\"type\":\"object\"}", 17);
                            td->raw_def_json = srv_strdup_n(tobj, tlen);
                        } else {
                            free(tname);
                        }
                        free(fobj);
                    }
                }
            }
            free(tobj);
            tp = skip_ws(t_end + 1);
        }
    }
    if (out->num_tools > 0) {
        out->tool_mode = SRV_TOOL_AUTO;
        if ((v = find_top_key(body, "tool_choice")) != NULL) {
            if (*v == '"') {
                char *tc = NULL;
                if (parse_json_str_alloc(v, &tc, NULL)) {
                    if (!strcmp(tc, "none")) out->tool_mode = SRV_TOOL_NONE;
                    else if (!strcmp(tc, "required")) out->tool_mode = SRV_TOOL_REQUIRED;
                    else out->tool_mode = SRV_TOOL_AUTO;
                    free(tc);
                }
            } else if (*v == '{') {
                const char *tc_end = hf_find_json_obj_end(v);
                if (tc_end) {
                    char *tcobj = srv_strdup_n(v, (size_t)(tc_end - v + 1));
                    char *wanted = NULL;
                    if (tcobj) {
                        const char *fn_v = find_top_key(tcobj, "function");
                        if (fn_v && *fn_v == '{') {
                            const char *fn_end = hf_find_json_obj_end(fn_v);
                            if (fn_end) {
                                char *fobj = srv_strdup_n(fn_v, (size_t)(fn_end - fn_v + 1));
                                if (fobj) {
                                    const char *nv = find_top_key(fobj, "name");
                                    if (nv && *nv == '"') parse_json_str_alloc(nv, &wanted, NULL);
                                    free(fobj);
                                }
                            }
                        }
                        free(tcobj);
                    }
                    int found_idx = -1;
                    if (wanted) {
                        for (int i = 0; i < out->num_tools; i++) {
                            if (!strcmp(out->tools[i].name, wanted)) { found_idx = i; break; }
                        }
                        free(wanted);
                    }
                    if (found_idx < 0) {
                        free_parsed_chat_req(out);
                        return 0;
                    }
                    out->tool_mode = SRV_TOOL_FORCED_FN;
                    out->forced_tool_idx = found_idx;
                }
            }
        }
        if (out->tool_mode != SRV_TOOL_NONE) {
            SrvBuf sb = {NULL, 0, 0};
            if (out->tool_mode == SRV_TOOL_FORCED_FN) {
                append_tool_schema_branch(&sb, &out->tools[out->forced_tool_idx]);
            } else if (out->num_tools == 1) {
                append_tool_schema_branch(&sb, &out->tools[0]);
            } else {
                sbuf_append(&sb, "{\"anyOf\":[");
                for (int i = 0; i < out->num_tools; i++) {
                    if (i > 0) sbuf_append(&sb, ",");
                    append_tool_schema_branch(&sb, &out->tools[i]);
                }
                sbuf_append(&sb, "]}");
            }
            out->tool_schema_json = sb.data;
            out->tool_schema_len  = sb.len;
        }
    }

    const char *msgs = find_top_key(body, "messages");
    if (!msgs || *msgs != '[') {
        const char *pr = find_top_key(body, "prompt");
        if (pr && *pr == '"') {
            parse_json_str_alloc(pr, &out->prompt_text, NULL);
            return out->prompt_text != NULL;
        }
        free_parsed_chat_req(out);
        return 0;
    }

    SrvBuf tsb = {NULL, 0, 0};
    if (out->num_tools > 0 && out->tool_mode != SRV_TOOL_NONE) {
        build_tools_system_block(out, &tsb);
    }

    SrvBuf pb = {NULL, 0, 0};
    const char *p = skip_ws(msgs + 1);
    int msg_idx = 0;
    int tools_injected = 0;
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
                free(tsb.data);
                free_parsed_chat_req(out);
                return 0;
            }
            content = cb.data;
        }

        const char *emit_role = role ? role : "user";
        SrvBuf final_content = {NULL, 0, 0};
        if (content && content[0]) sbuf_append(&final_content, content);

        if (!strcmp(emit_role, "assistant")) {
            const char *tcv = find_top_key(mobj, "tool_calls");
            if (tcv && *tcv == '[') {
                const char *tp = skip_ws(tcv + 1);
                while (tp && *tp && *tp != ']') {
                    if (*tp == ',') { tp = skip_ws(tp + 1); continue; }
                    if (*tp != '{') break;
                    const char *t_end = hf_find_json_obj_end(tp);
                    if (!t_end) break;
                    char *tcobj = srv_strdup_n(tp, (size_t)(t_end - tp + 1));
                    if (tcobj) {
                        const char *fn_v = find_top_key(tcobj, "function");
                        if (fn_v && *fn_v == '{') {
                            const char *fn_end = hf_find_json_obj_end(fn_v);
                            if (fn_end) {
                                char *fobj = srv_strdup_n(fn_v, (size_t)(fn_end - fn_v + 1));
                                if (fobj) {
                                    char *fn_name = NULL;
                                    const char *nv = find_top_key(fobj, "name");
                                    if (nv && *nv == '"') parse_json_str_alloc(nv, &fn_name, NULL);
                                    const char *av = find_top_key(fobj, "arguments");
                                    char *args_raw = NULL;
                                    if (av && *av == '"') {
                                        parse_json_str_alloc(av, &args_raw, NULL);
                                    } else if (av) {
                                        const char *ae = skip_json_value(av);
                                        if (ae) args_raw = srv_strdup_n(av, (size_t)(ae - av));
                                    }
                                    if (fn_name) {
                                        if (final_content.len > 0) sbuf_append(&final_content, "\n");
                                        sbuf_append(&final_content, "<tool_call>\n{\"name\": ");
                                        sbuf_append_json_str(&final_content, fn_name, strlen(fn_name));
                                        sbuf_append(&final_content, ", \"arguments\": ");
                                        const char *atrim = args_raw ? skip_ws(args_raw) : "{}";
                                        if (atrim[0] == '{' || atrim[0] == '[') sbuf_append(&final_content, atrim);
                                        else sbuf_append_json_str(&final_content, atrim, strlen(atrim));
                                        sbuf_append(&final_content, "}\n</tool_call>");
                                    }
                                    free(fn_name);
                                    free(args_raw);
                                    free(fobj);
                                }
                            }
                        }
                        free(tcobj);
                    }
                    tp = skip_ws(t_end + 1);
                }
            }
        } else if (!strcmp(emit_role, "tool")) {
            SrvBuf tb = {NULL, 0, 0};
            sbuf_append(&tb, "<tool_response>\n");
            if (final_content.data) sbuf_append(&tb, final_content.data);
            sbuf_append(&tb, "\n</tool_response>");
            free(final_content.data);
            final_content = tb;
            emit_role = "user";
        }

        if (msg_idx == 0 && tsb.len > 0) {
            if (!strcmp(emit_role, "system")) {
                if (final_content.len > 0) sbuf_append(&final_content, "\n\n");
                sbuf_append(&final_content, tsb.data);
                tools_injected = 1;
            } else {
                append_chat_message(&pb, eng->tmpl, "system", tsb.data);
                tools_injected = 1;
            }
        }

        append_chat_message(&pb, eng->tmpl, emit_role, final_content.data ? final_content.data : "");
        free(final_content.data);
        free(role);
        free(content);
        free(mobj);
        msg_idx++;
        p = skip_ws(m_end + 1);
    }
    if (tsb.len > 0 && !tools_injected) {
        append_chat_message(&pb, eng->tmpl, "system", tsb.data);
    }
    free(tsb.data);

    if (eng->tmpl == TKM_CHAT_CHATML) sbuf_append(&pb, "<|im_start|>assistant\n");
    else if (eng->tmpl == TKM_CHAT_LLAMA3) sbuf_append(&pb, "<|start_header_id|>assistant<|end_header_id|>\n\n");
    else if (eng->tmpl == TKM_CHAT_IDEFICS3) sbuf_append(&pb, "Assistant:");
    if (eng->is_qwen3 && eng->no_think) sbuf_append(&pb, "<think>\n\n</think>\n\n");
    if (out->num_tools > 0 && (out->tool_mode == SRV_TOOL_REQUIRED || out->tool_mode == SRV_TOOL_FORCED_FN)) {
        sbuf_append(&pb, "<tool_call>\n");
    }

    out->prompt_text = pb.data ? pb.data : (char*)calloc(1, 1);
    return 1;
}

/* =========================================================================
   GPU Execution + Prefix KV-Cache Reuse + Hot LoRA Swap + Grammar / Spec
   ========================================================================= */
static void srv_flush_active_kv_slot(SrvEngine *eng) {
    if (!eng || eng->active_slot < 0 || eng->active_slot >= eng->num_kv_slots) return;
    SrvKvSlot *s = &eng->slots[eng->active_slot];
    if (!s->used || !s->dirty_on_gpu) return;
    int valid = tkm_runtime_get_kv_cache_pos(eng->rt);
    if (eng->draft_rt) {
        int dv = tkm_runtime_get_kv_cache_pos(eng->draft_rt);
        if (dv < valid) valid = dv;
    }
    if (valid < 0) valid = 0;
    if (s->len > valid) s->len = valid;
    if (s->len > 0 && s->snap) {
        tkm_runtime_save_kv_snapshot(eng->rt, s->snap, s->len);
        if (eng->draft_rt && s->draft_snap) {
            tkm_runtime_save_kv_snapshot(eng->draft_rt, s->draft_snap, s->len);
        }
    }
    s->dirty_on_gpu = 0;
}

static void srv_acquire_kv_slot(SrvEngine *eng, const int32_t *prompt_ids, int n_prompt,
                                uint64_t img_hash, int *out_lcp) {
    int best_idx = -1;
    int best_lcp = 0;
    for (int i = 0; i < eng->num_kv_slots; i++) {
        SrvKvSlot *s = &eng->slots[i];
        if (!s->used) continue;
        if (strcmp(s->lora_name, eng->active_lora) != 0) continue;
        if (s->img_hash != img_hash) continue;
        int lcp = 0;
        while (lcp < s->len && lcp + 1 < n_prompt && s->tokens[lcp] == prompt_ids[lcp]) {
            lcp++;
        }
        if (lcp > best_lcp || (lcp == best_lcp && lcp > 0 && i == eng->active_slot)) {
            best_lcp = lcp;
            best_idx = i;
        }
    }

    int has_empty = 0;
    for (int i = 0; i < eng->num_kv_slots; i++) {
        if (!eng->slots[i].used) { has_empty = 1; break; }
    }
    if (best_idx >= 0 && (!has_empty || best_lcp >= 16)) {
        if (best_idx != eng->active_slot) {
            srv_flush_active_kv_slot(eng);
            tkm_runtime_restore_kv_snapshot(eng->rt, eng->slots[best_idx].snap, best_lcp);
            if (eng->draft_rt && eng->slots[best_idx].draft_snap) {
                tkm_runtime_restore_kv_snapshot(eng->draft_rt, eng->slots[best_idx].draft_snap, best_lcp);
            }
            eng->active_slot = best_idx;
        } else {
            tkm_runtime_set_kv_cache_pos(eng->rt, best_lcp);
            if (eng->draft_rt) tkm_runtime_set_kv_cache_pos(eng->draft_rt, best_lcp);
        }
        SrvKvSlot *s = &eng->slots[best_idx];
        s->len = best_lcp;
        s->dirty_on_gpu = 1;
        s->lru_tick = ++eng->slot_clock;
        *out_lcp = best_lcp;
        return;
    }

    srv_flush_active_kv_slot(eng);
    int victim = -1;
    for (int i = 0; i < eng->num_kv_slots; i++) {
        if (!eng->slots[i].used) { victim = i; break; }
    }
    if (victim < 0) {
        victim = 0;
        for (int i = 1; i < eng->num_kv_slots; i++) {
            if (eng->slots[i].lru_tick < eng->slots[victim].lru_tick) victim = i;
        }
    }
    SrvKvSlot *v = &eng->slots[victim];
    v->used = 1;
    v->dirty_on_gpu = 1;
    v->lru_tick = ++eng->slot_clock;
    snprintf(v->lora_name, sizeof(v->lora_name), "%s", eng->active_lora);
    v->img_hash = img_hash;
    v->len = 0;
    tkm_runtime_set_kv_cache_pos(eng->rt, 0);
    if (eng->draft_rt) tkm_runtime_set_kv_cache_pos(eng->draft_rt, 0);
    eng->active_slot = victim;
    *out_lcp = 0;
}

static void srv_append_active_tok(SrvEngine *eng, int32_t id) {
    if (eng->active_slot < 0 || eng->active_slot >= eng->num_kv_slots) return;
    SrvKvSlot *s = &eng->slots[eng->active_slot];
    if (!s->tokens) return;
    if (s->len < eng->max_seq) s->tokens[s->len++] = id;
}

static void apply_hot_lora(SrvEngine *eng, const char *req_lora) {
    if (eng->mcfg.lora_r <= 0) return;

    if (req_lora && req_lora[0] &&
        (!strcmp(req_lora, "none") || !strcmp(req_lora, "off") || !strcmp(req_lora, "base"))) {
        if (strcmp(eng->active_lora, "__none__") != 0) {
            srv_flush_active_kv_slot(eng);
            eng->active_slot = -1;
            tkm_runtime_set_lora_scale(eng->rt, 0.0f);
            snprintf(eng->active_lora, sizeof(eng->active_lora), "__none__");
        }
        return;
    }

    if (req_lora && req_lora[0]) {
        for (int i = 0; i < eng->num_loras; i++) {
            if (!strcmp(eng->loras[i].name, req_lora)) {
                if (strcmp(eng->active_lora, req_lora) != 0) {
                    srv_flush_active_kv_slot(eng);
                    eng->active_slot = -1;
                    HfWeightMap wmap = hf_build_weight_map(&eng->mcfg);
                    if (tkm_load_lora_safetensors(eng->rt, eng->loras[i].weights_file, wmap.entries, wmap.count)) {
                        tkm_runtime_set_lora_scale(eng->rt, 1.0f);
                        snprintf(eng->active_lora, sizeof(eng->active_lora), "%s", req_lora);
                    }
                    hf_free_weight_map(&wmap);
                }
                return;
            }
        }
    }

    if (eng->has_default_lora && strcmp(eng->active_lora, "default") != 0) {
        srv_flush_active_kv_slot(eng);
        eng->active_slot = -1;
        if (eng->num_loras > 0) {
            HfWeightMap wmap = hf_build_weight_map(&eng->mcfg);
            tkm_load_lora_safetensors(eng->rt, eng->loras[0].weights_file, wmap.entries, wmap.count);
            hf_free_weight_map(&wmap);
        }
        tkm_runtime_set_lora_scale(eng->rt, 1.0f);
        snprintf(eng->active_lora, sizeof(eng->active_lora), "default");
    }
}

static int parse_emitted_tool_call_json(const char *json_txt, const char *req_id, int idx, SrvEmittedToolCall *out) {
    memset(out, 0, sizeof(*out));
    const char *obj = skip_ws(json_txt);
    if (!obj || *obj != '{') return 0;
    const char *nv = find_top_key(obj, "name");
    if (!nv || *nv != '"') return 0;
    if (!parse_json_str_alloc(nv, &out->name, NULL)) return 0;

    const char *av = find_top_key(obj, "arguments");
    if (av) {
        if (*av == '"') {
            parse_json_str_alloc(av, &out->arguments_json, NULL);
        } else {
            const char *ae = skip_json_value(av);
            if (ae && ae > av) {
                size_t len = (size_t)(ae - av);
                while (len > 0 && isspace((unsigned char)av[len - 1])) len--;
                out->arguments_json = srv_strdup_n(av, len);
            }
        }
    }
    if (!out->arguments_json) out->arguments_json = srv_strdup_n("{}", 2);
    snprintf(out->id, sizeof(out->id), "call_%.48s_%d", req_id, idx);
    return 1;
}

static void srv_emit_text(const ParsedChatReq *req, tkm_sock_t sock, const char *req_id,
                          long created, SrvBuf *full_out, const char *txt, size_t len) {
    if (!txt || len == 0) return;
    if (req->stream) {
        char *tmp = srv_strdup_n(txt, len);
        if (tmp) {
            send_sse_chunk(sock, req_id, created, req->model, 0, tmp, NULL);
            free(tmp);
        }
    } else {
        sbuf_append_n(full_out, txt, len);
    }
}

typedef struct {
    SrvEngine          *eng;
    const ParsedChatReq *req;
    tkm_sock_t          sock;
    const char         *req_id;
    long                created;
    TkmGrammar         *gram;
    TkmGrammar         *tool_gram;
    uint32_t           *bitmask;
    TkmUtf8Stream      *utf8;
    SrvBuf             *full_out;
    SrvBuf             *pending_text;
    SrvBuf             *tool_json_buf;
    SrvEmittedToolCall *tcalls;
    int                *n_tcalls;
    int                *in_tool_call;
    int                *gen_cnt;
    const char        **finish_reason;
    int                 is_paged;
    int                *mask_active;
} SrvToolExecCtx;

static void srv_ctx_update_mask(SrvToolExecCtx *c, int active) {
    if (c->mask_active) *c->mask_active = active;
    if (!c->is_paged) {
        if (active) tkm_runtime_set_vocab_bitmask(c->eng->rt, c->bitmask, c->eng->mcfg.vocab_size);
        else        tkm_runtime_set_vocab_bitmask(c->eng->rt, NULL, 0);
    }
}

static int srv_process_sampled_token(SrvToolExecCtx *c, int32_t tok) {
    if (hf_is_stop_token(&c->eng->mcfg, tok)) {
        *c->finish_reason = (*c->n_tcalls > 0) ? "tool_calls" : "stop";
        return 1;
    }

    if (!c->is_paged) srv_append_active_tok(c->eng, tok);
    (*c->gen_cnt)++;

    if (c->gram) {
        char piece[512];
        int pn = (int)tkm_tokenizer_decode_stream(c->eng->tok, c->utf8, tok, 1, piece, sizeof(piece));
        if ((pn) > 0 && piece[0]) srv_emit_text(c->req, c->sock, c->req_id, c->created, c->full_out, piece, (size_t)pn);
        tkm_grammar_accept_token(c->gram, tok);
        if (tkm_grammar_is_complete(c->gram)) { *c->finish_reason = "stop"; return 1; }
        tkm_grammar_compute_bitmask(c->gram, c->bitmask, c->eng->mcfg.vocab_size);
        srv_ctx_update_mask(c, 1);
        return 0;
    }

    if (*c->in_tool_call == 1 && c->tool_gram) {
        char piece[512];
        int pn = (int)tkm_tokenizer_decode_stream(c->eng->tok, c->utf8, tok, 1, piece, sizeof(piece));
        if (pn > 0 && piece[0]) sbuf_append_n(c->tool_json_buf, piece, (size_t)pn);
        tkm_grammar_accept_token(c->tool_gram, tok);
        if (tkm_grammar_is_complete(c->tool_gram)) {
            char tail[512];
            int tn = (int)tkm_utf8_stream_flush(c->utf8, tail, sizeof(tail));
            if (tn > 0 && tail[0]) sbuf_append_n(c->tool_json_buf, tail, (size_t)tn);
            tkm_utf8_stream_init(c->utf8);
            if (*c->n_tcalls < SRV_MAX_TCALLS && c->tool_json_buf->data) {
                SrvEmittedToolCall tc;
                if (parse_emitted_tool_call_json(c->tool_json_buf->data, c->req_id, *c->n_tcalls, &tc)) {
                    c->tcalls[*c->n_tcalls] = tc;
                    if (c->req->stream) send_sse_tool_call_chunk(c->sock, c->req_id, c->created, c->req->model, *c->n_tcalls, &tc);
                    (*c->n_tcalls)++;
                }
            }
            c->tool_json_buf->len = 0;
            if (c->tool_json_buf->data) c->tool_json_buf->data[0] = '\0';
            srv_ctx_update_mask(c, 0);
            if (c->req->tool_mode == SRV_TOOL_REQUIRED || c->req->tool_mode == SRV_TOOL_FORCED_FN) {
                *c->finish_reason = "tool_calls";
                return 1;
            }
            tkm_grammar_reset(c->tool_gram);
            *c->in_tool_call = 2;
        } else {
            tkm_grammar_compute_bitmask(c->tool_gram, c->bitmask, c->eng->mcfg.vocab_size);
            srv_ctx_update_mask(c, 1);
        }
        return 0;
    }

    if (*c->in_tool_call == 2) {
        if (c->eng->tool_open_id >= 0 && tok == c->eng->tool_open_id && *c->n_tcalls < SRV_MAX_TCALLS && c->tool_gram) {
            *c->in_tool_call = 1;
            c->tool_json_buf->len = 0;
            if (c->tool_json_buf->data) c->tool_json_buf->data[0] = '\0';
            tkm_utf8_stream_init(c->utf8);
            tkm_grammar_reset(c->tool_gram);
            tkm_grammar_compute_bitmask(c->tool_gram, c->bitmask, c->eng->mcfg.vocab_size);
            srv_ctx_update_mask(c, 1);
            return 0;
        }
        if (c->eng->tool_close_id >= 0 && tok == c->eng->tool_close_id) {
            *c->in_tool_call = 0;
            c->tool_json_buf->len = 0;
            if (c->tool_json_buf->data) c->tool_json_buf->data[0] = '\0';
            return 0;
        }
        char piece[512];
        int pn = (int)tkm_tokenizer_decode_stream(c->eng->tok, c->utf8, tok, 1, piece, sizeof(piece));
        if (pn > 0 && piece[0]) {
            sbuf_append_n(c->tool_json_buf, piece, (size_t)pn);
            const char *close_tag = c->tool_json_buf->data ? strstr(c->tool_json_buf->data, "</tool_call>") : NULL;
            if (close_tag) {
                *c->in_tool_call = 0;
                c->tool_json_buf->len = 0;
                if (c->tool_json_buf->data) c->tool_json_buf->data[0] = '\0';
            }
        }
        return 0;
    }

    if (*c->in_tool_call == 3) {
        char piece[512];
        int pn = (int)tkm_tokenizer_decode_stream(c->eng->tok, c->utf8, tok, 1, piece, sizeof(piece));
        if (pn > 0 && piece[0]) sbuf_append_n(c->tool_json_buf, piece, (size_t)pn);
        char *close_tag = c->tool_json_buf->data ? strstr(c->tool_json_buf->data, "</tool_call>") : NULL;
        if (close_tag) {
            *close_tag = '\0';
            if (*c->n_tcalls < SRV_MAX_TCALLS) {
                SrvEmittedToolCall tc;
                if (parse_emitted_tool_call_json(c->tool_json_buf->data, c->req_id, *c->n_tcalls, &tc)) {
                    c->tcalls[*c->n_tcalls] = tc;
                    if (c->req->stream) send_sse_tool_call_chunk(c->sock, c->req_id, c->created, c->req->model, *c->n_tcalls, &tc);
                    (*c->n_tcalls)++;
                }
            }
            c->tool_json_buf->len = 0;
            c->tool_json_buf->data[0] = '\0';
            *c->in_tool_call = 0;
        }
        return 0;
    }

    /* *in_tool_call == 0 */
    if (c->tool_gram && c->eng->tool_open_id >= 0 && tok == c->eng->tool_open_id && *c->n_tcalls < SRV_MAX_TCALLS) {
        char tail[512];
        int tn = (int)tkm_utf8_stream_flush(c->utf8, tail, sizeof(tail));
        if (tn > 0 && tail[0]) sbuf_append_n(c->pending_text, tail, (size_t)tn);
        tkm_utf8_stream_init(c->utf8);
        if (c->pending_text->len > 0) {
            srv_emit_text(c->req, c->sock, c->req_id, c->created, c->full_out, c->pending_text->data, c->pending_text->len);
            c->pending_text->len = 0;
            c->pending_text->data[0] = '\0';
        }
        *c->in_tool_call = 1;
        c->tool_json_buf->len = 0;
        if (c->tool_json_buf->data) c->tool_json_buf->data[0] = '\0';
        tkm_grammar_reset(c->tool_gram);
        tkm_grammar_compute_bitmask(c->tool_gram, c->bitmask, c->eng->mcfg.vocab_size);
        srv_ctx_update_mask(c, 1);
        return 0;
    }

    char piece[512];
    int pn = (int)tkm_tokenizer_decode_stream(c->eng->tok, c->utf8, tok, 1, piece, sizeof(piece));
    if (pn > 0 && piece[0]) {
        if (!c->tool_gram) {
            srv_emit_text(c->req, c->sock, c->req_id, c->created, c->full_out, piece, (size_t)pn);
        } else {
            sbuf_append_n(c->pending_text, piece, (size_t)pn);
            const char *tag = "<tool_call>";
            const char *found = c->pending_text->data ? strstr(c->pending_text->data, tag) : NULL;
            if (found) {
                size_t pos = (size_t)(found - c->pending_text->data);
                if (pos > 0) srv_emit_text(c->req, c->sock, c->req_id, c->created, c->full_out, c->pending_text->data, pos);
                const char *after = found + 11;
                const char *after_trim = skip_ws(after);
                c->tool_json_buf->len = 0;
                if (c->tool_json_buf->data) c->tool_json_buf->data[0] = '\0';
                if (*c->n_tcalls < SRV_MAX_TCALLS && *after_trim == '\0') {
                    *c->in_tool_call = 1;
                    tkm_grammar_reset(c->tool_gram);
                    tkm_grammar_compute_bitmask(c->tool_gram, c->bitmask, c->eng->mcfg.vocab_size);
                    srv_ctx_update_mask(c, 1);
                } else {
                    sbuf_append(c->tool_json_buf, after);
                    *c->in_tool_call = 3;
                }
                c->pending_text->len = 0;
                c->pending_text->data[0] = '\0';
            } else if (c->pending_text->len > 0) {
                size_t keep = 0;
                size_t max_k = c->pending_text->len < 10 ? c->pending_text->len : 10;
                for (size_t k = max_k; k >= 1; k--) {
                    if (strncmp(c->pending_text->data + c->pending_text->len - k, tag, k) == 0) {
                        keep = k;
                        break;
                    }
                }
                size_t flush_n = c->pending_text->len - keep;
                if (flush_n > 0) {
                    srv_emit_text(c->req, c->sock, c->req_id, c->created, c->full_out, c->pending_text->data, flush_n);
                    if (keep > 0) memmove(c->pending_text->data, c->pending_text->data + flush_n, keep);
                    c->pending_text->len = keep;
                    c->pending_text->data[keep] = '\0';
                }
            }
        }
    }
    return 0;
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

    /* Optional grammar compilation (Trie-accelerated!) */
    TkmGrammar *gram = NULL;
    TkmGrammar *tool_gram = NULL;
    uint32_t *bitmask = NULL;
    if (req.gram_kind == 1) gram = tkm_grammar_json_object_with_trie(eng->tok, eng->vocab_trie);
    else if (req.gram_kind == 2 && req.gram_spec) gram = tkm_grammar_from_json_schema_with_trie(eng->tok, eng->vocab_trie, req.gram_spec, req.gram_len);
    else if (req.gram_kind == 3 && req.gram_spec) gram = tkm_grammar_from_ebnf_with_trie(eng->tok, eng->vocab_trie, req.gram_spec);

    if (req.gram_kind != 0 && !gram) {
        free(prompt_ids);
        free_parsed_chat_req(&req);
        send_http_json(job->sock, 400, "Bad Request", "{\"error\":{\"message\":\"Failed to compile response_format grammar\"}}");
        tkm_close_sock(job->sock);
        return;
    }
    if (req.num_tools > 0 && req.tool_mode != SRV_TOOL_NONE && req.tool_schema_json) {
        tool_gram = tkm_grammar_from_json_schema_with_trie(eng->tok, eng->vocab_trie, req.tool_schema_json, req.tool_schema_len);
        if (!tool_gram) {
            if (gram) tkm_grammar_free(gram);
            free(prompt_ids);
            free_parsed_chat_req(&req);
            send_http_json(job->sock, 400, "Bad Request", "{\"error\":{\"message\":\"Failed to compile tools JSON schema\"}}");
            tkm_close_sock(job->sock);
            return;
        }
    }
    if (gram || tool_gram) {
        int words = (eng->mcfg.vocab_size + 31) / 32;
        bitmask = (uint32_t*)calloc((size_t)words, sizeof(uint32_t));
    }

    int in_tool_call = 0;
    if (gram) {
        tkm_grammar_compute_bitmask(gram, bitmask, eng->mcfg.vocab_size);
        tkm_runtime_set_vocab_bitmask(eng->rt, bitmask, eng->mcfg.vocab_size);
    } else if (tool_gram && (req.tool_mode == SRV_TOOL_REQUIRED || req.tool_mode == SRV_TOOL_FORCED_FN)) {
        in_tool_call = 1;
        tkm_grammar_compute_bitmask(tool_gram, bitmask, eng->mcfg.vocab_size);
        tkm_runtime_set_vocab_bitmask(eng->rt, bitmask, eng->mcfg.vocab_size);
    }

    /* Multi-Slot LRU Prefix KV-Cache reuse + Vision image-hash validation */
    int lcp = 0;
    int vis_prefix = 0;
    srv_acquire_kv_slot(eng, prompt_ids, (int)n_prompt, req.img_hash, &lcp);
    if (req.num_vis_tokens > 0) {
        for (int i = 0; i < lcp; i++) {
            if (prompt_ids[i] == eng->vcfg.image_token_id) vis_prefix++;
        }
        if (vis_prefix > req.num_vis_tokens) {
            lcp = 0;
            vis_prefix = 0;
            if (eng->active_slot >= 0) eng->slots[eng->active_slot].len = 0;
            tkm_runtime_set_kv_cache_pos(eng->rt, 0);
            if (eng->draft_rt) tkm_runtime_set_kv_cache_pos(eng->draft_rt, 0);
        }
    }
    for (int i = lcp; i < (int)n_prompt; i++) srv_append_active_tok(eng, prompt_ids[i]);

    char req_id[48];
    long created = (long)time(NULL);
    snprintf(req_id, sizeof(req_id), "chatcmpl-%ld%04d", created, eng->queue.completed_reqs + 1);

    if (req.stream) {
        const char *sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: close\r\n\r\n";
        send_all(job->sock, sse_hdr, strlen(sse_hdr));
        send_sse_chunk(job->sock, req_id, created, req.model, 1, "", NULL);
    }

    int32_t next_tok = 0;
    int pre_ok = 0;
    if (req.num_vis_tokens > vis_prefix && req.vision_embeds) {
        const float *vis_ptr = req.vision_embeds + (size_t)vis_prefix * (size_t)eng->mcfg.hidden_size;
        if (eng->vision_rt && eng->vcfg.is_qwen2vl && lcp == 0) {
            int32_t *pos_thw = (int32_t*)malloc(n_prompt * 3u * sizeof(int32_t));
            if (pos_thw) {
                int gw = eng->vcfg.dyn_grid_w > 0 ? (eng->vcfg.dyn_grid_w / (eng->vcfg.spatial_merge_size > 0 ? eng->vcfg.spatial_merge_size : 2)) : 8;
                int gh = (gw > 0 && req.num_vis_tokens >= gw) ? (req.num_vis_tokens / gw) : gw;
                tkm_build_qwen2vl_mrope_positions(prompt_ids, (int)n_prompt, eng->vcfg.image_token_id, gh, gw, pos_thw);
                tkm_runtime_set_mrope_positions(eng->rt, pos_thw, (int)n_prompt);
                free(pos_thw);
            }
        }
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
    SrvBuf pending_text = {NULL, 0, 0};
    SrvBuf tool_json_buf = {NULL, 0, 0};
    SrvEmittedToolCall tcalls[SRV_MAX_TCALLS];
    memset(tcalls, 0, sizeof(tcalls));
    int n_tcalls = 0;
    int gen_cnt = 0;
    int client_cancelled = 0;
    double req_admit_ms = hf_now_ms();
    double req_first_ms = 0.0;
    double req_last_ms  = 0.0;
    const char *finish_reason = "length";
    int use_spec = (eng->draft_rt != NULL || eng->spec_ngram > 0) ? 1 : 0;
    uint32_t *spec_step_masks = NULL;
    TkmGrammarSnapshot *gram_snap = NULL;
    int spec_mask_words = (eng->mcfg.vocab_size + 31) / 32;
    if (use_spec && (gram || tool_gram)) {
        spec_step_masks = (uint32_t*)calloc((size_t)(TKM_MAX_SPEC_DRAFT + 1) * (size_t)spec_mask_words, sizeof(uint32_t));
        gram_snap = tkm_grammar_snapshot_create(gram ? gram : tool_gram);
    }

    SrvToolExecCtx tctx = {
        eng, &req, job->sock, req_id, created, gram, tool_gram, bitmask,
        &utf8, &full_out, &pending_text, &tool_json_buf, tcalls, &n_tcalls,
        &in_tool_call, &gen_cnt, &finish_reason, 0, NULL
    };

    if (pre_ok && req.max_tokens > 0) {
        req_first_ms = hf_now_ms();
        req_last_ms  = req_first_ms;
        srv_mutex_lock(&eng->queue.mu);
        eng->metrics.ttft_ms_sum += (req_first_ms - req_admit_ms);
        eng->metrics.ttft_count++;
        srv_mutex_unlock(&eng->queue.mu);

        int stop_now = srv_process_sampled_token(&tctx, next_tok);

        while (!stop_now && gen_cnt < req.max_tokens) {
            if (g_srv_stop_requested || srv_sock_is_disconnected(job->sock)) {
                client_cancelled = 1;
                break;
            }
            if (tkm_runtime_get_kv_cache_pos(eng->rt) >= eng->max_seq - 2) break;

            if (use_spec) {
                int cur_kv = tkm_runtime_get_kv_cache_pos(eng->rt);
                int avail  = eng->max_seq - cur_kv - 2;
                int k_req  = eng->draft_rt ? eng->spec_k : eng->spec_ngram;
                if (k_req > TKM_MAX_SPEC_DRAFT) k_req = TKM_MAX_SPEC_DRAFT;
                if (k_req > avail) k_req = avail;

                int32_t draft[TKM_MAX_SPEC_DRAFT];
                int k = 0;
                TkmGrammar *active_gram = (in_tool_call && tool_gram) ? tool_gram : gram;
                int spec_gram_masked = 0;
                if (k_req > 0) {
                    if (eng->draft_rt) {
                        int32_t d_in = next_tok;
                        if (active_gram && spec_step_masks && gram_snap) {
                            tkm_grammar_snapshot_capture(active_gram, gram_snap);
                            for (int s = 0; s < k_req; s++) {
                                uint32_t *sm = spec_step_masks + (size_t)s * (size_t)spec_mask_words;
                                if (!tkm_grammar_compute_bitmask(active_gram, sm, eng->mcfg.vocab_size)) break;
                                tkm_runtime_set_vocab_bitmask(eng->draft_rt, sm, eng->mcfg.vocab_size);
                                int32_t d_out = 0;
                                if (!tkm_runtime_decode_sample_token(eng->draft_rt, &d_in, &d_out)) break;
                                if (!tkm_grammar_accept_token(active_gram, d_out)) break;
                                draft[k++] = d_out;
                                if (hf_is_stop_token(&eng->mcfg, d_out)) break;
                                d_in = d_out;
                            }
                            if (k > 0) {
                                tkm_grammar_compute_bitmask(active_gram,
                                                            spec_step_masks + (size_t)k * (size_t)spec_mask_words,
                                                            eng->mcfg.vocab_size);
                                spec_gram_masked = 1;
                            }
                            tkm_grammar_snapshot_restore(active_gram, gram_snap);
                            tkm_runtime_set_vocab_bitmask(eng->draft_rt, NULL, 0);
                        } else {
                            for (int s = 0; s < k_req; s++) {
                                int32_t d_out = 0;
                                if (!tkm_runtime_decode_sample_token(eng->draft_rt, &d_in, &d_out)) break;
                                draft[k++] = d_out;
                                if (hf_is_stop_token(&eng->mcfg, d_out)) break;
                                d_in = d_out;
                            }
                        }
                    } else if (eng->active_slot >= 0) {
                        SrvKvSlot *cur_s = &eng->slots[eng->active_slot];
                        k = tkm_speculative_ngram_propose(cur_s->tokens, cur_s->len, 2, 5, k_req, draft);
                        if (k > 0 && active_gram && spec_step_masks) {
                            k = tkm_grammar_filter_spec_draft(active_gram, draft, k,
                                                              spec_step_masks, eng->mcfg.vocab_size);
                            if (k > 0) spec_gram_masked = 1;
                        }
                    }
                }

                if (k <= 0) {
                    int32_t prev_tok = next_tok;
                    if (!tkm_runtime_decode_sample_token(eng->rt, &prev_tok, &next_tok)) break;
                    if (srv_process_sampled_token(&tctx, next_tok)) break;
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
                    if (spec_gram_masked) {
                        tkm_runtime_set_spec_vocab_bitmasks(eng->rt, spec_step_masks, k + 1, eng->mcfg.vocab_size);
                    }
                    int ver_ok = tkm_runtime_verify_speculative_tokens(eng->rt, verify_buf, k, emitted, &n_emit);
                    if (spec_gram_masked) {
                        tkm_runtime_set_spec_vocab_bitmasks(eng->rt, NULL, 0, 0);
                    }
                    if (!ver_ok || n_emit <= 0) break;

                    int stopped = 0;
                    int prev_in_tool = in_tool_call;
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
                        int tok_stop = srv_process_sampled_token(&tctx, te);
                        next_tok = te;
                        if (tok_stop || gen_cnt >= req.max_tokens) {
                            if (e + 1 < n_emit) tkm_runtime_set_kv_cache_pos(eng->rt, cur_kv + 1 + e);
                            stopped = 1;
                            break;
                        }
                        if (in_tool_call != prev_in_tool) {
                            /* Grammar mode transitioned mid-batch: roll back remaining unverified tokens */
                            if (e + 1 < n_emit) tkm_runtime_set_kv_cache_pos(eng->rt, cur_kv + 1 + e);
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
                double now_t = hf_now_ms();
                srv_mutex_lock(&eng->queue.mu);
                eng->metrics.tpot_ms_sum += (now_t - req_last_ms);
                eng->metrics.tpot_count++;
                srv_mutex_unlock(&eng->queue.mu);
                req_last_ms = now_t;
                stop_now = srv_process_sampled_token(&tctx, next_tok);
            }
        }
    }

    srv_mutex_lock(&eng->queue.mu);
    eng->metrics.prompt_tokens_total     += (uint64_t)n_prompt;
    eng->metrics.completion_tokens_total += (uint64_t)gen_cnt;
    if (client_cancelled) eng->metrics.requests_cancelled++;
    else                  eng->metrics.requests_completed++;
    srv_mutex_unlock(&eng->queue.mu);

    if (gram || tool_gram) {
        tkm_runtime_set_spec_vocab_bitmasks(eng->rt, NULL, 0, 0);
        tkm_runtime_set_vocab_bitmask(eng->rt, NULL, 0);
        if (gram) tkm_grammar_free(gram);
        if (tool_gram) tkm_grammar_free(tool_gram);
        free(bitmask);
    }
    tkm_grammar_snapshot_free(gram_snap);
    free(spec_step_masks);

    int valid_kv = tkm_runtime_get_kv_cache_pos(eng->rt);
    if (eng->draft_rt) {
        int d_kv = tkm_runtime_get_kv_cache_pos(eng->draft_rt);
        if (d_kv < valid_kv) valid_kv = d_kv;
    }
    if (eng->active_slot >= 0 && eng->slots[eng->active_slot].len > valid_kv) {
        eng->slots[eng->active_slot].len = valid_kv;
    }

    if (!client_cancelled && in_tool_call == 0) {
        if (pending_text.len > 0) {
            srv_emit_text(&req, job->sock, req_id, created, &full_out, pending_text.data, pending_text.len);
        }
        char tail[512];
        if (tkm_utf8_stream_flush(&utf8, tail, sizeof(tail)) > 0 && tail[0]) {
            srv_emit_text(&req, job->sock, req_id, created, &full_out, tail, strlen(tail));
        }
    }
    if (n_tcalls > 0) finish_reason = "tool_calls";

    if (client_cancelled) {
        /* Peer disconnected or shutdown requested; skip trailing SSE/JSON writes */
    } else if (req.stream) {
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
        if (n_tcalls > 0 && full_out.len == 0) sbuf_append(&resp, "null");
        else sbuf_append_json_str(&resp, full_out.data ? full_out.data : "", full_out.len);
        if (n_tcalls > 0) {
            sbuf_append(&resp, ",\"tool_calls\":[");
            for (int ti = 0; ti < n_tcalls; ti++) {
                if (ti > 0) sbuf_append(&resp, ",");
                sbuf_append(&resp, "{\"id\":");
                sbuf_append_json_str(&resp, tcalls[ti].id, strlen(tcalls[ti].id));
                sbuf_append(&resp, ",\"type\":\"function\",\"function\":{\"name\":");
                sbuf_append_json_str(&resp, tcalls[ti].name ? tcalls[ti].name : "", tcalls[ti].name ? strlen(tcalls[ti].name) : 0);
                sbuf_append(&resp, ",\"arguments\":");
                const char *args = tcalls[ti].arguments_json ? tcalls[ti].arguments_json : "{}";
                sbuf_append_json_str(&resp, args, strlen(args));
                sbuf_append(&resp, "}}");
            }
            sbuf_append(&resp, "]");
        }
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

    for (int ti = 0; ti < n_tcalls; ti++) {
        free(tcalls[ti].name);
        free(tcalls[ti].arguments_json);
    }
    free(pending_text.data);
    free(tool_json_buf.data);
    free(full_out.data);
    free(prompt_ids);
    free_parsed_chat_req(&req);
    tkm_close_sock(job->sock);
}

static void process_embeddings_job(SrvEngine *eng, SrvJob *job) {
    int hidden = tkm_runtime_hidden_dim(eng->rt);
    if (hidden <= 0) {
        send_http_json(job->sock, 500, "Internal Server Error", "{\"error\":{\"message\":\"Model runtime does not expose hidden_dim\"}}");
        tkm_close_sock(job->sock);
        return;
    }

    /* Flush any active chat slot before re-using GPU scratch buffers for embeddings */
    srv_flush_active_kv_slot(eng);
    eng->active_slot = -1;

    char model_name[128];
    char lora_req[64] = "";
    snprintf(model_name, sizeof(model_name), "%s", eng->model_id);
    const char *v = NULL;
    if ((v = find_top_key(job->body, "model")) != NULL && *v == '"') {
        char *ms = NULL;
        if (parse_json_str_alloc(v, &ms, NULL)) {
            snprintf(model_name, sizeof(model_name), "%s", ms);
            const char *colon = strchr(ms, ':');
            if (colon && colon[1]) snprintf(lora_req, sizeof(lora_req), "%s", colon + 1);
            free(ms);
        }
    }
    if ((v = find_top_key(job->body, "lora")) != NULL && *v == '"') {
        char *ls = NULL;
        if (parse_json_str_alloc(v, &ls, NULL)) {
            snprintf(lora_req, sizeof(lora_req), "%s", ls);
            free(ls);
        }
    }
    apply_hot_lora(eng, lora_req);

    int use_b64 = 0;
    if ((v = find_top_key(job->body, "encoding_format")) != NULL && *v == '"') {
        char *ef = NULL;
        if (parse_json_str_alloc(v, &ef, NULL)) {
            if (!strcmp(ef, "base64")) use_b64 = 1;
            else if (strcmp(ef, "float") != 0) {
                free(ef);
                send_http_json(job->sock, 400, "Bad Request", "{\"error\":{\"message\":\"Unsupported encoding_format\"}}");
                tkm_close_sock(job->sock);
                return;
            }
            free(ef);
        }
    }

    TkmEmbedPoolMode pool_mode = TKM_EMBED_POOL_LAST;
    if ((v = find_top_key(job->body, "pooling")) != NULL && *v == '"') {
        char *pm = NULL;
        if (parse_json_str_alloc(v, &pm, NULL)) {
            if (!strcmp(pm, "mean")) pool_mode = TKM_EMBED_POOL_MEAN;
            else if (strcmp(pm, "last") != 0) {
                free(pm);
                send_http_json(job->sock, 400, "Bad Request", "{\"error\":{\"message\":\"Unsupported pooling mode\"}}");
                tkm_close_sock(job->sock);
                return;
            }
            free(pm);
        }
    }

    int out_dims = hidden;
    if ((v = find_top_key(job->body, "dimensions")) != NULL && (isdigit((unsigned char)*v) || *v == '-')) {
        long d = strtol(v, NULL, 10);
        if (d <= 0 || d > hidden) {
            send_http_json(job->sock, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid dimensions parameter\"}}");
            tkm_close_sock(job->sock);
            return;
        }
        out_dims = (int)d;
    }

    const char *inp = find_top_key(job->body, "input");
    if (!inp) {
        send_http_json(job->sock, 400, "Bad Request", "{\"error\":{\"message\":\"Missing input field\"}}");
        tkm_close_sock(job->sock);
        return;
    }

    #define SRV_MAX_EMB_BATCH 128
    typedef struct {
        int32_t *ids;
        int      len;
    } EmbItem;
    EmbItem items[SRV_MAX_EMB_BATCH];
    memset(items, 0, sizeof(items));
    int n_items = 0;
    int parse_ok = 1;

    if (*inp == '"') {
        char *txt = NULL;
        if (!parse_json_str_alloc(inp, &txt, NULL)) {
            parse_ok = 0;
        } else {
            int32_t *ids = (int32_t*)malloc((size_t)eng->max_seq * sizeof(int32_t));
            size_t n = ids ? tkm_tokenizer_encode(eng->tok, txt, (eng->mcfg.bos_id >= 0) ? 1 : 0, 0, ids, (size_t)eng->max_seq) : 0;
            if (ids && n == 0) { ids[0] = (eng->mcfg.bos_id >= 0) ? eng->mcfg.bos_id : 0; n = 1; }
            items[0].ids = ids;
            items[0].len = (int)n;
            n_items = ids ? 1 : 0;
            free(txt);
        }
    } else if (*inp == '[') {
        const char *p = skip_ws(inp + 1);
        if (p && (isdigit((unsigned char)*p) || *p == '-')) {
            /* Single token-ID array */
            int32_t *ids = (int32_t*)malloc((size_t)eng->max_seq * sizeof(int32_t));
            int cnt = 0;
            while (p && *p && *p != ']') {
                if (*p == ',') { p = skip_ws(p + 1); continue; }
                char *endp = NULL;
                long tid = strtol(p, &endp, 10);
                if (endp == p) { parse_ok = 0; break; }
                if (ids && cnt < eng->max_seq) ids[cnt++] = (int32_t)tid;
                p = skip_ws(endp);
            }
            if (!parse_ok || cnt == 0) { free(ids); parse_ok = 0; }
            else { items[0].ids = ids; items[0].len = cnt; n_items = 1; }
        } else {
            while (p && *p && *p != ']' && n_items < SRV_MAX_EMB_BATCH) {
                if (*p == ',') { p = skip_ws(p + 1); continue; }
                if (*p == '"') {
                    char *txt = NULL;
                    const char *next = parse_json_str_alloc(p, &txt, NULL);
                    if (!next) { parse_ok = 0; break; }
                    int32_t *ids = (int32_t*)malloc((size_t)eng->max_seq * sizeof(int32_t));
                    size_t n = ids ? tkm_tokenizer_encode(eng->tok, txt, (eng->mcfg.bos_id >= 0) ? 1 : 0, 0, ids, (size_t)eng->max_seq) : 0;
                    if (ids && n == 0) { ids[0] = (eng->mcfg.bos_id >= 0) ? eng->mcfg.bos_id : 0; n = 1; }
                    free(txt);
                    items[n_items].ids = ids;
                    items[n_items].len = (int)n;
                    n_items++;
                    p = skip_ws(next);
                } else if (*p == '[') {
                    const char *q = skip_ws(p + 1);
                    int32_t *ids = (int32_t*)malloc((size_t)eng->max_seq * sizeof(int32_t));
                    int cnt = 0;
                    while (q && *q && *q != ']') {
                        if (*q == ',') { q = skip_ws(q + 1); continue; }
                        char *endp = NULL;
                        long tid = strtol(q, &endp, 10);
                        if (endp == q) { parse_ok = 0; break; }
                        if (ids && cnt < eng->max_seq) ids[cnt++] = (int32_t)tid;
                        q = skip_ws(endp);
                    }
                    if (!parse_ok || !q || *q != ']' || cnt == 0) { free(ids); parse_ok = 0; break; }
                    items[n_items].ids = ids;
                    items[n_items].len = cnt;
                    n_items++;
                    p = skip_ws(q + 1);
                } else {
                    parse_ok = 0;
                    break;
                }
            }
        }
    } else {
        parse_ok = 0;
    }

    if (!parse_ok || n_items <= 0) {
        for (int i = 0; i < n_items; i++) free(items[i].ids);
        send_http_json(job->sock, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid input for /v1/embeddings\"}}");
        tkm_close_sock(job->sock);
        return;
    }

    float *emb = (float*)malloc((size_t)hidden * sizeof(float));
    if (!emb) {
        for (int i = 0; i < n_items; i++) free(items[i].ids);
        send_http_json(job->sock, 500, "Internal Server Error", "{\"error\":{\"message\":\"Out of memory\"}}");
        tkm_close_sock(job->sock);
        return;
    }

    SrvBuf resp = {NULL, 0, 0};
    sbuf_append(&resp, "{\"object\":\"list\",\"data\":[");
    int total_tokens = 0;
    int run_ok = 1;

    for (int i = 0; i < n_items; i++) {
        if (!tkm_runtime_embed_tokens(eng->rt, items[i].ids, items[i].len, pool_mode, 1, emb, (size_t)hidden)) {
            run_ok = 0;
            break;
        }
        total_tokens += items[i].len;
        if (out_dims < hidden) {
            double sq = 0.0;
            for (int d = 0; d < out_dims; d++) sq += (double)emb[d] * (double)emb[d];
            float inv = 1.0f / (float)sqrt(sq + 1e-12);
            for (int d = 0; d < out_dims; d++) emb[d] *= inv;
        }
        char item_hdr[96];
        snprintf(item_hdr, sizeof(item_hdr), "%s{\"object\":\"embedding\",\"index\":%d,\"embedding\":",
                 (i > 0) ? "," : "", i);
        sbuf_append(&resp, item_hdr);
        if (use_b64) {
            sbuf_append(&resp, "\"");
            srv_base64_encode((const uint8_t*)emb, (size_t)out_dims * sizeof(float), &resp);
            sbuf_append(&resp, "\"");
        } else {
            sbuf_append(&resp, "[");
            for (int d = 0; d < out_dims; d++) {
                char num[32];
                snprintf(num, sizeof(num), "%s%.7g", (d > 0) ? "," : "", (double)emb[d]);
                sbuf_append(&resp, num);
            }
            sbuf_append(&resp, "]");
        }
        sbuf_append(&resp, "}");
    }

    for (int i = 0; i < n_items; i++) free(items[i].ids);
    free(emb);

    if (!run_ok) {
        free(resp.data);
        send_http_json(job->sock, 500, "Internal Server Error", "{\"error\":{\"message\":\"Embedding execution failed\"}}");
        tkm_close_sock(job->sock);
        return;
    }

    sbuf_append(&resp, "],\"model\":");
    sbuf_append_json_str(&resp, model_name, strlen(model_name));
    char usage[128];
    snprintf(usage, sizeof(usage), ",\"usage\":{\"prompt_tokens\":%d,\"total_tokens\":%d}}", total_tokens, total_tokens);
    sbuf_append(&resp, usage);
    send_http_json(job->sock, 200, "OK", resp.data ? resp.data : "{}");
    free(resp.data);
    tkm_close_sock(job->sock);
}

/* =========================================================================
   v11.0.0 OpenAI Whisper /v1/audio/transcriptions & /v1/audio/translations
   ========================================================================= */
static const uint8_t *srv_memmem(const uint8_t *hay, size_t hlen, const uint8_t *ndl, size_t nlen) {
    if (!hay || !ndl || nlen == 0 || hlen < nlen) return NULL;
    for (size_t i = 0; i + nlen <= hlen; i++) {
        if (hay[i] == ndl[0] && memcmp(hay + i, ndl, nlen) == 0) return hay + i;
    }
    return NULL;
}

static int parse_multipart_audio_request(
    const char *content_type, const uint8_t *body, size_t body_len,
    TkmAudio *out_audio, char *out_lang, size_t lang_cap,
    char *out_fmt, size_t fmt_cap, float *out_temp) {
    const char *btag = strstr(content_type, "boundary=");
    if (!btag) btag = strstr(content_type, "BOUNDARY=");
    if (!btag) return 0;
    btag += 9;
    char boundary[160] = "--";
    size_t bi = 2;
    if (*btag == '"') {
        btag++;
        while (*btag && *btag != '"' && bi + 1 < sizeof(boundary)) boundary[bi++] = *btag++;
    } else {
        while (*btag && *btag != ';' && *btag != ' ' && *btag != '\r' && *btag != '\n' && bi + 1 < sizeof(boundary)) {
            boundary[bi++] = *btag++;
        }
    }
    boundary[bi] = '\0';
    size_t blen = strlen(boundary);
    if (blen <= 2) return 0;

    int got_file = 0;
    const uint8_t *cur = srv_memmem(body, body_len, (const uint8_t*)boundary, blen);
    while (cur) {
        const uint8_t *part_start = cur + blen;
        size_t rem_after = (size_t)(body + body_len - part_start);
        if (rem_after >= 2 && part_start[0] == '-' && part_start[1] == '-') break;
        if (rem_after >= 2 && part_start[0] == '\r' && part_start[1] == '\n') part_start += 2;
        else if (rem_after >= 1 && part_start[0] == '\n') part_start += 1;

        size_t rem = (size_t)(body + body_len - part_start);
        const uint8_t *hdr_end = srv_memmem(part_start, rem, (const uint8_t*)"\r\n\r\n", 4);
        if (!hdr_end) break;

        size_t hlen = (size_t)(hdr_end - part_start);
        char phdr[512];
        size_t hc = hlen < sizeof(phdr) - 1 ? hlen : sizeof(phdr) - 1;
        memcpy(phdr, part_start, hc);
        phdr[hc] = '\0';

        const uint8_t *val_start = hdr_end + 4;
        size_t vrem = (size_t)(body + body_len - val_start);
        const uint8_t *next_b = srv_memmem(val_start, vrem, (const uint8_t*)boundary, blen);
        if (!next_b) break;
        size_t vlen = (size_t)(next_b - val_start);
        if (vlen >= 2 && val_start[vlen - 2] == '\r' && val_start[vlen - 1] == '\n') vlen -= 2;
        else if (vlen >= 1 && val_start[vlen - 1] == '\n') vlen -= 1;

        if (strstr(phdr, "name=\"file\"") || strstr(phdr, "name=\"audio\"")) {
            if (got_file) { tkm_audio_free(out_audio); got_file = 0; }
            if (tkm_audio_load_wav_memory(val_start, vlen, out_audio)) got_file = 1;
        } else if (strstr(phdr, "name=\"language\"") && vlen > 0) {
            size_t lc = vlen < lang_cap - 1 ? vlen : lang_cap - 1;
            memcpy(out_lang, val_start, lc);
            out_lang[lc] = '\0';
        } else if (strstr(phdr, "name=\"response_format\"") && vlen > 0) {
            size_t fc = vlen < fmt_cap - 1 ? vlen : fmt_cap - 1;
            memcpy(out_fmt, val_start, fc);
            out_fmt[fc] = '\0';
        } else if (strstr(phdr, "name=\"temperature\"") && vlen > 0 && vlen < 32) {
            char tbuf[32];
            memcpy(tbuf, val_start, vlen);
            tbuf[vlen] = '\0';
            *out_temp = strtof(tbuf, NULL);
        }
        cur = next_b;
    }
    return got_file;
}

static void process_audio_job(SrvEngine *eng, SrvJob *job, int translate_task) {
    if (!eng->has_whisper) {
        send_http_json(job->sock, 400, "Bad Request",
                       "{\"error\":{\"message\":\"Whisper ASR model not loaded (launch server with --whisper <model_dir_or_gguf>)\"}}");
        tkm_close_sock(job->sock);
        return;
    }

    TkmAudio wav;
    memset(&wav, 0, sizeof(wav));
    char lang[32] = "en";
    char resp_fmt[32] = "json";
    float temp = 0.0f;
    int ok_in = 0;

    if (strstr(job->content_type, "multipart/form-data") || strstr(job->content_type, "MULTIPART/FORM-DATA")) {
        ok_in = parse_multipart_audio_request(job->content_type, (const uint8_t*)job->body, job->body_len,
                                              &wav, lang, sizeof(lang), resp_fmt, sizeof(resp_fmt), &temp);
    } else if (job->body && job->body_len > 0) {
        const char *fa = find_top_key(job->body, "audio");
        if (!fa) fa = find_top_key(job->body, "file");
        if (fa && *fa == '"') {
            char *b64 = NULL; size_t bl = 0;
            if (parse_json_str_alloc(fa, &b64, &bl) && b64) {
                ok_in = tkm_audio_load_wav_base64(b64, bl, &wav);
                free(b64);
            }
        }
        const char *fl = find_top_key(job->body, "language");
        if (fl && *fl == '"') {
            char *ls = NULL; size_t ll = 0;
            if (parse_json_str_alloc(fl, &ls, &ll) && ls) {
                snprintf(lang, sizeof(lang), "%s", ls);
                free(ls);
            }
        }
        const char *ff = find_top_key(job->body, "response_format");
        if (ff && *ff == '"') {
            char *fs = NULL; size_t fln = 0;
            if (parse_json_str_alloc(ff, &fs, &fln) && fs) {
                snprintf(resp_fmt, sizeof(resp_fmt), "%s", fs);
                free(fs);
            }
        }
        const char *ft = find_top_key(job->body, "temperature");
        if (ft && (*ft == '-' || isdigit((unsigned char)*ft))) temp = strtof(ft, NULL);
    }

    if (!ok_in) {
        send_http_json(job->sock, 400, "Bad Request",
                       "{\"error\":{\"message\":\"Invalid or unsupported WAV audio payload\"}}");
        tkm_close_sock(job->sock);
        return;
    }

    double dur_sec = (double)wav.num_samples / (double)wav.sample_rate;
    char *transcript = (char*)malloc(65536u);
    double mel_ms = 0.0, enc_ms = 0.0, dec_ms = 0.0;
    int gen_toks = 0;
    int ok_asr = transcript && hf_whisper_transcribe_audio(
        &eng->whisper, &wav, lang, translate_task, 0, temp, 224,
        transcript, 65536u, &mel_ms, &enc_ms, &dec_ms, &gen_toks);
    tkm_audio_free(&wav);

    if (!ok_asr) {
        free(transcript);
        send_http_json(job->sock, 500, "Internal Server Error",
                       "{\"error\":{\"message\":\"Whisper transcription failed\"}}");
        tkm_close_sock(job->sock);
        return;
    }

    if (!strcmp(resp_fmt, "text")) {
        char hdr[256];
        size_t tlen = strlen(transcript);
        int hn = snprintf(hdr, sizeof(hdr),
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/plain; charset=utf-8\r\n"
            "Content-Length: %zu\r\n"
            "Connection: close\r\n\r\n", tlen);
        send_all(job->sock, hdr, (size_t)hn);
        if (tlen > 0) send_all(job->sock, transcript, tlen);
    } else {
        SrvBuf rb = {NULL, 0, 0};
        if (!strcmp(resp_fmt, "verbose_json")) {
            char head[256];
            snprintf(head, sizeof(head),
                     "{\"task\":\"%s\",\"language\":", translate_task ? "translate" : "transcribe");
            sbuf_append(&rb, head);
            sbuf_append_json_str(&rb, lang, strlen(lang));
            snprintf(head, sizeof(head), ",\"duration\":%.3f,\"text\":", dur_sec);
            sbuf_append(&rb, head);
            sbuf_append_json_str(&rb, transcript, strlen(transcript));
            sbuf_append(&rb, "}");
        } else {
            sbuf_append(&rb, "{\"text\":");
            sbuf_append_json_str(&rb, transcript, strlen(transcript));
            sbuf_append(&rb, "}");
        }
        send_http_json(job->sock, 200, "OK", rb.data ? rb.data : "{}");
        free(rb.data);
    }
    free(transcript);
    tkm_close_sock(job->sock);
}

/* =========================================================================
   v12.0.0 OpenAI Diffusion /v1/images/generations
   ========================================================================= */
static int srv_parse_strict_int(const char *s, int *out) {
    if (!s || !out) return 0;
    while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') s++;
    if (!*s) return 0;
    errno = 0;
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (end == s || errno != 0) return 0;
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') end++;
    if (*end != '\0' || v < INT_MIN || v > INT_MAX) return 0;
    *out = (int)v;
    return 1;
}

static int srv_parse_strict_float(const char *s, float *out) {
    if (!s || !out) return 0;
    while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') s++;
    if (!*s) return 0;
    errno = 0;
    char *end = NULL;
    float v = strtof(s, &end);
    if (end == s || errno == ERANGE || !isfinite(v)) return 0;
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') end++;
    if (*end != '\0') return 0;
    *out = v;
    return 1;
}

static int srv_parse_strict_u64(const char *s, uint64_t *out) {
    if (!s || !out) return 0;
    while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') s++;
    if (!*s || *s == '-') return 0;
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (end == s || errno != 0) return 0;
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') end++;
    if (*end != '\0') return 0;
    *out = (uint64_t)v;
    return 1;
}

static int srv_extract_multipart_field_name(const uint8_t *hdr, size_t hlen, char *out_name, size_t cap) {
    if (!hdr || hlen == 0 || !out_name || cap == 0) return 0;
    out_name[0] = '\0';
    size_t pos = 0;
    const char *cd_key = "content-disposition:";
    const size_t cd_len = 20;
    while (pos < hlen) {
        size_t line_start = pos;
        while (pos < hlen && hdr[pos] != '\n') pos++;
        size_t line_end = pos;
        if (pos < hlen && hdr[pos] == '\n') pos++;
        if (line_end > line_start && hdr[line_end - 1] == '\r') line_end--;
        size_t llen = line_end - line_start;
        if (llen < cd_len) continue;
        int match = 1;
        for (size_t k = 0; k < cd_len; k++) {
            char c = (char)hdr[line_start + k];
            if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            if (c != cd_key[k]) { match = 0; break; }
        }
        if (!match) continue;
        /* Scan parameters inside this Content-Disposition header line only */
        for (size_t p = line_start + cd_len; p + 6 < line_end; p++) {
            char prev = (char)hdr[p - 1];
            if (prev != ';' && prev != ' ' && prev != '\t') continue;
            if ((hdr[p] == 'n' || hdr[p] == 'N') &&
                (hdr[p + 1] == 'a' || hdr[p + 1] == 'A') &&
                (hdr[p + 2] == 'm' || hdr[p + 2] == 'M') &&
                (hdr[p + 3] == 'e' || hdr[p + 3] == 'E') &&
                hdr[p + 4] == '=' && hdr[p + 5] == '"') {
                size_t s = p + 6;
                size_t oi = 0;
                while (s < line_end && hdr[s] != '"' && oi + 1 < cap) {
                    out_name[oi++] = (char)hdr[s++];
                }
                if (s < line_end && hdr[s] == '"') {
                    out_name[oi] = '\0';
                    return oi > 0 ? 1 : 0;
                }
            }
        }
    }
    return 0;
}

static int parse_multipart_image_edit_request(
    const char *content_type, const uint8_t *body, size_t body_len,
    TkmImage *out_init, int *has_init,
    TkmImage *out_mask, int *has_mask,
    char **out_prompt, char **out_neg,
    int *out_w, int *out_h, int *out_n, int *out_steps,
    float *out_cfg, float *out_strength, uint64_t *out_seed, int *has_seed,
    char *out_sched, size_t sched_cap) {
    const char *btag = strstr(content_type, "boundary=");
    if (!btag) btag = strstr(content_type, "BOUNDARY=");
    if (!btag) return 0;
    btag += 9;
    char boundary[160] = "--";
    size_t bi = 2;
    if (*btag == '"') {
        btag++;
        while (*btag && *btag != '"' && bi + 1 < sizeof(boundary)) boundary[bi++] = *btag++;
    } else {
        while (*btag && *btag != ';' && *btag != ' ' && *btag != '\r' && *btag != '\n' && bi + 1 < sizeof(boundary)) {
            boundary[bi++] = *btag++;
        }
    }
    boundary[bi] = '\0';
    size_t blen = strlen(boundary);
    if (blen <= 2) return 0;

    const uint8_t *cur = srv_memmem(body, body_len, (const uint8_t*)boundary, blen);
    while (cur) {
        const uint8_t *part_start = cur + blen;
        size_t rem_after = (size_t)(body + body_len - part_start);
        if (rem_after >= 2 && part_start[0] == '-' && part_start[1] == '-') break;
        if (rem_after >= 2 && part_start[0] == '\r' && part_start[1] == '\n') part_start += 2;
        else if (rem_after >= 1 && part_start[0] == '\n') part_start += 1;

        size_t rem = (size_t)(body + body_len - part_start);
        const uint8_t *hdr_end = srv_memmem(part_start, rem, (const uint8_t*)"\r\n\r\n", 4);
        if (!hdr_end) break;

        size_t hlen = (size_t)(hdr_end - part_start);
        char field_name[64];
        int has_field = srv_extract_multipart_field_name(part_start, hlen, field_name, sizeof(field_name));

        const uint8_t *val_start = hdr_end + 4;
        size_t vrem = (size_t)(body + body_len - val_start);
        const uint8_t *next_b = srv_memmem(val_start, vrem, (const uint8_t*)boundary, blen);
        if (!next_b) break;
        size_t vlen = (size_t)(next_b - val_start);
        if (vlen >= 2 && val_start[vlen - 2] == '\r' && val_start[vlen - 1] == '\n') vlen -= 2;
        else if (vlen >= 1 && val_start[vlen - 1] == '\n') vlen -= 1;

        if (!has_field) {
            cur = next_b;
            continue;
        }
        if (strcmp(field_name, "image") == 0 || strcmp(field_name, "image[]") == 0) {
            if (*has_init) { tkm_image_free(out_init); *has_init = 0; }
            if (tkm_image_load_memory(val_start, vlen, out_init)) *has_init = 1;
        } else if (strcmp(field_name, "mask") == 0) {
            if (*has_mask) { tkm_image_free(out_mask); *has_mask = 0; }
            if (tkm_image_load_memory(val_start, vlen, out_mask)) *has_mask = 1;
        } else if (strcmp(field_name, "prompt") == 0 && vlen > 0) {
            free(*out_prompt);
            *out_prompt = (char*)malloc(vlen + 1);
            if (*out_prompt) { memcpy(*out_prompt, val_start, vlen); (*out_prompt)[vlen] = '\0'; }
        } else if (strcmp(field_name, "negative_prompt") == 0 && vlen > 0) {
            free(*out_neg);
            *out_neg = (char*)malloc(vlen + 1);
            if (*out_neg) { memcpy(*out_neg, val_start, vlen); (*out_neg)[vlen] = '\0'; }
        } else if (strcmp(field_name, "size") == 0 && vlen > 0 && vlen < 32) {
            char sbuf[32]; memcpy(sbuf, val_start, vlen); sbuf[vlen] = '\0';
            char *xp = strchr(sbuf, 'x');
            if (!xp) xp = strchr(sbuf, 'X');
            if (xp) {
                *xp = '\0';
                int pw = 0, ph = 0;
                if (srv_parse_strict_int(sbuf, &pw) && srv_parse_strict_int(xp + 1, &ph) && pw > 0 && ph > 0) {
                    *out_w = pw;
                    *out_h = ph;
                }
            }
        } else if (strcmp(field_name, "n") == 0 && vlen > 0 && vlen < 16) {
            char tbuf[16]; memcpy(tbuf, val_start, vlen); tbuf[vlen] = '\0';
            int pn = 0;
            if (srv_parse_strict_int(tbuf, &pn) && pn > 0) *out_n = pn;
        } else if ((strcmp(field_name, "steps") == 0 || strcmp(field_name, "num_inference_steps") == 0) && vlen > 0 && vlen < 16) {
            char tbuf[16]; memcpy(tbuf, val_start, vlen); tbuf[vlen] = '\0';
            int ps = 0;
            if (srv_parse_strict_int(tbuf, &ps) && ps > 0) *out_steps = ps;
        } else if (strcmp(field_name, "guidance_scale") == 0 && vlen > 0 && vlen < 32) {
            char tbuf[32]; memcpy(tbuf, val_start, vlen); tbuf[vlen] = '\0';
            float pcfg = 0.0f;
            if (srv_parse_strict_float(tbuf, &pcfg) && pcfg >= 0.0f) *out_cfg = pcfg;
        } else if (strcmp(field_name, "strength") == 0 && vlen > 0 && vlen < 32) {
            char tbuf[32]; memcpy(tbuf, val_start, vlen); tbuf[vlen] = '\0';
            float pstr = 0.0f;
            if (srv_parse_strict_float(tbuf, &pstr) && pstr >= 0.0f) *out_strength = pstr;
        } else if (strcmp(field_name, "seed") == 0 && vlen > 0 && vlen < 32) {
            char tbuf[32]; memcpy(tbuf, val_start, vlen); tbuf[vlen] = '\0';
            uint64_t pseed = 0;
            if (srv_parse_strict_u64(tbuf, &pseed)) {
                *out_seed = pseed;
                *has_seed = 1;
            }
        } else if (strcmp(field_name, "scheduler") == 0 && vlen > 0) {
            size_t sc = vlen < sched_cap - 1 ? vlen : sched_cap - 1;
            memcpy(out_sched, val_start, sc);
            out_sched[sc] = '\0';
        }
        cur = next_b;
    }
    return (*has_init && *out_prompt && (*out_prompt)[0]) ? 1 : 0;
}

static void process_image_gen_job(SrvEngine *eng, SrvJob *job) {
    int is_edit = (job->job_kind == SRV_JOB_IMAGE_EDIT) ? 1 : 0;
    if (!eng->has_diffusion) {
        send_http_json(job->sock, 400, "Bad Request",
                       "{\"error\":{\"message\":\"Diffusion pipeline not loaded (launch server with --diffusion <pipeline_dir>)\"}}");
        tkm_close_sock(job->sock);
        return;
    }
    if (!job->body || job->body_len == 0) {
        send_http_json(job->sock, 400, "Bad Request",
                       "{\"error\":{\"message\":\"Empty request body for /v1/images endpoint\"}}");
        tkm_close_sock(job->sock);
        return;
    }

    char *prompt = NULL, *neg_prompt = NULL;
    TkmImage init_img = {0}, mask_img = {0};
    int has_init = 0, has_mask = 0;
    int req_w = 0, req_h = 0, n_imgs = 1;
    int steps = eng->diffusion.cfg.is_dit ? 20 : 25;
    float guidance = eng->diffusion.cfg.is_dit ? 4.5f : 7.5f;
    float strength = -1.0f;
    uint64_t seed = ((uint64_t)time(NULL) * 6364136223846793005ULL) ^ 0x9E3779B97F4A7C15ULL;
    int has_seed = 0;
    char sched_buf[32] = "";

    int is_mp = (strstr(job->content_type, "multipart/form-data") != NULL ||
                 strstr(job->content_type, "MULTIPART/FORM-DATA") != NULL);
    if (is_mp) {
        if (!parse_multipart_image_edit_request(
                job->content_type, (const uint8_t*)job->body, job->body_len,
                &init_img, &has_init, &mask_img, &has_mask,
                &prompt, &neg_prompt, &req_w, &req_h, &n_imgs, &steps,
                &guidance, &strength, &seed, &has_seed, sched_buf, sizeof(sched_buf))) {
            if (has_init) tkm_image_free(&init_img);
            if (has_mask) tkm_image_free(&mask_img);
            free(prompt); free(neg_prompt);
            send_http_json(job->sock, 400, "Bad Request",
                           "{\"error\":{\"message\":\"Invalid multipart /v1/images/edits request (requires valid 'image' and 'prompt')\"}}");
            tkm_close_sock(job->sock);
            return;
        }
    } else {
        size_t plen = 0, nlen = 0;
        const char *fp = find_top_key(job->body, "prompt");
        if (fp && *fp == '"') parse_json_str_alloc(fp, &prompt, &plen);
        if (!prompt || plen == 0) {
            free(prompt);
            send_http_json(job->sock, 400, "Bad Request",
                           "{\"error\":{\"message\":\"Missing required string field 'prompt'\"}}");
            tkm_close_sock(job->sock);
            return;
        }
        const char *fn = find_top_key(job->body, "negative_prompt");
        if (fn && *fn == '"') parse_json_str_alloc(fn, &neg_prompt, &nlen);

        const char *fimg = find_top_key(job->body, "image");
        if (fimg && *fimg == '"') {
            char *ib64 = NULL; size_t ilen = 0;
            if (parse_json_str_alloc(fimg, &ib64, &ilen) && ib64) {
                if (tkm_image_load_base64(ib64, ilen, &init_img)) has_init = 1;
                free(ib64);
            }
            if (!has_init) {
                free(prompt); free(neg_prompt);
                send_http_json(job->sock, 400, "Bad Request",
                               "{\"error\":{\"message\":\"Failed to decode base64 'image'\"}}");
                tkm_close_sock(job->sock);
                return;
            }
        } else if (is_edit) {
            free(prompt); free(neg_prompt);
            send_http_json(job->sock, 400, "Bad Request",
                           "{\"error\":{\"message\":\"Missing required 'image' field for /v1/images/edits\"}}");
            tkm_close_sock(job->sock);
            return;
        }

        const char *fmsk = find_top_key(job->body, "mask");
        if (fmsk && *fmsk == '"') {
            char *mb64 = NULL; size_t mlen = 0;
            if (parse_json_str_alloc(fmsk, &mb64, &mlen) && mb64) {
                if (tkm_image_load_base64(mb64, mlen, &mask_img)) has_mask = 1;
                free(mb64);
            }
            if (!has_mask) {
                if (has_init) tkm_image_free(&init_img);
                free(prompt); free(neg_prompt);
                send_http_json(job->sock, 400, "Bad Request",
                               "{\"error\":{\"message\":\"Failed to decode base64 'mask'\"}}");
                tkm_close_sock(job->sock);
                return;
            }
        }

        const char *fsz = find_top_key(job->body, "size");
        if (fsz && *fsz == '"') {
            char *szs = NULL; size_t szl = 0;
            int bad_size = 1;
            if (parse_json_str_alloc(fsz, &szs, &szl) && szs) {
                const char *xpos = strchr(szs, 'x');
                if (!xpos) xpos = strchr(szs, 'X');
                if (xpos) {
                    req_w = atoi(szs);
                    req_h = atoi(xpos + 1);
                    if (req_w >= HF_DIFF_MIN_IMAGE_DIM && req_w <= HF_DIFF_MAX_IMAGE_DIM &&
                        req_h >= HF_DIFF_MIN_IMAGE_DIM && req_h <= HF_DIFF_MAX_IMAGE_DIM) {
                        bad_size = 0;
                    }
                }
                free(szs);
            }
            if (bad_size) {
                if (has_init) tkm_image_free(&init_img);
                if (has_mask) tkm_image_free(&mask_img);
                free(prompt); free(neg_prompt);
                send_http_json(job->sock, 400, "Bad Request",
                               "{\"error\":{\"message\":\"Invalid 'size': width and height must be in [64, 2048] (e.g. '512x512')\"}}");
                tkm_close_sock(job->sock);
                return;
            }
        }

        const char *fnum = find_top_key(job->body, "n");
        if (fnum && isdigit((unsigned char)*fnum)) n_imgs = atoi(fnum);

        const char *fst = find_top_key(job->body, "steps");
        if (!fst) fst = find_top_key(job->body, "num_inference_steps");
        if (fst && isdigit((unsigned char)*fst)) steps = atoi(fst);

        const char *fg = find_top_key(job->body, "guidance_scale");
        if (fg && (*fg == '-' || isdigit((unsigned char)*fg))) guidance = strtof(fg, NULL);

        const char *fstr = find_top_key(job->body, "strength");
        if (fstr && (*fstr == '.' || isdigit((unsigned char)*fstr))) strength = strtof(fstr, NULL);

        const char *fsd = find_top_key(job->body, "seed");
        if (fsd && isdigit((unsigned char)*fsd)) { seed = (uint64_t)strtoull(fsd, NULL, 10); has_seed = 1; }

        const char *fsc = find_top_key(job->body, "scheduler");
        if (fsc && *fsc == '"') {
            char *scs = NULL; size_t scl = 0;
            if (parse_json_str_alloc(fsc, &scs, &scl) && scs) {
                snprintf(sched_buf, sizeof(sched_buf), "%s", scs);
                free(scs);
            }
        }
    }

    if ((req_w != 0 && (req_w < HF_DIFF_MIN_IMAGE_DIM || req_w > HF_DIFF_MAX_IMAGE_DIM)) ||
        (req_h != 0 && (req_h < HF_DIFF_MIN_IMAGE_DIM || req_h > HF_DIFF_MAX_IMAGE_DIM))) {
        if (has_init) tkm_image_free(&init_img);
        if (has_mask) tkm_image_free(&mask_img);
        free(prompt); free(neg_prompt);
        send_http_json(job->sock, 400, "Bad Request",
                       "{\"error\":{\"message\":\"Invalid 'size': width and height must be in [64, 2048]\"}}");
        tkm_close_sock(job->sock);
        return;
    }
    (void)has_seed;
    if (n_imgs < 1) n_imgs = 1;
    if (n_imgs > 4) n_imgs = 4;
    if (steps < 1)  steps = 1;
    if (steps > 200) steps = 200;
    if (strength < 0.0f) strength = (has_init && !has_mask) ? 0.75f : 1.0f;

    TkmDiffusionSchedType sched = (eng->diffusion.cfg.pred_type == TKM_PRED_FLOW_MATCH || eng->diffusion.cfg.is_dit)
        ? TKM_SCHED_RECTIFIED_FLOW : TKM_SCHED_DPMSOLVER_2M;
    if (sched_buf[0]) {
        if (!strcmp(sched_buf, "flow") || !strcmp(sched_buf, "rectified_flow")) sched = TKM_SCHED_RECTIFIED_FLOW;
        else if (!strcmp(sched_buf, "ddim"))  sched = TKM_SCHED_DDIM;
        else if (!strcmp(sched_buf, "euler")) sched = TKM_SCHED_EULER_DISCRETE;
        else if (!strcmp(sched_buf, "dpm++") || !strcmp(sched_buf, "dpmsolver")) sched = TKM_SCHED_DPMSOLVER_2M;
    }

    TkmImage imgs[4];
    memset(imgs, 0, sizeof(imgs));
    int ok_all = hf_diffusion_generate_images_ex(
        &eng->diffusion, prompt, neg_prompt ? neg_prompt : "",
        req_w, req_h, steps, guidance, sched, seed,
        has_init ? &init_img : NULL, has_mask ? &mask_img : NULL,
        strength, n_imgs, imgs);
    if (has_init) tkm_image_free(&init_img);
    if (has_mask) tkm_image_free(&mask_img);
    free(prompt);
    free(neg_prompt);

    if (!ok_all) {
        send_http_json(job->sock, 500, "Internal Server Error",
                       "{\"error\":{\"message\":\"Diffusion image generation failed\"}}");
        tkm_close_sock(job->sock);
        return;
    }

    SrvBuf rb = {NULL, 0, 0};
    char head[128];
    snprintf(head, sizeof(head), "{\"created\":%ld,\"data\":[", (long)time(NULL));
    sbuf_append(&rb, head);

    for (int k = 0; k < n_imgs; k++) {
        uint8_t *png_bytes = NULL;
        size_t png_len = 0;
        int ok_png = tkm_image_save_png_memory(&imgs[k], &png_bytes, &png_len);
        tkm_image_free(&imgs[k]);
        if (!ok_png || !png_bytes) {
            free(png_bytes);
            for (int r = k + 1; r < n_imgs; r++) tkm_image_free(&imgs[r]);
            ok_all = 0;
            break;
        }
        if (k > 0) sbuf_append(&rb, ",");
        sbuf_append(&rb, "{\"b64_json\":\"");
        srv_base64_encode(png_bytes, png_len, &rb);
        sbuf_append(&rb, "\"}");
        free(png_bytes);
    }

    if (!ok_all) {
        free(rb.data);
        send_http_json(job->sock, 500, "Internal Server Error",
                       "{\"error\":{\"message\":\"Diffusion PNG serialization failed\"}}");
        tkm_close_sock(job->sock);
        return;
    }

    sbuf_append(&rb, "]}");
    send_http_json(job->sock, 200, "OK", rb.data ? rb.data : "{}");
    free(rb.data);
    tkm_close_sock(job->sock);
}

/* =========================================================================
   v11.0.0 Iteration-Level Continuous Batching Scheduler (Paged KV-Cache)
   ========================================================================= */
enum {
    SRV_SLOT_EMPTY      = 0,
    SRV_SLOT_PREFILLING = 1,
    SRV_SLOT_DECODING   = 2
};

typedef struct {
    int                active;
    int                state;          /* SRV_SLOT_EMPTY / SRV_SLOT_PREFILLING / SRV_SLOT_DECODING */
    int                seq_id;
    tkm_sock_t         sock;
    ParsedChatReq      req;
    char               req_id[48];
    long               created;
    size_t             n_prompt;
    int32_t           *prompt_ids;     /* Owned while state == SRV_SLOT_PREFILLING */
    int                prefill_target; /* n_prompt - 1 */
    int                cached_tokens;
    int32_t            cur_tok;
    double             admit_ms;
    double             first_tok_ms;
    double             last_tok_ms;
    TkmGrammar        *gram;
    TkmGrammar        *tool_gram;
    uint32_t          *bitmask;
    int                mask_active;
    TkmUtf8Stream      utf8;
    SrvBuf             full_out;
    SrvBuf             pending_text;
    SrvBuf             tool_json_buf;
    SrvEmittedToolCall tcalls[SRV_MAX_TCALLS];
    int                n_tcalls;
    int                in_tool_call;
    int                gen_cnt;
    const char        *finish_reason;
    double             queued_ms;
    double             dequeue_ms;
    int                peak_batch;
    int                sample_failed;
} SrvPagedSlot;

static void srv_mark_job_completed(SrvEngine *eng) {
    srv_mutex_lock(&eng->queue.mu);
    eng->queue.completed_reqs++;
    if (eng->queue.max_requests > 0 && eng->queue.completed_reqs >= eng->queue.max_requests) {
        eng->queue.shutdown    = 1;
        eng->queue.active_exit = 1;
    }
    srv_mutex_unlock(&eng->queue.mu);
}

/* finish_mode: 0 = completed normally, 1 = cancelled/disconnected, 2 = failed (e.g. 503 already counted) */
static void srv_paged_finalize_slot(SrvEngine *eng, SrvPagedSlot *sl, int finish_mode) {
    if (!sl->active) return;
    /* Local opt-in only. The generated ID matches the HTTP response.
       Queue time ends just before parsing. First-token time includes prefill. */
    if (eng->bench_trace) {
        double end = hf_now_ms();
        printf("TKM_SERVICE {\"id\":\"%s\",\"queue_ms\":%.9g,\"ttft_ms\":%.9g,"
               "\"elapsed_ms\":%.9g,\"mode\":%d,\"sample_failed\":%d,\"batch\":%d,"
               "\"prompt\":%zu,\"generated\":%d,\"cached\":%d}\n",
               sl->req_id, sl->dequeue_ms - sl->queued_ms,
               sl->first_tok_ms > 0 ? sl->first_tok_ms - sl->queued_ms : -1.0,
               end - sl->queued_ms, finish_mode, sl->sample_failed, sl->peak_batch,
               sl->n_prompt, sl->gen_cnt, sl->cached_tokens);
        fflush(stdout);
    }
    tkm_runtime_paged_free_seq(eng->rt, sl->seq_id);

    srv_mutex_lock(&eng->queue.mu);
    eng->metrics.prompt_tokens_total     += (uint64_t)sl->n_prompt;
    eng->metrics.completion_tokens_total += (uint64_t)sl->gen_cnt;
    if (finish_mode == 1)      eng->metrics.requests_cancelled++;
    else if (finish_mode == 0) eng->metrics.requests_completed++;
    srv_mutex_unlock(&eng->queue.mu);

    if (finish_mode == 0) {
        if (sl->in_tool_call == 0) {
            if (sl->pending_text.len > 0) {
                srv_emit_text(&sl->req, sl->sock, sl->req_id, sl->created,
                              &sl->full_out, sl->pending_text.data, sl->pending_text.len);
            }
            char tail[512];
            if (tkm_utf8_stream_flush(&sl->utf8, tail, sizeof(tail)) > 0 && tail[0]) {
                srv_emit_text(&sl->req, sl->sock, sl->req_id, sl->created,
                              &sl->full_out, tail, strlen(tail));
            }
        }
        if (sl->n_tcalls > 0) sl->finish_reason = "tool_calls";

        if (sl->req.stream) {
            send_sse_chunk(sl->sock, sl->req_id, sl->created, sl->req.model, 0, NULL, sl->finish_reason);
            send_all(sl->sock, "data: [DONE]\n\n", 14);
        } else {
            SrvBuf resp = {NULL, 0, 0};
            char head[256];
            snprintf(head, sizeof(head),
                "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":",
                sl->req_id, sl->created);
            sbuf_append(&resp, head);
            sbuf_append_json_str(&resp, sl->req.model, strlen(sl->req.model));
            sbuf_append(&resp, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
            if (sl->n_tcalls > 0 && sl->full_out.len == 0) sbuf_append(&resp, "null");
            else sbuf_append_json_str(&resp, sl->full_out.data ? sl->full_out.data : "", sl->full_out.len);
            if (sl->n_tcalls > 0) {
                sbuf_append(&resp, ",\"tool_calls\":[");
                for (int ti = 0; ti < sl->n_tcalls; ti++) {
                    if (ti > 0) sbuf_append(&resp, ",");
                    sbuf_append(&resp, "{\"id\":");
                    sbuf_append_json_str(&resp, sl->tcalls[ti].id, strlen(sl->tcalls[ti].id));
                    sbuf_append(&resp, ",\"type\":\"function\",\"function\":{\"name\":");
                    sbuf_append_json_str(&resp, sl->tcalls[ti].name ? sl->tcalls[ti].name : "",
                                         sl->tcalls[ti].name ? strlen(sl->tcalls[ti].name) : 0);
                    sbuf_append(&resp, ",\"arguments\":");
                    const char *args = sl->tcalls[ti].arguments_json ? sl->tcalls[ti].arguments_json : "{}";
                    sbuf_append_json_str(&resp, args, strlen(args));
                    sbuf_append(&resp, "}}");
                }
                sbuf_append(&resp, "]");
            }
            sbuf_append(&resp, "},\"finish_reason\":");
            sbuf_append_json_str(&resp, sl->finish_reason, strlen(sl->finish_reason));
            char usage[256];
            snprintf(usage, sizeof(usage),
                "}],\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu,"
                "\"prompt_tokens_details\":{\"cached_tokens\":%d}}}",
                sl->n_prompt, sl->gen_cnt, sl->n_prompt + (size_t)sl->gen_cnt, sl->cached_tokens);
            sbuf_append(&resp, usage);
            send_http_json(sl->sock, 200, "OK", resp.data ? resp.data : "{}");
            free(resp.data);
        }
    }

    for (int ti = 0; ti < sl->n_tcalls; ti++) {
        free(sl->tcalls[ti].name);
        free(sl->tcalls[ti].arguments_json);
    }
    free(sl->prompt_ids);
    if (sl->gram) tkm_grammar_free(sl->gram);
    if (sl->tool_gram) tkm_grammar_free(sl->tool_gram);
    free(sl->bitmask);
    free(sl->pending_text.data);
    free(sl->tool_json_buf.data);
    free(sl->full_out.data);
    free_parsed_chat_req(&sl->req);
    tkm_close_sock(sl->sock);
    memset(sl, 0, sizeof(*sl));
    srv_mark_job_completed(eng);
}

static int srv_paged_admit_chat(SrvEngine *eng, SrvPagedSlot *sl, SrvJob *job, int seq_counter) {
    memset(sl, 0, sizeof(*sl));
    if (eng->bench_trace) {
        sl->queued_ms = job->queued_ms;
        sl->dequeue_ms = hf_now_ms();
    }
    if (!parse_openai_chat_request(eng, job->body, &sl->req)) {
        send_http_json(job->sock, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON chat request\"}}");
        tkm_close_sock(job->sock);
        srv_mark_job_completed(eng);
        return 0;
    }

    int32_t *prompt_ids = (int32_t*)malloc((size_t)eng->max_seq * sizeof(int32_t));
    size_t n_prompt = tkm_tokenizer_encode(eng->tok, sl->req.prompt_text,
                                           (eng->tmpl == TKM_CHAT_RAW && eng->mcfg.bos_id >= 0) ? 1 : 0,
                                           eng->tmpl != TKM_CHAT_RAW,
                                           prompt_ids, (size_t)eng->max_seq);
    if (n_prompt == 0) {
        prompt_ids[0] = (eng->mcfg.bos_id >= 0) ? eng->mcfg.bos_id : 0;
        n_prompt = 1;
    }
    if ((int)n_prompt > eng->max_seq - 8) n_prompt = (size_t)(eng->max_seq - 8);

    if (sl->req.gram_kind == 1) sl->gram = tkm_grammar_json_object_with_trie(eng->tok, eng->vocab_trie);
    else if (sl->req.gram_kind == 2 && sl->req.gram_spec) sl->gram = tkm_grammar_from_json_schema_with_trie(eng->tok, eng->vocab_trie, sl->req.gram_spec, sl->req.gram_len);
    else if (sl->req.gram_kind == 3 && sl->req.gram_spec) sl->gram = tkm_grammar_from_ebnf_with_trie(eng->tok, eng->vocab_trie, sl->req.gram_spec);

    if (sl->req.gram_kind != 0 && !sl->gram) {
        free(prompt_ids);
        free_parsed_chat_req(&sl->req);
        send_http_json(job->sock, 400, "Bad Request", "{\"error\":{\"message\":\"Failed to compile response_format grammar\"}}");
        tkm_close_sock(job->sock);
        srv_mark_job_completed(eng);
        return 0;
    }
    if (sl->req.num_tools > 0 && sl->req.tool_mode != SRV_TOOL_NONE && sl->req.tool_schema_json) {
        sl->tool_gram = tkm_grammar_from_json_schema_with_trie(eng->tok, eng->vocab_trie, sl->req.tool_schema_json, sl->req.tool_schema_len);
        if (!sl->tool_gram) {
            if (sl->gram) tkm_grammar_free(sl->gram);
            free(prompt_ids);
            free_parsed_chat_req(&sl->req);
            send_http_json(job->sock, 400, "Bad Request", "{\"error\":{\"message\":\"Failed to compile tools JSON schema\"}}");
            tkm_close_sock(job->sock);
            srv_mark_job_completed(eng);
            return 0;
        }
    }
    if (sl->gram || sl->tool_gram) {
        int words = (eng->mcfg.vocab_size + 31) / 32;
        sl->bitmask = (uint32_t*)calloc((size_t)words, sizeof(uint32_t));
    }
    if (sl->gram && sl->bitmask) {
        tkm_grammar_compute_bitmask(sl->gram, sl->bitmask, eng->mcfg.vocab_size);
        sl->mask_active = 1;
    } else if (sl->tool_gram && sl->bitmask &&
               (sl->req.tool_mode == SRV_TOOL_REQUIRED || sl->req.tool_mode == SRV_TOOL_FORCED_FN)) {
        sl->in_tool_call = 1;
        tkm_grammar_compute_bitmask(sl->tool_gram, sl->bitmask, eng->mcfg.vocab_size);
        sl->mask_active = 1;
    }

    int seq_id = tkm_runtime_paged_alloc_seq(eng->rt);
    if (seq_id < 0) {
        if (sl->gram) tkm_grammar_free(sl->gram);
        if (sl->tool_gram) tkm_grammar_free(sl->tool_gram);
        free(sl->bitmask);
        free(prompt_ids);
        free_parsed_chat_req(&sl->req);
        send_http_json(job->sock, 503, "Service Unavailable", "{\"error\":{\"message\":\"No free Paged KV sequence slots\"}}");
        tkm_close_sock(job->sock);
        srv_mark_job_completed(eng);
        return 0;
    }

    int cached = 0;
    int use_chunked = (eng->prefill_chunk > 0 && n_prompt > 1) ? 1 : 0;
    if (!use_chunked && n_prompt > 1) {
        if (!tkm_runtime_paged_prefill_seq(eng->rt, seq_id, prompt_ids, (int)(n_prompt - 1), &cached, NULL, 0)) {
            tkm_runtime_paged_free_seq(eng->rt, seq_id);
            if (sl->gram) tkm_grammar_free(sl->gram);
            if (sl->tool_gram) tkm_grammar_free(sl->tool_gram);
            free(sl->bitmask);
            free(prompt_ids);
            free_parsed_chat_req(&sl->req);
            srv_mutex_lock(&eng->queue.mu);
            eng->metrics.requests_503++;
            srv_mutex_unlock(&eng->queue.mu);
            send_http_json(job->sock, 503, "Service Unavailable", "{\"error\":{\"message\":\"Paged KV block pool exhausted during prefill\"}}");
            tkm_close_sock(job->sock);
            srv_mark_job_completed(eng);
            return 0;
        }
    }

    sl->active         = 1;
    sl->state          = use_chunked ? SRV_SLOT_PREFILLING : SRV_SLOT_DECODING;
    sl->seq_id         = seq_id;
    sl->sock           = job->sock;
    sl->created        = (long)time(NULL);
    sl->admit_ms       = hf_now_ms();
    snprintf(sl->req_id, sizeof(sl->req_id), "chatcmpl-%ld%04d", sl->created, seq_counter);
    sl->n_prompt       = n_prompt;
    sl->prefill_target = (int)(n_prompt - 1);
    sl->cached_tokens  = cached;
    sl->cur_tok        = prompt_ids[n_prompt - 1];
    sl->finish_reason  = "length";
    tkm_utf8_stream_init(&sl->utf8);
    if (use_chunked) {
        sl->prompt_ids = prompt_ids;
    } else {
        free(prompt_ids);
    }

    if (sl->req.stream) {
        const char *sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: close\r\n\r\n";
        send_all(sl->sock, sse_hdr, strlen(sse_hdr));
        send_sse_chunk(sl->sock, sl->req_id, sl->created, sl->req.model, 1, "", NULL);
    }
    return 1;
}

static int srv_chat_body_has_image(const char *body) {
    if (!body) return 0;
    const char *p = body;
    while ((p = strstr(p, "\"type\"")) != NULL) {
        p += 6;
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (*p != ':') continue;
        p++;
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (strncmp(p, "\"image_url\"", 11) == 0 || strncmp(p, "\"input_image\"", 13) == 0) {
            return 1;
        }
    }
    return 0;
}

#ifdef _WIN32
static unsigned __stdcall worker_thread_main(void *arg)
#else
static void *worker_thread_main(void *arg)
#endif
{
    SrvEngine *eng = (SrvEngine*)arg;

    if (!eng->paged_kv_enabled) {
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

            if (job.job_kind == SRV_JOB_AUDIO_TRANSCRIBE) process_audio_job(eng, &job, 0);
            else if (job.job_kind == SRV_JOB_AUDIO_TRANSLATE) process_audio_job(eng, &job, 1);
            else if (job.job_kind == SRV_JOB_IMAGE_GEN || job.job_kind == SRV_JOB_IMAGE_EDIT) process_image_gen_job(eng, &job);
            else if (job.job_kind == SRV_JOB_EMBEDDINGS) {
                if (eng->rt) process_embeddings_job(eng, &job);
                else {
                    send_http_json(job.sock, 400, "Bad Request", "{\"error\":{\"message\":\"LLM runtime not loaded\"}}");
                    tkm_close_sock(job.sock);
                }
            } else {
                if (eng->rt) process_chat_job(eng, &job);
                else {
                    send_http_json(job.sock, 400, "Bad Request", "{\"error\":{\"message\":\"LLM runtime not loaded\"}}");
                    tkm_close_sock(job.sock);
                }
            }
            free(job.body);
            srv_mark_job_completed(eng);
        }
    } else {
        /* Iteration-level Continuous Batching over Paged KV-Cache (with Chunked Prefill Interleaving) */
        SrvPagedSlot *batch_slots = (SrvPagedSlot*)calloc((size_t)eng->max_batch, sizeof(SrvPagedSlot));
        int active_cnt  = 0;
        int seq_counter = 1;
        int prefill_rr  = 0;

        for (;;) {
            srv_mutex_lock(&eng->queue.mu);
            /* Finalizing the last decode can take us straight to the condition
               wait. Publish the idle gauges under the same lock as /metrics. */
            if (active_cnt == 0) {
                eng->metrics.active_prefill_slots = 0;
                eng->metrics.active_decode_slots  = 0;
            }
            while (active_cnt == 0 && eng->queue.count == 0 && !eng->queue.shutdown && !g_srv_stop_requested) {
                srv_cond_wait(&eng->queue.not_empty, &eng->queue.mu);
            }
            if ((eng->queue.shutdown || g_srv_stop_requested) && active_cnt == 0 && eng->queue.count == 0) {
                srv_mutex_unlock(&eng->queue.mu);
                break;
            }
            if (g_srv_stop_requested) {
                /* Drain remaining queued jobs cleanly on graceful shutdown */
                while (eng->queue.count > 0) {
                    SrvJob drop = eng->queue.items[eng->queue.head];
                    eng->queue.head = (eng->queue.head + 1) % SRV_QUEUE_CAP;
                    eng->queue.count--;
                    eng->metrics.requests_cancelled++;
                    srv_mutex_unlock(&eng->queue.mu);
                    free(drop.body);
                    tkm_close_sock(drop.sock);
                    srv_mutex_lock(&eng->queue.mu);
                }
                srv_mutex_unlock(&eng->queue.mu);
                for (int s = 0; s < eng->max_batch; s++) {
                    if (batch_slots[s].active) {
                        srv_paged_finalize_slot(eng, &batch_slots[s], 1);
                        active_cnt--;
                    }
                }
                break;
            }

            /* Admit queued jobs into available batch slots before running next decode tick */
            while (eng->queue.count > 0) {
                TkmPagedKvStats pst;
                tkm_runtime_paged_get_stats(eng->rt, &pst);
                SrvJob peek = eng->queue.items[eng->queue.head];
                int is_vlm_job = (peek.job_kind == SRV_JOB_CHAT && eng->vision_rt &&
                                  srv_chat_body_has_image(peek.body));
                int needs_exclusive = is_vlm_job || (peek.job_kind == SRV_JOB_EMBEDDINGS) ||
                                      (peek.job_kind == SRV_JOB_IMAGE_GEN) || (peek.job_kind == SRV_JOB_IMAGE_EDIT);
                if (needs_exclusive && active_cnt > 0) {
                    break; /* Drain active text batch to 0 before running exclusive VLM/embeddings/diffusion job */
                }
                if (peek.job_kind == SRV_JOB_CHAT && !is_vlm_job && (active_cnt >= eng->max_batch || pst.num_blocks_free < 4)) {
                    break;
                }
                eng->queue.head = (eng->queue.head + 1) % SRV_QUEUE_CAP;
                eng->queue.count--;
                srv_mutex_unlock(&eng->queue.mu);

                if (peek.job_kind == SRV_JOB_AUDIO_TRANSCRIBE) {
                    process_audio_job(eng, &peek, 0);
                    srv_mark_job_completed(eng);
                } else if (peek.job_kind == SRV_JOB_AUDIO_TRANSLATE) {
                    process_audio_job(eng, &peek, 1);
                    srv_mark_job_completed(eng);
                } else if (peek.job_kind == SRV_JOB_IMAGE_GEN || peek.job_kind == SRV_JOB_IMAGE_EDIT) {
                    process_image_gen_job(eng, &peek);
                    srv_mark_job_completed(eng);
                } else if (peek.job_kind == SRV_JOB_EMBEDDINGS) {
                    process_embeddings_job(eng, &peek);
                    srv_mark_job_completed(eng);
                } else {
                    /* Multimodal vision chat falls back to single-seq VLM when batch is idle */
                    if (is_vlm_job) {
                        process_chat_job(eng, &peek);
                        srv_mark_job_completed(eng);
                    } else {
                        int slot_idx = -1;
                        for (int s = 0; s < eng->max_batch; s++) {
                            if (!batch_slots[s].active) { slot_idx = s; break; }
                        }
                        if (slot_idx < 0) {
                            send_http_json(peek.sock, 503, "Service Unavailable",
                                           "{\"error\":{\"message\":\"No free paged batch slots\"}}");
                            tkm_close_sock(peek.sock);
                            srv_mark_job_completed(eng);
                        } else if (srv_paged_admit_chat(eng, &batch_slots[slot_idx], &peek, seq_counter++)) {
                            active_cnt++;
                        }
                    }
                }
                free(peek.body);
                srv_mutex_lock(&eng->queue.mu);
            }
            srv_mutex_unlock(&eng->queue.mu);

            if (active_cnt <= 0) {
                srv_mutex_lock(&eng->queue.mu);
                eng->metrics.active_prefill_slots = 0;
                eng->metrics.active_decode_slots  = 0;
                srv_mutex_unlock(&eng->queue.mu);
                continue;
            }

            /* 1. Poll active sockets for client disconnect & immediately reclaim KV slots */
            for (int s = 0; s < eng->max_batch; s++) {
                if (!batch_slots[s].active) continue;
                if (g_srv_stop_requested || srv_sock_is_disconnected(batch_slots[s].sock)) {
                    srv_paged_finalize_slot(eng, &batch_slots[s], 1);
                    active_cnt--;
                }
            }
            if (active_cnt <= 0) {
                srv_mutex_lock(&eng->queue.mu);
                eng->metrics.active_prefill_slots = 0;
                eng->metrics.active_decode_slots  = 0;
                srv_mutex_unlock(&eng->queue.mu);
                continue;
            }

            /* 2. Advance one SRV_SLOT_PREFILLING slot by at most prefill_chunk tokens (round-robin) */
            for (int probe = 0; probe < eng->max_batch; probe++) {
                int s = (prefill_rr + probe) % eng->max_batch;
                SrvPagedSlot *sl = &batch_slots[s];
                if (!sl->active || sl->state != SRV_SLOT_PREFILLING) continue;
                prefill_rr = (s + 1) % eng->max_batch;

                int cached_step = 0, pf_done = 0;
                int ok = tkm_runtime_paged_prefill_chunk(
                    eng->rt, sl->seq_id, sl->prompt_ids, sl->prefill_target,
                    eng->prefill_chunk, &cached_step, &pf_done);
                srv_mutex_lock(&eng->queue.mu);
                eng->metrics.prefill_chunks_total++;
                srv_mutex_unlock(&eng->queue.mu);
                if (!ok) {
                    if (!sl->req.stream) {
                        send_http_json(sl->sock, 503, "Service Unavailable",
                                       "{\"error\":{\"message\":\"Paged KV block pool exhausted during chunked prefill\"}}");
                    }
                    srv_mutex_lock(&eng->queue.mu);
                    eng->metrics.requests_503++;
                    srv_mutex_unlock(&eng->queue.mu);
                    srv_paged_finalize_slot(eng, sl, 2);
                    active_cnt--;
                } else {
                    sl->cached_tokens += cached_step;
                    if (pf_done) {
                        free(sl->prompt_ids);
                        sl->prompt_ids = NULL;
                        sl->state = SRV_SLOT_DECODING;
                    }
                }
                break;
            }

            /* 3. Interleave one parallel decode step across all SRV_SLOT_DECODING slots */
            int             b_slots[64];
            int             b_sids[64];
            int32_t         b_toks[64];
            TkmSampleCfg    b_cfgs[64];
            const uint32_t *b_masks[64];
            int32_t         b_next[64];
            int             nb = 0;
            int             n_prefill = 0;

            for (int s = 0; s < eng->max_batch; s++) {
                if (!batch_slots[s].active) continue;
                if (batch_slots[s].state == SRV_SLOT_PREFILLING) {
                    n_prefill++;
                    continue;
                }
                b_slots[nb] = s;
                b_sids[nb]  = batch_slots[s].seq_id;
                b_toks[nb]  = batch_slots[s].cur_tok;
                b_cfgs[nb]  = batch_slots[s].req.scfg;
                b_masks[nb] = (batch_slots[s].mask_active && batch_slots[s].bitmask) ? batch_slots[s].bitmask : NULL;
                nb++;
            }

            srv_mutex_lock(&eng->queue.mu);
            eng->metrics.active_prefill_slots = n_prefill;
            eng->metrics.active_decode_slots  = nb;
            srv_mutex_unlock(&eng->queue.mu);

            if (nb <= 0) continue;

            if (!tkm_runtime_paged_sample_batch(eng->rt, b_sids, b_toks, b_cfgs, b_masks, nb, b_next)) {
                for (int k = 0; k < nb; k++) {
                    SrvPagedSlot *sl = &batch_slots[b_slots[k]];
                    sl->sample_failed = 1;
                    sl->finish_reason = "length";
                    srv_paged_finalize_slot(eng, sl, 0);
                    active_cnt--;
                }
                continue;
            }

            double step_now_ms = hf_now_ms();
            for (int k = 0; k < nb; k++) {
                SrvPagedSlot *sl = &batch_slots[b_slots[k]];
                if (eng->bench_trace && sl->peak_batch < nb) sl->peak_batch = nb;
                if (sl->gen_cnt == 0) {
                    sl->first_tok_ms = step_now_ms;
                    sl->last_tok_ms  = step_now_ms;
                    srv_mutex_lock(&eng->queue.mu);
                    eng->metrics.ttft_ms_sum += (step_now_ms - sl->admit_ms);
                    eng->metrics.ttft_count++;
                    srv_mutex_unlock(&eng->queue.mu);
                } else {
                    srv_mutex_lock(&eng->queue.mu);
                    eng->metrics.tpot_ms_sum += (step_now_ms - sl->last_tok_ms);
                    eng->metrics.tpot_count++;
                    srv_mutex_unlock(&eng->queue.mu);
                    sl->last_tok_ms = step_now_ms;
                }
                int32_t sampled = b_next[k];
                sl->cur_tok = sampled;
                SrvToolExecCtx tctx = {
                    eng, &sl->req, sl->sock, sl->req_id, sl->created,
                    sl->gram, sl->tool_gram, sl->bitmask, &sl->utf8,
                    &sl->full_out, &sl->pending_text, &sl->tool_json_buf,
                    sl->tcalls, &sl->n_tcalls, &sl->in_tool_call,
                    &sl->gen_cnt, &sl->finish_reason, 1, &sl->mask_active
                };
                int stop = srv_process_sampled_token(&tctx, sampled);
                if (stop || sl->gen_cnt >= sl->req.max_tokens ||
                    tkm_runtime_paged_seq_len(eng->rt, sl->seq_id) >= eng->max_seq - 1) {
                    srv_paged_finalize_slot(eng, sl, 0);
                    active_cnt--;
                }
            }
        }
        free(batch_slots);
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
            if (*q < '0' || *q > '9') return -1;
            char *endp = NULL;
            unsigned long long v = strtoull(q, &endp, 10);
            while (endp && (*endp == ' ' || *endp == '\t')) endp++;
            if (!endp || (*endp != '\r' && *endp != '\n' && *endp != '\0')) return -1;
            *out_val = (size_t)v;
            return 1;
        }
    }
    return 0;
}

static int find_ci_header_str(const char *hdr, const char *name, char *out_val, size_t out_cap) {
    if (!out_val || out_cap == 0) return 0;
    out_val[0] = '\0';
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
            size_t i = 0;
            while (q[i] && q[i] != '\r' && q[i] != '\n' && i + 1 < out_cap) {
                out_val[i] = q[i];
                i++;
            }
            out_val[i] = '\0';
            return 1;
        }
    }
    return 0;
}

static int read_http_request(tkm_sock_t sock, char *method, size_t mcap, char *path, size_t pcap,
                             char *content_type, size_t ct_cap,
                             char *auth_hdr, size_t auth_cap,
                             char **out_body, size_t *out_blen) {
    size_t cap = 16384, len = 0;
    char *buf = (char*)malloc(cap);
    if (!buf) return 0;

    char *hdr_end = NULL;
    double req_start_ms = hf_now_ms();
    while (!hdr_end) {
        if (hf_now_ms() - req_start_ms > 15000.0) { free(buf); return 0; }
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
    { char *q = strchr(path, '?'); if (q) *q = '\0'; }

    size_t clen = 0;
    {
        char te[64] = "";
        find_ci_header_str(buf, "transfer-encoding:", te, sizeof(te));
        if (te[0]) { /* chunked bodies are unsupported; refuse rather than mis-frame */
            const char *r = "HTTP/1.1 501 Not Implemented\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            send(sock, r, (int)strlen(r), 0);
            free(buf);
            return 0;
        }
    }
    if (find_ci_header_int(buf, "content-length:", &clen) < 0) {
        const char *r = "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        send(sock, r, (int)strlen(r), 0);
        free(buf);
        return 0;
    }
    find_ci_header_str(buf, "content-type:", content_type, ct_cap);
    if (auth_hdr && auth_cap > 0) find_ci_header_str(buf, "authorization:", auth_hdr, auth_cap);
    if (clen > 32ULL * 1024ULL * 1024ULL) { free(buf); return 0; }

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
        if (hf_now_ms() - req_start_ms > 15000.0) { free(body); return 0; }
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
    printf("Tokamak v%s Pure-C OpenAI Server (Paged KV Batching, GGUF/mmproj, MoE Offload, Whisper ASR, Diffusion)\n"
           "Usage: %s --model-dir <dir_or_gguf> [options]\n"
           "Options:\n"
           "  --model-dir <path>        Base HuggingFace model/VLM folder or single-file .gguf (--model alias)\n"
           "  --mmproj <path>           Optional GGUF vision projector (mmproj-*.gguf)\n"
           "  --whisper <path>          Optional Whisper ASR directory/.gguf for /v1/audio/transcriptions\n"
           "  --whisper-quant <mode>    Whisper quant: fp16|w8a16|w4a16 (default fp16)\n"
           "  --diffusion <path>        Optional Diffusers pipeline dir for /v1/images/generations\n"
           "  --diffusion-quant <mode>  Diffusion quant: fp16|w8a16|w4a16 (default fp16)\n"
           "  --diffusion-lora <path>   Optional LoRA adapter file for diffusion denoiser\n"
           "  --diffusion-low-vram      Sequential stage loading for <=6 GB VRAM cards\n"
           "  --host <ip>               Bind host IP (default 127.0.0.1, env: TKM_HOST)\n"
           "  --port <port>             Listen TCP port (default 8080, env: TKM_PORT)\n"
           "  --model-id <name>         Model identifier exposed in /v1/models\n"
           "  --quant <mode>            Weight quant: auto|w4a16|w8a16|fp16\n"
           "  --emb-quant <mode>        Embedding quant: fp16|w8a16|w4a16\n"
           "  --kv-quant <mode>         KV-Cache quant: fp16|int8|int4\n"
           "  --group-size <N>          Quantization group size (default 128)\n"
           "  --moe-offload             Offload routed MoE experts to Pinned Host RAM\n"
           "  --paged-kv                Enable Block-Table Paged KV-Cache & Continuous Batching\n"
           "  --max-batch <B>           Max concurrent sequences in Continuous Batching (default 8, max 64)\n"
           "  --kv-blocks <N>           Physical 16-token KV pages in VRAM pool (default 256)\n"
           "  --prefill-chunk <N>       Chunked Prefill tokens per interleaved tick in Paged-KV mode (default 64, 0=off)\n"
           "  --api-key <secret>        Require Authorization: Bearer <secret> on /v1/* and /metrics (env: TKM_API_KEY)\n"
           "  --split                   Enable dynamic VLM high-res tile splitting\n"
           "  --no-split                Force fast 1-crop global VLM encoding (default)\n"
           "  --max-seq <N>             KV-Cache context capacity (default 2048)\n"
           "  --kv-slots <N>            LRU prefix KV-Cache session slots (default 4, max 16)\n"
           "  --chunk-seq <N>           Prefill chunk window (default 64)\n"
           "  --lora <path>             Default LoRA adapter folder\n"
           "  --lora-named <name=path>  Register named adapter for hot-swapping\n"
           "  --draft-model <dir>       Optional smaller draft model for speculative decode\n"
           "  --draft-quant <mode>      Draft quantization: auto|w4a16|w8a16|fp16\n"
           "  --spec-k <N>              Draft lookahead steps (default 5)\n"
           "  --spec-ngram [N]          N-gram prompt-lookup speculation (default N=5)\n"
           "  --no-think                Default Qwen3 fast direct mode\n"
           "  --max-requests <N>        Exit cleanly after serving N requests\n"
           "  -v, --version             Print Tokamak server version and exit\n"
           "  -h, --help                Show this help message and exit\n"
           "Environment Variables (CLI flags override):\n"
           "  TKM_MODEL_DIR             Default path for --model-dir\n"
           "  TKM_HOST                  Default bind host IP\n"
           "  TKM_PORT                  Default listen TCP port\n"
           "  TKM_API_KEY               Default Bearer token for /v1/* and /metrics (prefer over --api-key)\n"
           "Probes (unauthenticated): GET /livez, GET /readyz, GET /health\n",
           tkm_version(), prog);
}

int main(int argc, char **argv) {
    hf_setup_utf8_console(&argc, &argv);

    const char *model_dir         = NULL;
    const char *mmproj_path       = NULL;
    const char *whisper_dir       = NULL;
    const char *whisper_quant_cli = "fp16";
    const char *diffusion_dir       = NULL;
    const char *diffusion_quant_cli = "fp16";
    const char *diffusion_lora_cli  = NULL;
    int         diffusion_low_vram  = 0;
    int         diffusion_tiled_vae = 0;
    const char *draft_dir         = NULL;
    const char *host              = "127.0.0.1";
    const char *model_id_arg      = NULL;
    const char *quant_cli         = "auto";
    const char *draft_quant_cli   = "auto";
    const char *emb_quant_cli     = "fp16";
    const char *kv_quant_cli      = "fp16";
    const char *lora_def_arg      = NULL;
    const char *named_lora_args[SRV_MAX_LORAS];
    int         n_named_loras     = 0;
    int         port              = 8080;
    int         group_override    = 0;
    int         max_seq           = 2048;
    int         kv_slots          = 4;
    int         chunk_seq         = 64;
    int         spec_k            = 5;
    int         spec_ngram        = 0;
    int         no_think          = 0;
    int         do_split          = 0;
    int         max_requests      = 0;
    int         moe_offload       = 0;
    int         paged_kv          = 0;
    int         max_batch         = 8;
    int         kv_blocks         = 256;
    int         prefill_chunk     = 64;
    const char *api_key_arg       = NULL;

    /* Environment variable defaults (explicit CLI flags override below) */
    const char *env_model_dir = getenv("TKM_MODEL_DIR");
    const char *env_host      = getenv("TKM_HOST");
    const char *env_port      = getenv("TKM_PORT");
    const char *env_api_key   = getenv("TKM_API_KEY");
    if (env_model_dir && env_model_dir[0]) model_dir = env_model_dir;
    if (env_host && env_host[0])           host = env_host;
    if (env_port && env_port[0])           port = atoi(env_port);
    if (env_api_key && env_api_key[0])     api_key_arg = env_api_key;

    for (int i = 1; i < argc; i++) {
        if ((!strcmp(argv[i], "--model-dir") || !strcmp(argv[i], "--model")) && i + 1 < argc) model_dir = argv[++i];
        else if (!strcmp(argv[i], "--mmproj") && i + 1 < argc)        mmproj_path = argv[++i];
        else if (!strcmp(argv[i], "--whisper") && i + 1 < argc)       whisper_dir = argv[++i];
        else if (!strcmp(argv[i], "--whisper-quant") && i + 1 < argc) whisper_quant_cli = argv[++i];
        else if (!strcmp(argv[i], "--diffusion") && i + 1 < argc)       diffusion_dir = argv[++i];
        else if (!strcmp(argv[i], "--diffusion-quant") && i + 1 < argc) diffusion_quant_cli = argv[++i];
        else if (!strcmp(argv[i], "--diffusion-lora") && i + 1 < argc)  diffusion_lora_cli = argv[++i];
        else if (!strcmp(argv[i], "--diffusion-low-vram"))              diffusion_low_vram = 1;
        else if (!strcmp(argv[i], "--diffusion-tiled-vae"))             diffusion_tiled_vae = 1;
        else if (!strcmp(argv[i], "--draft-model") && i + 1 < argc)   draft_dir = argv[++i];
        else if (!strcmp(argv[i], "--host") && i + 1 < argc)          host = argv[++i];
        else if (!strcmp(argv[i], "--port") && i + 1 < argc)          port = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--model-id") && i + 1 < argc)      model_id_arg = argv[++i];
        else if (!strcmp(argv[i], "--quant") && i + 1 < argc)         quant_cli = argv[++i];
        else if (!strcmp(argv[i], "--draft-quant") && i + 1 < argc)   draft_quant_cli = argv[++i];
        else if (!strcmp(argv[i], "--emb-quant") && i + 1 < argc)     emb_quant_cli = argv[++i];
        else if (!strcmp(argv[i], "--kv-quant") && i + 1 < argc)      kv_quant_cli = argv[++i];
        else if (!strcmp(argv[i], "--group-size") && i + 1 < argc)    group_override = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-seq") && i + 1 < argc)       { max_seq = atoi(argv[++i]); if (max_seq < 16) { fprintf(stderr, "[Error] --max-seq must be >= 16.\n"); return 1; } }
        else if (!strcmp(argv[i], "--kv-slots") && i + 1 < argc)      kv_slots = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--chunk-seq") && i + 1 < argc)     chunk_seq = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--moe-offload"))                   moe_offload = 1;
        else if (!strcmp(argv[i], "--paged-kv"))                      paged_kv = 1;
        else if (!strcmp(argv[i], "--max-batch") && i + 1 < argc)   { max_batch = atoi(argv[++i]); paged_kv = 1; }
        else if (!strcmp(argv[i], "--kv-blocks") && i + 1 < argc)   { kv_blocks = atoi(argv[++i]); paged_kv = 1; }
        else if (!strcmp(argv[i], "--prefill-chunk") && i + 1 < argc) prefill_chunk = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--api-key") && i + 1 < argc)       api_key_arg = argv[++i];
        else if (!strcmp(argv[i], "--lora") && i + 1 < argc)          lora_def_arg = argv[++i];
        else if (!strcmp(argv[i], "--lora-named") && i + 1 < argc) {
            if (n_named_loras < SRV_MAX_LORAS) named_lora_args[n_named_loras++] = argv[++i];
        }
        else if (!strcmp(argv[i], "--spec-k") && i + 1 < argc)        spec_k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--spec-ngram")) {
            spec_ngram = 5;
            if (i + 1 < argc && isdigit((unsigned char)argv[i + 1][0])) spec_ngram = atoi(argv[++i]);
        }
        else if (!strcmp(argv[i], "--no-think"))                      no_think = 1;
        else if (!strcmp(argv[i], "--split"))                         do_split = 1;
        else if (!strcmp(argv[i], "--no-split"))                      do_split = 0;
        else if (!strcmp(argv[i], "--max-requests") && i + 1 < argc)  max_requests = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--version") || !strcmp(argv[i], "-v")) {
            printf("tkm_serve %s\n", tkm_version());
            return 0;
        }
        else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            print_usage(argv[0]);
            return 0;
        }
        else {
            fprintf(stderr, "[Error] Unknown or incomplete option: %s\nRun '%s --help' for usage.\n", argv[i], argv[0]);
            return 1;
        }
    }
    {
        struct in_addr host_probe;
        if (strcmp(host, "localhost") != 0 && inet_pton(AF_INET, host, &host_probe) <= 0) {
            fprintf(stderr, "[Error] Invalid --host '%s' (expected IPv4 literal or 'localhost').\n", host);
            return 1;
        }
    }
    if (port < 1 || port > 65535) {
        fprintf(stderr, "[Error] Invalid port %d (expected 1..65535).\n", port);
        return 1;
    }
    if (!model_dir && !whisper_dir && !diffusion_dir) {
        print_usage(argv[0]);
        return 1;
    }

#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        fprintf(stderr, "[Error] WSAStartup failed.\n");
        return 1;
    }
    SetConsoleCtrlHandler(srv_win_ctrl_handler, TRUE);
#else
    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT,  srv_posix_sig_handler);
    signal(SIGTERM, srv_posix_sig_handler);
#endif

    if (kv_slots < 1) kv_slots = 1;
    if (kv_slots > SRV_MAX_KV_SLOTS) kv_slots = SRV_MAX_KV_SLOTS;

    SrvEngine *eng = (SrvEngine*)calloc(1, sizeof(SrvEngine));
    if (api_key_arg && api_key_arg[0]) {
        snprintf(eng->api_key, sizeof(eng->api_key), "%s", api_key_arg);
    }
    eng->max_seq       = max_seq;
    eng->num_kv_slots  = kv_slots;
    eng->active_slot   = -1;
    eng->chunk_seq     = chunk_seq;
    eng->prefill_chunk = prefill_chunk > 0 ? prefill_chunk : 0;
    eng->spec_k     = spec_k;
    eng->spec_ngram = spec_ngram;
    eng->no_think   = no_think;
    eng->def_scfg   = tkm_sample_cfg_default();
    eng->def_scfg.repetition_penalty = 1.05f;
    eng->queue.max_requests = max_requests;
    srv_mutex_init(&eng->queue.mu);
    srv_cond_init(&eng->queue.not_empty);

    double t0 = hf_now_ms();
    if (model_dir) {
        char cfg_path[512];
        snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", model_dir);
        int is_gguf = hf_is_gguf_path(model_dir);
        if (is_gguf) {
            if (!hf_parse_gguf_config(model_dir, &eng->mcfg)) {
                fprintf(stderr, "[Error] Failed to parse GGUF model: %s\n", model_dir);
                return 1;
            }
        } else {
            if (!hf_parse_config_json(cfg_path, &eng->mcfg)) {
                fprintf(stderr, "[Error] Failed to parse config: %s\n", cfg_path);
                return 1;
            }
            hf_inspect_safetensors_dir(model_dir, &eng->mcfg);
        }
        hf_apply_quant_flags(&eng->mcfg, quant_cli, emb_quant_cli, kv_quant_cli, group_override);
        if (moe_offload) eng->mcfg.moe_host_offload = 1;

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

        eng->tok = hf_load_tokenizer_auto(model_dir);
        if (!eng->tok) {
            fprintf(stderr, "[Error] Failed to load tokenizer from %s\n", model_dir);
            return 1;
        }
        hf_register_stop_tokens(eng->tok, &eng->mcfg);
        eng->tmpl          = tkm_tokenizer_detect_chat_template(eng->tok);
        eng->is_qwen3      = (!strcmp(eng->mcfg.model_type, "qwen3")) ? 1 : 0;
        eng->vocab_trie    = tkm_vocab_trie_build(eng->tok);
        eng->tool_open_id  = tkm_tokenizer_token_to_id(eng->tok, "<tool_call>");
        eng->tool_close_id = tkm_tokenizer_token_to_id(eng->tok, "</tool_call>");

        printf("=== [Tokamak v%s Pure-C OpenAI Server (%s)] ===\n",
               tkm_version(), paged_kv ? "Paged-KV Continuous Batching" : "Multi-Slot KV");
        printf("  Model      : %s (%s, %dL, H=%d, V=%d)\n",
               eng->model_id, eng->mcfg.model_type, eng->mcfg.num_hidden_layers,
               eng->mcfg.hidden_size, eng->mcfg.vocab_size);
        eng->rt = hf_compile_and_load_runtime(model_dir, &eng->mcfg, chunk_seq, max_seq, init_lora_file, NULL);
        if (!eng->rt) {
            fprintf(stderr, "[Error] Failed to ignite Tokamak runtime.\n");
            return 1;
        }

        if (paged_kv) {
            if (max_batch < 1) max_batch = 1;
            if (max_batch > 64) max_batch = 64;
            if (kv_blocks < 16) kv_blocks = 16;
            TkmPagedKvCfg pcfg = tkm_paged_kv_cfg_default();
            pcfg.num_blocks            = kv_blocks;
            pcfg.max_sequences         = max_batch;
            pcfg.max_seq_len           = max_seq;
            pcfg.kv_quant              = (eng->mcfg.kv_quant_mode == TKM_KV_INT8) ? TKM_KV_INT8 : TKM_KV_FP16;
            pcfg.enable_prefix_caching = 1;
            if (!tkm_runtime_enable_paged_kv(eng->rt, &pcfg)) {
                fprintf(stderr, "[Error] Failed to initialize Paged KV-Cache pool.\n");
                return 1;
            }
            const char *trace = getenv("TKM_BENCH_TRACE");
            eng->bench_trace = trace && strcmp(trace, "1") == 0;
            eng->paged_kv_enabled = 1;
            eng->max_batch        = max_batch;
            eng->kv_blocks        = kv_blocks;
            printf("  Paged KV   : %d physical blocks (16 tok/blk) | max_batch=%d | CoW prefix cache=ON\n",
                   kv_blocks, max_batch);
        }

        const char *vis_src = (mmproj_path && mmproj_path[0]) ? mmproj_path : model_dir;
        int has_vis_cfg = (mmproj_path && mmproj_path[0])
            ? hf_parse_mmproj_gguf_config(mmproj_path, &eng->mcfg, &eng->vcfg)
            : (!is_gguf && hf_parse_vision_config(cfg_path, &eng->mcfg, &eng->vcfg));
        if (has_vis_cfg) {
            if (mmproj_path && mmproj_path[0]) hf_resolve_vlm_image_token_id(eng->tok, &eng->vcfg);
            eng->vision_rt = hf_compile_and_load_vision_runtime(vis_src, &eng->vcfg, NULL);
            if (!eng->vision_rt) {
                fprintf(stderr, "[Error] Failed to ignite vision runtime.\n");
                return 1;
            }
            eng->do_img_split = do_split;
            printf("  Vision     : ViT+Connector (%dL, %dx%d, patch=%d, sf=%d, %d vis-tok/crop)\n",
                   eng->vcfg.vision_layers, eng->vcfg.image_size, eng->vcfg.image_size,
                   eng->vcfg.patch_size, eng->vcfg.scale_factor, eng->vcfg.image_seq_len);
        }

        if (draft_dir && !eng->paged_kv_enabled) {
            char dcfg_path[512];
            snprintf(dcfg_path, sizeof(dcfg_path), "%s/config.json", draft_dir);
            HfModelConfig dcfg;
            if (hf_parse_config_json(dcfg_path, &dcfg)) {
                hf_inspect_safetensors_dir(draft_dir, &dcfg);
                hf_apply_quant_flags(&dcfg, draft_quant_cli, "fp16", kv_quant_cli, group_override);
                eng->draft_rt = hf_compile_and_load_runtime(draft_dir, &dcfg, chunk_seq, max_seq, NULL, NULL);
            }
        }
        if (!eng->paged_kv_enabled && (eng->draft_rt || eng->spec_ngram > 0)) {
            int32_t warm_in[2] = {0, 0}, warm_out[2] = {0, 0};
            int warm_emit = 0;
            tkm_runtime_verify_speculative_tokens(eng->rt, warm_in, 1, warm_out, &warm_emit);
            tkm_runtime_reset_kv_cache(eng->rt);
        }

        if (!eng->paged_kv_enabled) {
            for (int i = 0; i < eng->num_kv_slots; i++) {
                eng->slots[i].tokens = (int32_t*)malloc((size_t)max_seq * sizeof(int32_t));
                eng->slots[i].snap   = tkm_kv_snapshot_create(eng->rt, max_seq);
                if (eng->draft_rt) eng->slots[i].draft_snap = tkm_kv_snapshot_create(eng->draft_rt, max_seq);
            }
        }
    } else {
        printf("=== [Tokamak v%s Pure-C OpenAI Multimodal Server] ===\n", tkm_version());
    }

    if (whisper_dir && whisper_dir[0]) {
        if (!hf_whisper_init(whisper_dir, whisper_quant_cli, kv_quant_cli, group_override, NULL, &eng->whisper)) {
            fprintf(stderr, "[Error] Failed to initialize Whisper ASR from %s\n", whisper_dir);
            return 1;
        }
        eng->has_whisper = 1;
        const char *s1 = strrchr(whisper_dir, '/');
        const char *s2 = strrchr(whisper_dir, '\\');
        const char *wb = (s1 && s2) ? (s1 > s2 ? s1 + 1 : s2 + 1) : (s1 ? s1 + 1 : (s2 ? s2 + 1 : whisper_dir));
        snprintf(eng->whisper_id, sizeof(eng->whisper_id), "%s", wb[0] ? wb : "whisper-1");
        if (!eng->model_id[0]) snprintf(eng->model_id, sizeof(eng->model_id), "%s", eng->whisper_id);
        printf("  Whisper ASR: %s (d=%d, enc=%dL, dec=%dL, mels=%d, vocab=%d)\n",
               eng->whisper_id, eng->whisper.cfg.d_model, eng->whisper.cfg.encoder_layers,
               eng->whisper.cfg.decoder_layers, eng->whisper.cfg.num_mel_bins, eng->whisper.cfg.vocab_size);
    }

    if (diffusion_dir && diffusion_dir[0]) {
        if (!hf_diffusion_pipeline_init_ex(&eng->diffusion, diffusion_dir, 0, 0, diffusion_quant_cli,
                                           group_override, diffusion_lora_cli, diffusion_low_vram,
                                           diffusion_tiled_vae, 0)) {
            fprintf(stderr, "[Error] Failed to initialize Diffusion pipeline from %s\n", diffusion_dir);
            return 1;
        }
        eng->has_diffusion = 1;
        const char *s1 = strrchr(diffusion_dir, '/');
        const char *s2 = strrchr(diffusion_dir, '\\');
        const char *db = (s1 && s2) ? (s1 > s2 ? s1 + 1 : s2 + 1) : (s1 ? s1 + 1 : (s2 ? s2 + 1 : diffusion_dir));
        snprintf(eng->diffusion_id, sizeof(eng->diffusion_id), "%s", db[0] ? db : "tokamak-diffusion");
        if (!eng->model_id[0]) snprintf(eng->model_id, sizeof(eng->model_id), "%s", eng->diffusion_id);
        printf("  Diffusion  : %s (%s, %dx%d, low_vram=%s)\n",
               eng->diffusion_id, eng->diffusion.cfg.is_dit ? "DiT/Flow" : "UNet2DCondition",
               eng->diffusion.img_w, eng->diffusion.img_h, diffusion_low_vram ? "ON" : "OFF");
    }

    printf("  Ready in   : %.1f ms | Endpoints: http://%s:%d/v1/{chat/completions,embeddings,audio/transcriptions,images/generations}\n",
           hf_now_ms() - t0, host, port);
    fflush(stdout);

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
    if (!strcmp(host, "localhost")) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    } else if (inet_pton(AF_INET, host, &addr.sin_addr) <= 0) {
        fprintf(stderr, "[Error] Invalid --host '%s' (expected IPv4 literal or 'localhost').\n", host);
        tkm_close_sock(lsock);
        return 1;
    }
    if (addr.sin_addr.s_addr != htonl(INADDR_LOOPBACK) && !eng->api_key[0]) {
        char bind_ip[INET_ADDRSTRLEN] = "0.0.0.0";
        inet_ntop(AF_INET, &addr.sin_addr, bind_ip, sizeof(bind_ip));
        fprintf(stderr,
                "[WARNING] Binding to non-loopback address (%s:%d) without an API key!\n"
                "          Set TKM_API_KEY or pass --api-key <secret> to protect /v1/* and /metrics.\n",
                bind_ip, port);
    }

    if (bind(lsock, (struct sockaddr*)&addr, sizeof(addr)) != 0 || listen(lsock, 64) != 0) {
        fprintf(stderr, "[Error] Failed to bind/listen on %s:%d.\n", host, port);
        tkm_close_sock(lsock);
        return 1;
    }

    for (;;) {
        srv_mutex_lock(&eng->queue.mu);
        int exit_now = eng->queue.active_exit || g_srv_stop_requested;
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
        {
#ifdef _WIN32
            DWORD to_ms = 10000;
            setsockopt(csock, SOL_SOCKET, SO_RCVTIMEO, (const char*)&to_ms, sizeof(to_ms));
            setsockopt(csock, SOL_SOCKET, SO_SNDTIMEO, (const char*)&to_ms, sizeof(to_ms));
#else
            struct timeval to_tv; to_tv.tv_sec = 10; to_tv.tv_usec = 0;
            setsockopt(csock, SOL_SOCKET, SO_RCVTIMEO, (const char*)&to_tv, sizeof(to_tv));
            setsockopt(csock, SOL_SOCKET, SO_SNDTIMEO, (const char*)&to_tv, sizeof(to_tv));
#endif
        }

        char method[16] = "", path[256] = "", content_type[256] = "", auth_hdr[4096] = "";
        char *body = NULL;
        size_t blen = 0;
        if (!read_http_request(csock, method, sizeof(method), path, sizeof(path),
                               content_type, sizeof(content_type),
                               auth_hdr, sizeof(auth_hdr), &body, &blen)) {
            tkm_close_sock(csock);
            continue;
        }

        if (!strcmp(method, "OPTIONS")) {
            const char *opt_resp =
                "HTTP/1.1 204 No Content\r\n"
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                "Connection: close\r\n\r\n";
            send_all(csock, opt_resp, strlen(opt_resp));
            free(body);
            tkm_close_sock(csock);
            continue;
        }
        if (!strcmp(method, "GET") && !strcmp(path, "/livez")) {
            char lbuf[160];
            if (g_srv_stop_requested) {
                snprintf(lbuf, sizeof(lbuf), "{\"status\":\"stopping\",\"version\":\"%s\"}", tkm_version());
                send_http_json(csock, 503, "Service Unavailable", lbuf);
            } else {
                snprintf(lbuf, sizeof(lbuf), "{\"status\":\"alive\",\"version\":\"%s\"}", tkm_version());
                send_http_json(csock, 200, "OK", lbuf);
            }
            free(body);
            tkm_close_sock(csock);
            continue;
        }
        if (!strcmp(method, "GET") && !strcmp(path, "/readyz")) {
            char rbuf[512];
            char esc_model[256];
            size_t em = 0;
            for (const char *mp = eng->model_id; *mp && em + 2 < sizeof(esc_model); mp++) {
                if (*mp == '"' || *mp == '\\') esc_model[em++] = '\\';
                if ((unsigned char)*mp >= 0x20) esc_model[em++] = *mp;
            }
            esc_model[em] = '\0';
            int ready = (!g_srv_stop_requested && (eng->rt != NULL || eng->has_whisper || eng->has_diffusion));
            if (ready) {
                snprintf(rbuf, sizeof(rbuf), "{\"status\":\"ready\",\"version\":\"%s\",\"model\":\"%s\"}",
                         tkm_version(), esc_model);
                send_http_json(csock, 200, "OK", rbuf);
            } else {
                snprintf(rbuf, sizeof(rbuf), "{\"status\":\"not_ready\",\"version\":\"%s\"}", tkm_version());
                send_http_json(csock, 503, "Service Unavailable", rbuf);
            }
            free(body);
            tkm_close_sock(csock);
            continue;
        }
        if (!strcmp(method, "GET") && !strcmp(path, "/health")) {
            char hbuf[768];
            char esc_model[256];
            size_t em = 0;
            for (const char *mp = eng->model_id; *mp && em + 2 < sizeof(esc_model); mp++) {
                if (*mp == '"' || *mp == '\\') esc_model[em++] = '\\';
                if ((unsigned char)*mp >= 0x20) esc_model[em++] = *mp;
            }
            esc_model[em] = '\0';
            if (eng->paged_kv_enabled && eng->rt) {
                TkmPagedKvStats pst;
                tkm_runtime_paged_get_stats(eng->rt, &pst);
                snprintf(hbuf, sizeof(hbuf),
                         "{\"status\":\"ok\",\"version\":\"%s\",\"model\":\"%s\",\"paged_kv\":true,"
                         "\"kv_blocks_used\":%d,\"kv_blocks_free\":%d,\"kv_blocks_total\":%d,"
                         "\"active_sequences\":%d,\"prefix_cache_hits\":%zu,\"cow_copies\":%zu,"
                         "\"whisper\":%s,\"diffusion\":%s}",
                         tkm_version(), esc_model, pst.num_blocks_used, pst.num_blocks_free, pst.num_blocks_total,
                         pst.active_sequences, pst.prefix_cache_hits, pst.cow_copies,
                         eng->has_whisper ? "true" : "false", eng->has_diffusion ? "true" : "false");
            } else {
                int slots_used = 0;
                int kv_pos = 0;
                srv_mutex_lock(&eng->queue.mu);
                for (int i = 0; i < eng->num_kv_slots; i++) {
                    if (eng->slots[i].used) slots_used++;
                }
                kv_pos = eng->rt ? tkm_runtime_get_kv_cache_pos(eng->rt) : 0;
                srv_mutex_unlock(&eng->queue.mu);
                snprintf(hbuf, sizeof(hbuf),
                         "{\"status\":\"ok\",\"version\":\"%s\",\"model\":\"%s\",\"paged_kv\":false,\"kv_pos\":%d,"
                         "\"kv_slots_used\":%d,\"kv_slots_total\":%d,\"whisper\":%s,\"diffusion\":%s}",
                         tkm_version(), esc_model, kv_pos,
                         slots_used, eng->num_kv_slots,
                         eng->has_whisper ? "true" : "false", eng->has_diffusion ? "true" : "false");
            }
            send_http_json(csock, 200, "OK", hbuf);
            free(body);
            tkm_close_sock(csock);
            continue;
        }
        if (!srv_check_api_key(eng, auth_hdr)) {
            srv_mutex_lock(&eng->queue.mu);
            eng->metrics.requests_auth_failed++;
            srv_mutex_unlock(&eng->queue.mu);
            send_http_json(csock, 401, "Unauthorized",
                           "{\"error\":{\"message\":\"Invalid or missing API key\",\"type\":\"authentication_error\"}}");
            free(body);
            tkm_close_sock(csock);
            continue;
        }
        if (!strcmp(method, "GET") && !strcmp(path, "/metrics")) {
            SrvMetrics m;
            int qdepth = 0;
            srv_mutex_lock(&eng->queue.mu);
            m = eng->metrics;
            qdepth = eng->queue.count;
            srv_mutex_unlock(&eng->queue.mu);
            double ttft_avg = m.ttft_count ? (m.ttft_ms_sum / (double)m.ttft_count) : 0.0;
            double tpot_avg = m.tpot_count ? (m.tpot_ms_sum / (double)m.tpot_count) : 0.0;
            char mbuf[2048];
            int n = snprintf(mbuf, sizeof(mbuf),
                "# HELP tokamak_requests_total Total inference requests enqueued\n"
                "# TYPE tokamak_requests_total counter\n"
                "tokamak_requests_total %llu\n"
                "tokamak_requests_completed_total %llu\n"
                "tokamak_requests_cancelled_total %llu\n"
                "tokamak_requests_auth_failed_total %llu\n"
                "tokamak_requests_503_total %llu\n"
                "tokamak_prompt_tokens_total %llu\n"
                "tokamak_completion_tokens_total %llu\n"
                "tokamak_prefill_chunks_total %llu\n"
                "tokamak_ttft_ms_avg %.3f\n"
                "tokamak_tpot_ms_avg %.3f\n"
                "tokamak_queue_depth %d\n"
                "tokamak_active_prefill_slots %d\n"
                "tokamak_active_decode_slots %d\n",
                (unsigned long long)m.requests_total,
                (unsigned long long)m.requests_completed,
                (unsigned long long)m.requests_cancelled,
                (unsigned long long)m.requests_auth_failed,
                (unsigned long long)m.requests_503,
                (unsigned long long)m.prompt_tokens_total,
                (unsigned long long)m.completion_tokens_total,
                (unsigned long long)m.prefill_chunks_total,
                ttft_avg, tpot_avg, qdepth,
                m.active_prefill_slots, m.active_decode_slots);
            if (eng->paged_kv_enabled && eng->rt && n > 0 && (size_t)n < sizeof(mbuf) - 256) {
                TkmPagedKvStats pst;
                tkm_runtime_paged_get_stats(eng->rt, &pst);
                snprintf(mbuf + n, sizeof(mbuf) - (size_t)n,
                    "tokamak_kv_blocks_used %d\n"
                    "tokamak_kv_blocks_free %d\n"
                    "tokamak_kv_blocks_total %d\n"
                    "tokamak_kv_prefix_cache_hits_total %zu\n"
                    "tokamak_kv_cow_copies_total %zu\n",
                    pst.num_blocks_used, pst.num_blocks_free, pst.num_blocks_total,
                    pst.prefix_cache_hits, pst.cow_copies);
            }
            send_http_text(csock, 200, "OK", "text/plain; version=0.0.4; charset=utf-8", mbuf);
            free(body);
            tkm_close_sock(csock);
            continue;
        }
        if (!strcmp(method, "GET") && !strcmp(path, "/v1/models")) {
            SrvBuf mb = {NULL, 0, 0};
            sbuf_append(&mb, "{\"object\":\"list\",\"data\":[");
            int first = 1;
            if (eng->rt) {
                sbuf_append(&mb, "{\"id\":");
                sbuf_append_json_str(&mb, eng->model_id, strlen(eng->model_id));
                sbuf_append(&mb, ",\"object\":\"model\",\"owned_by\":\"tokamak\"}");
                first = 0;
                for (int i = 0; i < eng->num_loras; i++) {
                    char lid[200];
                    snprintf(lid, sizeof(lid), "%s:%s", eng->model_id, eng->loras[i].name);
                    sbuf_append(&mb, ",{\"id\":");
                    sbuf_append_json_str(&mb, lid, strlen(lid));
                    sbuf_append(&mb, ",\"object\":\"model\",\"owned_by\":\"tokamak-lora\"}");
                }
            }
            if (eng->has_whisper) {
                if (!first) sbuf_append(&mb, ",");
                sbuf_append(&mb, "{\"id\":");
                sbuf_append_json_str(&mb, eng->whisper_id, strlen(eng->whisper_id));
                sbuf_append(&mb, ",\"object\":\"model\",\"owned_by\":\"tokamak-whisper\"}");
                first = 0;
            }
            if (eng->has_diffusion) {
                if (!first) sbuf_append(&mb, ",");
                sbuf_append(&mb, "{\"id\":");
                sbuf_append_json_str(&mb, eng->diffusion_id, strlen(eng->diffusion_id));
                sbuf_append(&mb, ",\"object\":\"model\",\"owned_by\":\"tokamak-diffusion\"}");
                first = 0;
            }
            sbuf_append(&mb, "]}");
            send_http_json(csock, 200, "OK", mb.data ? mb.data : "{}");
            free(mb.data);
            free(body);
            tkm_close_sock(csock);
            continue;
        }
        if (!strcmp(method, "POST") &&
            (!strcmp(path, "/v1/chat/completions") || !strcmp(path, "/v1/embeddings") ||
             !strcmp(path, "/v1/audio/transcriptions") || !strcmp(path, "/v1/audio/translations") ||
             !strcmp(path, "/v1/images/generations") || !strcmp(path, "/v1/images/edits"))) {
            int jkind = SRV_JOB_CHAT;
            if (!strcmp(path, "/v1/embeddings")) jkind = SRV_JOB_EMBEDDINGS;
            else if (!strcmp(path, "/v1/audio/transcriptions")) jkind = SRV_JOB_AUDIO_TRANSCRIBE;
            else if (!strcmp(path, "/v1/audio/translations"))   jkind = SRV_JOB_AUDIO_TRANSLATE;
            else if (!strcmp(path, "/v1/images/generations"))   jkind = SRV_JOB_IMAGE_GEN;
            else if (!strcmp(path, "/v1/images/edits"))         jkind = SRV_JOB_IMAGE_EDIT;
            srv_mutex_lock(&eng->queue.mu);
            if (eng->queue.count >= SRV_QUEUE_CAP) {
                eng->metrics.requests_503++;
                srv_mutex_unlock(&eng->queue.mu);
                send_http_json(csock, 503, "Service Unavailable", "{\"error\":{\"message\":\"Server queue full\"}}");
                free(body);
                tkm_close_sock(csock);
                continue;
            }
            eng->metrics.requests_total++;
            eng->queue.items[eng->queue.tail].sock     = csock;
            eng->queue.items[eng->queue.tail].body     = body;
            eng->queue.items[eng->queue.tail].body_len = blen;
            snprintf(eng->queue.items[eng->queue.tail].content_type,
                     sizeof(eng->queue.items[eng->queue.tail].content_type), "%s", content_type);
            eng->queue.items[eng->queue.tail].job_kind = jkind;
            eng->queue.items[eng->queue.tail].queued_ms = eng->bench_trace ? hf_now_ms() : 0.0;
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

    for (int i = 0; i < eng->num_kv_slots; i++) {
        free(eng->slots[i].tokens);
        if (eng->slots[i].snap) tkm_kv_snapshot_free(eng->slots[i].snap);
        if (eng->slots[i].draft_snap) tkm_kv_snapshot_free(eng->slots[i].draft_snap);
    }
    if (eng->has_whisper) hf_whisper_free(&eng->whisper);
    if (eng->has_diffusion) hf_diffusion_pipeline_free(&eng->diffusion);
    if (eng->vocab_trie) tkm_vocab_trie_free(eng->vocab_trie);
    if (eng->vision_rt) tkm_runtime_free(eng->vision_rt);
    if (eng->draft_rt) tkm_runtime_free(eng->draft_rt);
    if (eng->rt) tkm_runtime_free(eng->rt);
    if (eng->tok) tkm_tokenizer_free(eng->tok);
    srv_cond_free(&eng->queue.not_empty);
    srv_mutex_free(&eng->queue.mu);
    free(eng);
    return 0;
}
