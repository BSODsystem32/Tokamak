// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/*
 * src/tkm_core.c -- Table-Driven Parser (Loop Macros + Scope Paths + Optimizer Header),
 *                   Peephole Fuser, Shape Guards & Two-Phase Liveness Arena Planner
 */
#include "tkm.h"
#include "tkm_formula.h"
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>
#include <limits.h>
#include <setjmp.h>
#include <stdarg.h>

#define TKM_ROWS_PER_CTA 16

const char *tkm_version(void) {
    return TKM_VERSION_STR;
}

/* File-local non-fatal error trap used by tkm_parse_dsl_safe / tkm_optimize_and_bind_safe */
static int      g_core_trap_active = 0;
static int      g_core_quiet_diag = 0;
static jmp_buf  g_core_trap_jmp;
static char     g_core_trap_msg[512];
static void   (*g_core_trap_cleanup)(void) = NULL;

static int tkm_core_err_printf(FILE *stream, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    if (g_core_trap_active && stream == stderr) {
        int n = vsnprintf(g_core_trap_msg, sizeof(g_core_trap_msg), fmt, ap);
        va_end(ap);
        return n;
    }
    int n = vfprintf(stream, fmt, ap);
    va_end(ap);
    return n;
}

static void tkm_core_exit(int code) {
    if (g_core_trap_active) {
        if (g_core_trap_cleanup) {
            void (*fn)(void) = g_core_trap_cleanup;
            g_core_trap_cleanup = NULL;
            fn();
        }
        longjmp(g_core_trap_jmp, code ? code : 1);
    }
    exit(code);
}

/* Shared internal fatal hook so cross-TU fusion rules (e.g. tkm_registry.c)
 * can also be intercepted safely by tkm_optimize_and_bind_safe(). */
void tkm_core_fatal(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    if (g_core_trap_active) {
        vsnprintf(g_core_trap_msg, sizeof(g_core_trap_msg), fmt, ap);
        va_end(ap);
        tkm_core_exit(1);
    }
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    exit(1);
}

void tkm_core_set_quiet_diag(int quiet) {
    g_core_quiet_diag = quiet ? 1 : 0;
}

int tkm_core_diag_printf(const char *fmt, ...) {
    if (g_core_quiet_diag || g_core_trap_active) return 0;
    va_list ap;
    va_start(ap, fmt);
    int n = vfprintf(stderr, fmt, ap);
    va_end(ap);
    return n;
}

#define fprintf tkm_core_err_printf
#define exit(c) tkm_core_exit(c)

static void skip_ws(const char **p) {
    while (**p) {
        if (isspace((unsigned char)**p)) (*p)++;
        else if (**p == '#') { while (**p && **p != '\n') (*p)++; }
        else break;
    }
}

static int match_kw(const char **p, const char *kw) {
    skip_ws(p); size_t len = strlen(kw);
    if (strncmp(*p, kw, len) == 0 && !isalnum((unsigned char)(*p)[len]) && (*p)[len] != '_') {
        *p += len; return 1;
    }
    return 0;
}

static void read_ident(const char **p, char *out, int max_len) {
    skip_ws(p); int i = 0;
    while (**p && (isalnum((unsigned char)**p) || **p == '_' || **p == '.')) {
        if (i < max_len - 1) out[i++] = **p;
        (*p)++;
    }
    out[i] = '\0';
}

static void read_label_ident(const char **p, char *out, int max_len) {
    skip_ws(p); int i = 0;
    while (**p && (isalnum((unsigned char)**p) || **p == '_')) {
        if (i < max_len - 1) out[i++] = **p;
        (*p)++;
    }
    out[i] = '\0';
}

static float read_num(const char **p) {
    skip_ws(p); char *end; float v = strtof(*p, &end); *p = end; return v;
}

/* Parse dimensions before narrowing to float or int. A missing d remains
   available for GQA inference, whereas an explicit zero is invalid. */
static int read_qknorm_dimension(const char **p, const char *key) {
    skip_ws(p);
    char *end;
    double v = strtod(*p, &end);
    if (end == *p || !isfinite(v) || v < 1 || v > INT_MAX || v != floor(v) ||
        (*end && *end != ',' && *end != ')' && *end != '#' && !isspace((unsigned char)*end)))
        tkm_core_fatal("[TKM Parse Error] QKNorm %s must be a positive integer within int range.\n", key);
    *p = end;
    return (int)v;
}

static void join_scope(char *dst, size_t cap, const char *parent, const char *child) {
    if (!child || !child[0]) {
        snprintf(dst, cap, "%s", parent ? parent : "");
    } else if (!parent || !parent[0]) {
        snprintf(dst, cap, "%s", child);
    } else {
        snprintf(dst, cap, "%s.%s", parent, child);
    }
}

static int node_is_learnable(const TkmGraph *g, const TkmNode *n) {
    if (n->op == OP_CONV || n->op == OP_FC || n->op == OP_EMBEDDING ||
        n->op == OP_POS_EMBED_2D || n->op == OP_GROUPNORM ||
        n->op == OP_FC_TWIN_FUSED || n->op == OP_FC_QKV_FUSED) return 1;
    const TkmOpSpec *spec = tkm_find_spec_for_node(g, n);
    if (!spec) return 0;
    return (spec->res_flags & (RES_PARAM_BIAS | RES_PARAM_WEIGHT | RES_PARAM_BETA)) != 0;
}

static int scope_taken_by_non_paired_node(const TkmGraph *g, int upto_id, const char *cand) {
    for (int i = 1; i < upto_id; i++) {
        if (!node_is_learnable(g, &g->nodes[i])) continue;
        if (!strcmp(g->nodes[i].scope_name, cand)) return 1;
    }
    return 0;
}

static void assign_unique_scope(TkmGraph *g, TkmNode *n, const char *base_scope) {
    const char *base = (base_scope && base_scope[0]) ? base_scope : n->tag;
    if (!node_is_learnable(g, n)) {
        snprintf(n->scope_name, sizeof(n->scope_name), "%s", base);
        return;
    }
    if (!scope_taken_by_non_paired_node(g, n->id, base)) {
        snprintf(n->scope_name, sizeof(n->scope_name), "%s", base);
        return;
    }
    const TkmOpSpec *spec = tkm_find_spec_for_node(g, n);
    char op_low[32] = "op";
    if (spec && spec->dsl_name) {
        int k = 0;
        for (int i = 0; spec->dsl_name[i] && k < (int)sizeof(op_low) - 1; i++)
            op_low[k++] = (char)tolower((unsigned char)spec->dsl_name[i]);
        op_low[k] = '\0';
    }
    char cand[128];
    snprintf(cand, sizeof(cand), "%s.%s", base, op_low);
    if (!scope_taken_by_non_paired_node(g, n->id, cand)) {
        snprintf(n->scope_name, sizeof(n->scope_name), "%s", cand);
        return;
    }
    for (int idx = 2; idx < 1024; idx++) {
        snprintf(cand, sizeof(cand), "%s.%s_%d", base, op_low, idx);
        if (!scope_taken_by_non_paired_node(g, n->id, cand)) {
            snprintf(n->scope_name, sizeof(n->scope_name), "%s", cand);
            return;
        }
    }
    snprintf(n->scope_name, sizeof(n->scope_name), "%s_%d", base, n->id);
}

void tkm_graph_init(TkmGraph *g) {
    if (!g) return;
    if (g->init_magic == TKM_GRAPH_INIT_MAGIC) {
        if (g->uses_global_custom_ops) tkm_custom_ops_release();
        free(g->nodes);
        free(g->groups);
        tkm_graph_free_custom_ops(g);
    }
    memset(g, 0, sizeof(TkmGraph));
    g->init_magic = TKM_GRAPH_INIT_MAGIC;
}

void tkm_graph_free(TkmGraph *g) {
    if (!g) return;
    if (g->init_magic == TKM_GRAPH_INIT_MAGIC) {
        if (g->uses_global_custom_ops) tkm_custom_ops_release();
        free(g->nodes);
        free(g->groups);
        tkm_graph_free_custom_ops(g);
    }
    memset(g, 0, sizeof(TkmGraph));
}

int tkm_graph_clone(TkmGraph *dst, const TkmGraph *src) {
    if (!dst || !src) return 0;
    if (src->num_nodes < 0 || src->num_groups < 0) {
        if (dst != src) tkm_graph_free(dst);
        return 0;
    }
    if ((src->num_nodes > 0 && !src->nodes) || (src->num_groups > 0 && !src->groups)) {
        if (dst != src) tkm_graph_free(dst);
        return 0;
    }
    if (dst == src) return 1;

    TkmNode *new_nodes = NULL;
    PlasmaGroup *new_groups = NULL;
    int ncap = 0, gcap = 0;

    if (src->num_nodes > 0) {
        ncap = src->nodes_cap >= src->num_nodes ? src->nodes_cap : src->num_nodes;
        new_nodes = (TkmNode*)calloc((size_t)ncap, sizeof(TkmNode));
        if (!new_nodes) {
            tkm_graph_free(dst);
            return 0;
        }
        memcpy(new_nodes, src->nodes, (size_t)src->num_nodes * sizeof(TkmNode));
    }
    if (src->num_groups > 0) {
        gcap = src->groups_cap >= src->num_groups ? src->groups_cap : src->num_groups;
        new_groups = (PlasmaGroup*)calloc((size_t)gcap, sizeof(PlasmaGroup));
        if (!new_groups) {
            free(new_nodes);
            tkm_graph_free(dst);
            return 0;
        }
        memcpy(new_groups, src->groups, (size_t)src->num_groups * sizeof(PlasmaGroup));
    }

    if (dst->init_magic == TKM_GRAPH_INIT_MAGIC) {
        if (dst->uses_global_custom_ops) tkm_custom_ops_release();
        free(dst->nodes);
        free(dst->groups);
        tkm_graph_free_custom_ops(dst);
    }
    *dst = *src;
    dst->init_magic     = TKM_GRAPH_INIT_MAGIC;
    dst->nodes          = new_nodes;
    dst->nodes_cap      = ncap;
    dst->groups         = new_groups;
    dst->groups_cap     = gcap;
    dst->custom_ops     = NULL;
    dst->num_custom_ops = 0;
    dst->custom_ops_cap = 0;
    if (dst->uses_global_custom_ops) tkm_custom_ops_retain();
    if (!tkm_graph_clone_custom_ops(dst, src)) {
        tkm_graph_free(dst);
        return 0;
    }
    return 1;
}

int tkm_graph_alloc_node(TkmGraph *g) {
    if (!g) return -1;
    if (g->init_magic != TKM_GRAPH_INIT_MAGIC) {
        g->init_magic = TKM_GRAPH_INIT_MAGIC;
    }
    if (g->num_nodes >= g->nodes_cap) {
        int new_cap = (g->nodes_cap > 0) ? (g->nodes_cap * 2) : 256;
        while (new_cap <= g->num_nodes) new_cap *= 2;
        TkmNode *nn = (TkmNode*)realloc(g->nodes, (size_t)new_cap * sizeof(TkmNode));
        if (!nn) {
            fprintf(stderr, "[TKM Error] Out of host memory growing IR nodes to %d.\n", new_cap);
            exit(1);
        }
        memset(nn + g->nodes_cap, 0, (size_t)(new_cap - g->nodes_cap) * sizeof(TkmNode));
        g->nodes = nn;
        g->nodes_cap = new_cap;
    }
    int id = g->num_nodes++;
    memset(&g->nodes[id], 0, sizeof(TkmNode));
    g->nodes[id].id = id;
    return id;
}

int tkm_graph_alloc_group(TkmGraph *g) {
    if (!g) return -1;
    if (g->init_magic != TKM_GRAPH_INIT_MAGIC) {
        g->init_magic = TKM_GRAPH_INIT_MAGIC;
    }
    if (g->num_groups >= g->groups_cap) {
        int new_cap = (g->groups_cap > 0) ? (g->groups_cap * 2) : 64;
        while (new_cap <= g->num_groups) new_cap *= 2;
        PlasmaGroup *ng = (PlasmaGroup*)realloc(g->groups, (size_t)new_cap * sizeof(PlasmaGroup));
        if (!ng) {
            fprintf(stderr, "[TKM Error] Out of host memory growing PlasmaGroups to %d.\n", new_cap);
            exit(1);
        }
        memset(ng + g->groups_cap, 0, (size_t)(new_cap - g->groups_cap) * sizeof(PlasmaGroup));
        g->groups = ng;
        g->groups_cap = new_cap;
    }
    int gid = g->num_groups++;
    memset(&g->groups[gid], 0, sizeof(PlasmaGroup));
    g->groups[gid].id = gid;
    return gid;
}

static int new_node(TkmGraph *g, const TkmOpSpec *spec, int in0, int in1, int in2,
                    const char *tag, const char *scope_path) {
    int id = tkm_graph_alloc_node(g);
    TkmNode *n = &g->nodes[id];
    if (spec && g->custom_ops && spec >= g->custom_ops && spec < g->custom_ops + g->num_custom_ops) {
        n->spec_id = -((int)(spec - g->custom_ops) + 1);
    } else {
        n->spec_id = tkm_get_spec_index(spec);
        if (tkm_is_global_custom_spec_id(n->spec_id) && !g->uses_global_custom_ops) {
            g->uses_global_custom_ops = 1;
            tkm_custom_ops_retain();
        }
    }
    n->op = spec ? spec->op : OP_INPUT;
    n->cat = spec ? spec->cat : CAT_META;
    n->in0 = in0; n->in1 = in1; n->in2 = in2;
    n->plasma_grp = -1; n->out_buf_id = -1;
    n->tie_nid = -1;
    n->orig_fc_ids[0] = n->orig_fc_ids[1] = n->orig_fc_ids[2] = -1;
    n->orig_bias_ids[0] = n->orig_bias_ids[1] = n->orig_bias_ids[2] = -1;
    n->live_birth = -1; n->live_death = -1;
    n->k = 1; n->s = 1; n->p = 0;
    n->fval = spec ? spec->default_fval : 0.0f;
    n->fval2 = 4.0f;
    n->rope_theta = 10000.0f;
    n->rope_scale = 1.0f;
    n->rope_low_freq_factor = 1.0f;
    n->rope_high_freq_factor = 4.0f;
    n->rope_original_context_length = 8192.0f;
    n->moe_norm_topk = 1;
    n->conv_groups = 1;
    n->norm_groups = 32;
    n->upsample_mode = 0;
    n->time_flip_sin_to_cos = 1;
    n->rng_type = RNG_DEFAULT;
    n->attn_score_spec_id = TKM_HOOK_NONE;
    n->attn_mask_spec_id  = TKM_HOOK_NONE;
    n->attn_norm_spec_id  = TKM_HOOK_NONE;
    n->ssm_decay_spec_id  = TKM_HOOK_NONE;
    n->ssm_beta_spec_id   = TKM_HOOK_NONE;
    n->ssm_state_spec_id  = TKM_HOOK_NONE;
    n->cublaslt_epilogue  = TKM_EPILOGUE_NONE;
    n->fused_bias_nid     = -1;
    snprintf(n->tag, sizeof(n->tag), "%s_%d", tag ? tag : (spec ? spec->dsl_name : "input"), id);
    assign_unique_scope(g, n, scope_path);
    return id;
}

static int resolve_hook_spec(TkmGraph *g, const char *hook_name, const char *role,
                             const char *const *allowed_vars, int n_allowed) {
    int sid = -1;
    const TkmOpSpec *sp = tkm_find_spec_in_graph(g, hook_name, &sid);
    if (!sp || !sp->fwd_expr) {
        fprintf(stderr, "[TKM Error] Unknown or non-formula hook '%s' for %s (define via 'defop').\n",
                hook_name, role);
        exit(1);
    }
    for (int i = 0; i < sp->num_params; i++) {
        int ok = 0;
        for (int j = 0; j < n_allowed; j++) {
            if (strcmp(sp->param_names[i], allowed_vars[j]) == 0) { ok = 1; break; }
        }
        if (!ok) {
            fprintf(stderr, "[TKM Error] Hook '%s' for %s uses unsupported variable '%s'.\n",
                    hook_name, role, sp->param_names[i]);
            exit(1);
        }
    }
    if (tkm_is_global_custom_spec_id(sid) && !g->uses_global_custom_ops) {
        g->uses_global_custom_ops = 1;
        tkm_custom_ops_retain();
    }
    return sid;
}

static void parse_args(TkmGraph *g, const char **p, TkmNode *n) {
    skip_ws(p);
    if (**p != '(') return;
    (*p)++;
    int pos = 0;
    int explicit_bias = -1;
    while (**p && **p != ')') {
        skip_ws(p);
        const char *save = *p;
        char key[32];
        read_label_ident(p, key, sizeof(key));
        skip_ws(p);
        if (**p == '=') {
            (*p)++;
            if (!strcmp(key, "prng") || !strcmp(key, "rng")) {
                char rname[32];
                read_label_ident(p, rname, sizeof(rname));
                n->rng_type = tkm_parse_rng_name(rname);
            } else if (!strcmp(key, "causal")) {
                char value[32];
                read_label_ident(p, value, sizeof(value));
                n->causal = !strcmp(value, "true") || !strcmp(value, "causal") || !strcmp(value, "1");
            } else if (!strcmp(key, "mask")) {
                char value[64];
                read_label_ident(p, value, sizeof(value));
                if (!strcmp(value, "true") || !strcmp(value, "causal") || !strcmp(value, "1")) {
                    n->causal = 1;
                } else if (!strcmp(value, "false") || !strcmp(value, "none") || !strcmp(value, "0")) {
                    n->causal = 0;
                } else if (n->op == OP_GQA_ATTN) {
                    static const char *const k_mask_vars[] = { "q", "k", "h", "nh", "seq" };
                    n->attn_mask_spec_id = resolve_hook_spec(g, value, "GQA(mask=...)", k_mask_vars, 5);
                } else {
                    n->causal = 0;
                }
            } else if (!strcmp(key, "score") && n->op == OP_GQA_ATTN) {
                char value[64];
                read_label_ident(p, value, sizeof(value));
                static const char *const k_score_vars[] = { "s", "q", "k", "h", "nh", "seq", "w" };
                n->attn_score_spec_id = resolve_hook_spec(g, value, "GQA(score=...)", k_score_vars, 7);
            } else if (!strcmp(key, "attn_norm") && n->op == OP_GQA_ATTN) {
                char value[64];
                read_label_ident(p, value, sizeof(value));
                static const char *const k_norm_vars[] = { "s", "q", "k", "h", "nh", "seq", "w" };
                n->attn_norm_spec_id = resolve_hook_spec(g, value, "GQA(attn_norm=...)", k_norm_vars, 7);
            } else if (!strcmp(key, "decay") && n->op == OP_GATED_DELTANET) {
                char value[64];
                read_label_ident(p, value, sizeof(value));
                static const char *const k_decay_vars[] = { "a", "x", "w" };
                n->ssm_decay_spec_id = resolve_hook_spec(g, value, "GatedDeltaNet(decay=...)", k_decay_vars, 3);
            } else if (!strcmp(key, "beta") && n->op == OP_GATED_DELTANET) {
                char value[64];
                read_label_ident(p, value, sizeof(value));
                static const char *const k_beta_vars[] = { "b", "x", "w" };
                n->ssm_beta_spec_id = resolve_hook_spec(g, value, "GatedDeltaNet(beta=...)", k_beta_vars, 3);
            } else if (!strcmp(key, "state_update") && n->op == OP_GATED_DELTANET) {
                char value[64];
                read_label_ident(p, value, sizeof(value));
                static const char *const k_state_vars[] = { "s", "k", "v", "u", "g", "b" };
                n->ssm_state_spec_id = resolve_hook_spec(g, value, "GatedDeltaNet(state_update=...)", k_state_vars, 6);
            } else if (!strcmp(key, "bias")) {
                char value[32];
                read_label_ident(p, value, sizeof(value));
                explicit_bias = (!strcmp(value, "true") || !strcmp(value, "1")) ? 1 : 0;
                n->no_bias = !explicit_bias;
            } else if (!strcmp(key, "tie")) {
                read_ident(p, n->tie_target, sizeof(n->tie_target));
                if (explicit_bias < 0) n->no_bias = 1;
            } else if (!strcmp(key, "quant")) {
                char qmode[32];
                read_label_ident(p, qmode, sizeof(qmode));
                if (!strcmp(qmode, "w4a16") || !strcmp(qmode, "int4") || !strcmp(qmode, "q4") ||
                    !strcmp(qmode, "W4A16") || !strcmp(qmode, "INT4")) {
                    n->quant_type = TKM_QUANT_W4A16;
                } else if (!strcmp(qmode, "w8a16") || !strcmp(qmode, "int8") || !strcmp(qmode, "q8") ||
                           !strcmp(qmode, "W8A16") || !strcmp(qmode, "INT8")) {
                    n->quant_type = TKM_QUANT_W8A16;
                } else if (!strcmp(qmode, "fp8") || !strcmp(qmode, "fp8_e4m3") || !strcmp(qmode, "e4m3") ||
                           !strcmp(qmode, "FP8") || !strcmp(qmode, "FP8_E4M3") || !strcmp(qmode, "F8_E4M3")) {
                    n->quant_type = TKM_QUANT_FP8_E4M3;
                } else if (!strcmp(qmode, "fp8_e5m2") || !strcmp(qmode, "e5m2") ||
                           !strcmp(qmode, "FP8_E5M2") || !strcmp(qmode, "F8_E5M2")) {
                    n->quant_type = TKM_QUANT_FP8_E5M2;
                } else if (!strcmp(qmode, "none") || !strcmp(qmode, "NONE") || !strcmp(qmode, "fp16") || !strcmp(qmode, "FP16") || !strcmp(qmode, "bf16") || !strcmp(qmode, "BF16")) {
                    n->quant_type = TKM_QUANT_NONE;
                } else {
                    fprintf(stderr, "[TKM Parser Warning] Unknown node quant='%s'; defaulting to NONE.\n", qmode);
                    n->quant_type = TKM_QUANT_NONE;
                }
                n->quant_explicit = 1;
            } else if (!strcmp(key, "mode")) {
                char mv[32];
                read_label_ident(p, mv, sizeof(mv));
                if (n->op == OP_ROPE && (!strcmp(mv, "2d") || !strcmp(mv, "spatial2d") || !strcmp(mv, "vision2d"))) {
                    n->rope_2d = 1;
                } else if (n->op == OP_UPSAMPLE2D) {
                    n->upsample_mode = (!strcmp(mv, "bilinear") || !strcmp(mv, "linear")) ? 1 : 0;
                } else if (n->op == OP_ADALN) {
                    n->adaln_rms = (!strcmp(mv, "rms") || !strcmp(mv, "rmsnorm")) ? 1 : 0;
                } else if (n->op == OP_TIME_EMBED) {
                    n->is_ext_cond = (!strcmp(mv, "ext") || !strcmp(mv, "external") || !strcmp(mv, "cond")) ? 1 : 0;
                } else if (!strcmp(mv, "1d") || !strcmp(mv, "seq") || !strcmp(mv, "sequence")) {
                    n->pos2d_mode = 2;
                } else {
                    n->pos2d_mode = (!strcmp(mv, "bucket") || !strcmp(mv, "navit")) ? 1 : 0;
                }
            } else if (!strcmp(key, "flip_sin_to_cos") || !strcmp(key, "cos_first")) {
                char bv[32];
                read_label_ident(p, bv, sizeof(bv));
                n->time_flip_sin_to_cos = (!strcmp(bv, "true") || !strcmp(bv, "1")) ? 1 : 0;
            } else if (!strcmp(key, "norm_topk")) {
                char bv[32];
                read_label_ident(p, bv, sizeof(bv));
                n->moe_norm_topk = (!strcmp(bv, "true") || !strcmp(bv, "1")) ? 1 : 0;
            } else if (!strcmp(key, "shared_gate")) {
                char bv[32];
                read_label_ident(p, bv, sizeof(bv));
                n->moe_shared_gate = (!strcmp(bv, "true") || !strcmp(bv, "1")) ? 1 : 0;
            } else if (!strcmp(key, "offload")) {
                char bv[32];
                read_label_ident(p, bv, sizeof(bv));
                n->moe_host_offload = (!strcmp(bv, "host") || !strcmp(bv, "pinned") ||
                                       !strcmp(bv, "true") || !strcmp(bv, "1")) ? 1 : 0;
            } else if (!strcmp(key, "spatial_2d") || !strcmp(key, "rope_2d")) {
                char bv[32];
                read_label_ident(p, bv, sizeof(bv));
                n->rope_2d = (!strcmp(bv, "true") || !strcmp(bv, "1")) ? 1 : 0;
            } else if (n->op == OP_QKNORM && !strcmp(key, "d")) {
                n->head_dim = read_qknorm_dimension(p, key);
            } else if (n->op == OP_QKNORM &&
                       (!strcmp(key, "c") || !strcmp(key, "out") || !strcmp(key, "dim"))) {
                n->c_out = read_qknorm_dimension(p, key);
            } else {
                float v = read_num(p);
                if (!strcmp(key, "c") || !strcmp(key, "out") || (!strcmp(key, "dim") && n->op != OP_MOE_FFN && n->op != OP_GATED_DELTANET)) n->c_out = (int)v;
                else if (!strcmp(key, "vocab") || !strcmp(key, "v")) n->vocab_size = (int)v;
                else if (!strcmp(key, "k") && n->op == OP_MOE_FFN) n->moe_top_k = (int)v;
                else if (!strcmp(key, "k") || !strcmp(key, "grid") || !strcmp(key, "grid_size") ||
                         !strcmp(key, "scale_factor") || !strcmp(key, "len") || !strcmp(key, "max_len")) n->k = (int)v;
                else if (!strcmp(key, "s")) n->s = (int)v;
                else if (!strcmp(key, "p")) n->p = (int)v;
                else if (!strcmp(key, "pad_r") || !strcmp(key, "pr")) n->pad_r = (int)v;
                else if (!strcmp(key, "pad_b") || !strcmp(key, "pb")) n->pad_b = (int)v;
                else if (!strcmp(key, "pad_rb") || !strcmp(key, "asym_pad")) { n->pad_r = (int)v; n->pad_b = (int)v; }
                else if (!strcmp(key, "groups") || !strcmp(key, "num_groups")) {
                    if (n->op == OP_GROUPNORM) n->norm_groups = (int)v;
                    else n->conv_groups = (int)v;
                }
                else if (!strcmp(key, "q") || !strcmp(key, "heads") || !strcmp(key, "num_heads")) n->q_heads = (int)v;
                else if (!strcmp(key, "kv") || !strcmp(key, "kv_heads")) n->kv_heads = (int)v;
                else if (!strcmp(key, "ctx_dim") || !strcmp(key, "enc_dim") || !strcmp(key, "kv_dim")) n->ctx_dim = (int)v;
                else if (!strcmp(key, "d") && n->op == OP_MOE_FFN) n->moe_interm = (int)v;
                else if (!strcmp(key, "d") || (!strcmp(key, "dim") && n->op == OP_GATED_DELTANET)) n->head_dim = (int)v;
                else if (!strcmp(key, "experts") || !strcmp(key, "num_experts") || !strcmp(key, "e")) n->moe_experts = (int)v;
                else if (!strcmp(key, "top_k") || !strcmp(key, "topk")) n->moe_top_k = (int)v;
                else if (!strcmp(key, "interm") || !strcmp(key, "intermediate") || !strcmp(key, "ffn_dim") ||
                         (!strcmp(key, "dim") && n->op == OP_MOE_FFN)) n->moe_interm = (int)v;
                else if (!strcmp(key, "shared_interm") || !strcmp(key, "shared") || !strcmp(key, "shared_dim")) n->moe_shared_interm = (int)v;
                else if (!strcmp(key, "window_2d") || !strcmp(key, "win2d")) n->window_2d = (int)v;
                else if (!strcmp(key, "group") || !strcmp(key, "group_size")) n->quant_group_size = (int)v;
                else if (!strcmp(key, "lora_r")) { n->lora_r = (int)v; n->lora_explicit = 1; }
                else if (!strcmp(key, "lora_alpha")) n->lora_alpha = v;
                else if (!strcmp(key, "softcap")) n->attn_softcap = v;
                else if (!strcmp(key, "window") || !strcmp(key, "sliding_window")) n->sliding_window = (int)v;
                else if (!strcmp(key, "chunk") || !strcmp(key, "chunk_rows")) n->chunk_explicit = (int)v;
                else if (!strcmp(key, "theta")) n->rope_theta = v;
                else if (!strcmp(key, "max_period") || !strcmp(key, "period") || !strcmp(key, "eps")) { n->fval = v; n->fval_explicit = 1; }
                else if (!strcmp(key, "scale")) {
                    if (n->op == OP_PIXEL_SHUFFLE || n->op == OP_PIXEL_UNSHUFFLE || n->op == OP_UPSAMPLE2D) n->k = (int)v;
                    else n->rope_scale = v;
                }
                else if (!strcmp(key, "mrope_t")) n->mrope_sections[0] = (int)v;
                else if (!strcmp(key, "mrope_h")) n->mrope_sections[1] = (int)v;
                else if (!strcmp(key, "mrope_w")) n->mrope_sections[2] = (int)v;
                else if (!strcmp(key, "low_freq_factor")) n->rope_low_freq_factor = v;
                else if (!strcmp(key, "high_freq_factor")) n->rope_high_freq_factor = v;
                else if (!strcmp(key, "original_context_length")) n->rope_original_context_length = v;
                else if (!strcmp(key, "r") && (n->op == OP_PIXEL_SHUFFLE || n->op == OP_PIXEL_UNSHUFFLE || n->op == OP_UPSAMPLE2D)) n->k = (int)v;
                else if (!strcmp(key, "r") || !strcmp(key, "sigma") || !strcmp(key, "radius")) n->fval2 = v;
                else { n->fval = v; n->fval_explicit = 1; }
            }
        } else {
            *p = save;
            float v = read_num(p);
            if (pos == 0) {
                if (n->op == OP_FC || n->op == OP_CONV || n->op == OP_CONV1D || n->op == OP_TIME_EMBED) n->c_out = (int)v;
                else if (n->op == OP_EMBEDDING) n->vocab_size = (int)v;
                else if (n->op == OP_MOE_FFN) n->moe_experts = (int)v;
                else if (n->op == OP_GATED_DELTANET || n->op == OP_CROSS_ATTN) n->q_heads = (int)v;
                else if (n->op == OP_GROUPNORM) {
                    if (v >= 1.0f) n->norm_groups = (int)v;
                    else { n->fval = v; n->fval_explicit = 1; }
                }
                else if (n->op == OP_MIXPOOL || n->op == OP_AVGPOOL ||
                         n->op == OP_POS_EMBED_2D || n->op == OP_PIXEL_SHUFFLE ||
                         n->op == OP_PIXEL_UNSHUFFLE || n->op == OP_UPSAMPLE2D) n->k = (int)v;
                else { n->fval = v; n->fval_explicit = 1; }
            } else if (pos == 1) {
                if (n->op == OP_EMBEDDING) n->c_out = (int)v;
                else if (n->op == OP_MOE_FFN) n->moe_top_k = (int)v;
                else if (n->op == OP_GATED_DELTANET || n->op == OP_CROSS_ATTN) n->head_dim = (int)v;
                else if (n->op == OP_GROUPNORM || n->op == OP_TIME_EMBED) { n->fval = v; n->fval_explicit = 1; }
                else n->fval2 = v;
            } else if (pos == 2) {
                if (n->op == OP_MOE_FFN) n->moe_interm = (int)v;
            }
            pos++;
        }
        skip_ws(p);
        if (**p == ',') (*p)++;
    }
    if (**p == ')') (*p)++;
}

static void parse_optimizer_spec(TkmOptimizerCfg *opt, const char **p) {
    char oname[32];
    read_label_ident(p, oname, sizeof(oname));
    if (!strcmp(oname, "adamw") || !strcmp(oname, "AdamW")) {
        opt->type = OPT_ADAMW;
        opt->weight_decay = 0.01f;
    } else {
        opt->type = OPT_SGD;
        opt->weight_decay = 1e-4f;
    }
    skip_ws(p);
    if (**p != '(') return;
    (*p)++;
    while (**p && **p != ')') {
        skip_ws(p);
        char key[32];
        read_label_ident(p, key, sizeof(key));
        skip_ws(p);
        if (**p == '=') {
            (*p)++;
            skip_ws(p);
            if (!strcmp(key, "loss_scale")) {
                if (isalpha((unsigned char)**p)) {
                    char mode[32];
                    read_label_ident(p, mode, sizeof(mode));
                    if (!strcmp(mode, "dynamic") || !strcmp(mode, "auto") || !strcmp(mode, "true")) {
                        opt->dynamic_loss_scale = 1;
                        if (opt->init_loss_scale <= 1.0f) opt->init_loss_scale = 1024.0f;
                    } else {
                        opt->dynamic_loss_scale = 0;
                        opt->init_loss_scale = 1.0f;
                    }
                } else {
                    opt->init_loss_scale = read_num(p);
                    opt->dynamic_loss_scale = 0;
                }
            } else if (!strcmp(key, "sched") || !strcmp(key, "lr_sched") || !strcmp(key, "schedule")) {
                char smode[32];
                read_label_ident(p, smode, sizeof(smode));
                if (!strcmp(smode, "cosine") || !strcmp(smode, "cos")) opt->lr_sched = TKM_LR_COSINE;
                else if (!strcmp(smode, "linear") || !strcmp(smode, "lin")) opt->lr_sched = TKM_LR_LINEAR;
                else if (!strcmp(smode, "warmup") || !strcmp(smode, "constant_warmup") || !strcmp(smode, "constant"))
                    opt->lr_sched = TKM_LR_CONSTANT_WARMUP;
                else opt->lr_sched = TKM_LR_NONE;
            } else {
                float val = read_num(p);
                if (!strcmp(key, "momentum") || !strcmp(key, "mom")) opt->momentum = val;
                else if (!strcmp(key, "beta1") || !strcmp(key, "b1")) opt->beta1 = val;
                else if (!strcmp(key, "beta2") || !strcmp(key, "b2")) opt->beta2 = val;
                else if (!strcmp(key, "eps")) opt->eps = val;
                else if (!strcmp(key, "wd") || !strcmp(key, "weight_decay")) opt->weight_decay = val;
                else if (!strcmp(key, "grad_clip") || !strcmp(key, "clip")) opt->grad_clip = val;
                else if (!strcmp(key, "init_scale")) opt->init_loss_scale = val;
                else if (!strcmp(key, "accum_steps") || !strcmp(key, "grad_accum") || !strcmp(key, "grad_accum_steps"))
                    opt->grad_accum_steps = ((int)val > 1) ? (int)val : 1;
                else if (!strcmp(key, "warmup") || !strcmp(key, "warmup_steps"))
                    opt->warmup_steps = ((int)val > 0) ? (int)val : 0;
                else if (!strcmp(key, "total_steps") || !strcmp(key, "max_steps") || !strcmp(key, "decay_steps"))
                    opt->total_steps = ((int)val > 0) ? (int)val : 0;
                else if (!strcmp(key, "min_lr_ratio")) {
                    if (val < 0.0f || val > 1.0f) {
                        float clamped = (val < 0.0f) ? 0.0f : 1.0f;
                        fprintf(stderr, "[TKM Warning] optimizer min_lr_ratio (%.4g) out of [0, 1]; clamped to %.4g.\n",
                                (double)val, (double)clamped);
                        val = clamped;
                    }
                    opt->min_lr_ratio = val;
                }
            }
        }
        skip_ws(p);
        if (**p == ',') (*p)++;
    }
    if (**p == ')') (*p)++;
    if ((opt->lr_sched == TKM_LR_COSINE || opt->lr_sched == TKM_LR_LINEAR) &&
        opt->total_steps <= opt->warmup_steps) {
        fprintf(stderr, "[TKM Warning] optimizer %s schedule has total_steps (%d) <= warmup_steps (%d); LR will remain at peak after warmup.\n",
                opt->lr_sched == TKM_LR_COSINE ? "cosine" : "linear", opt->total_steps, opt->warmup_steps);
    }
}

typedef struct {
    char name[128];
    int  tail_nid;
} TkmScopeSym;

typedef struct {
    TkmScopeSym *entries;
    int          count;
    int          cap;
} TkmScopeTable;

static void record_scope_sym(TkmScopeTable *tab, const char *name, int tail_nid) {
    if (!tab || !name || !name[0] || tail_nid < 0) return;
    for (int i = tab->count - 1; i >= 0; i--) {
        if (!strcmp(tab->entries[i].name, name)) {
            tab->entries[i].tail_nid = tail_nid;
            return;
        }
    }
    if (tab->count >= tab->cap) {
        int ncap = (tab->cap > 0) ? (tab->cap * 2) : 256;
        TkmScopeSym *ne = (TkmScopeSym*)realloc(tab->entries, (size_t)ncap * sizeof(TkmScopeSym));
        if (!ne) return;
        tab->entries = ne;
        tab->cap = ncap;
    }
    snprintf(tab->entries[tab->count].name, sizeof(tab->entries[tab->count].name), "%s", name);
    tab->entries[tab->count].tail_nid = tail_nid;
    tab->count++;
}

static int lookup_scope_sym(const TkmScopeTable *tab, const TkmGraph *g, const char *name) {
    if (!name || !name[0]) return -1;
    if (tab) {
        for (int i = tab->count - 1; i >= 0; i--) {
            if (!strcmp(tab->entries[i].name, name)) return tab->entries[i].tail_nid;
        }
    }
    for (int i = g->num_nodes - 1; i >= 0; i--) {
        if (g->nodes[i].dead) continue;
        if (!strcmp(g->nodes[i].scope_name, name)) return i;
    }
    return -1;
}

static int parse_chain(TkmGraph *g, const char **p, int cur_in, const char *tag, const char *scope_path, TkmScopeTable *symtab);

static int parse_step(TkmGraph *g, const char **p, int cur_in, const char *tag, const char *scope_path, TkmScopeTable *symtab) {
    skip_ws(p);
    if (**p == '@') {
        (*p)++;
        char ref_name[128];
        read_ident(p, ref_name, sizeof(ref_name));
        int ref_id = lookup_scope_sym(symtab, g, ref_name);
        if (ref_id < 0) {
            fprintf(stderr, "[TKM Parse Error] Unresolved DAG reference '@%s'\n", ref_name);
            exit(1);
        }
        return ref_id;
    }
    if (**p == '{') {
        (*p)++;
        int ends[8], nb = 0;
        while (**p && **p != '}') {
            skip_ws(p); if (**p == '}') break;
            char btag[32] = "br";
            const char *save = *p;
            read_label_ident(p, btag, sizeof(btag));
            skip_ws(p);
            char bscope[128];
            if (**p == ':') {
                (*p)++;
                join_scope(bscope, sizeof(bscope), scope_path, btag);
            } else {
                *p = save;
                snprintf(btag, sizeof(btag), "br%d", nb);
                join_scope(bscope, sizeof(bscope), scope_path, btag);
            }
            if (nb >= 8) {
                fprintf(stderr, "[TKM Parse Error] Too many branches in '{ ... }' block (max 8).\n");
                exit(1);
            }
            ends[nb++] = parse_chain(g, p, cur_in, btag, bscope, symtab);
            if (nb > 0) record_scope_sym(symtab, bscope, ends[nb - 1]);
            skip_ws(p);
            if (**p == ',' || **p == ';') (*p)++;
        }
        if (**p == '}') (*p)++;
        skip_ws(p);
        if ((*p)[0] == '-' && (*p)[1] == '>') *p += 2;
        char mop_s[64];
        read_label_ident(p, mop_s, sizeof(mop_s));
        const TkmOpSpec *mspec = tkm_find_spec_in_graph(g, mop_s, NULL);
        if (!mspec) { fprintf(stderr, "Unknown merge op '%s'\n", mop_s); exit(1); }
        if (mspec->op == OP_USER_FLUID) {
            int eff_in = (mspec->num_params == 0 && mspec->num_inputs == 0) ? 1 : mspec->num_inputs;
            if (eff_in < 2 || eff_in > 3) {
                fprintf(stderr, "[TKM Parse Error] defop '%s' has %d data input(s); merge block '{ ... } -> %s' only supports 2- or 3-input defops.\n",
                        mop_s, eff_in, mop_s);
                exit(1);
            }
            if (nb != eff_in) {
                fprintf(stderr, "[TKM Parse Error] Multi-input defop '%s' expects %d branch(es), got %d.\n",
                        mop_s, eff_in, nb);
                exit(1);
            }
        }
        int nid = new_node(g, mspec, nb > 0 ? ends[0] : -1, nb > 1 ? ends[1] : -1, nb > 2 ? ends[2] : -1, tag, scope_path);
        if (!strcmp(mop_s, "AdaRMSNorm")) g->nodes[nid].adaln_rms = 1;
        parse_args(g, p, &g->nodes[nid]);
        return nid;
    }

    char op_s[64];
    read_label_ident(p, op_s, sizeof(op_s));
    if (!op_s[0]) return cur_in;
    if (!strcmp(op_s, "Identity")) return cur_in;

    const TkmOpSpec *spec = tkm_find_spec_in_graph(g, op_s, NULL);
    if (!spec) {
        fprintf(stderr, "[TKM Error] Unknown operator '%s' (Define via 'defop', register via C API, or add to tkm_registry.c)\n", op_s);
        exit(1);
    }
    if (spec->op == OP_USER_FLUID) {
        int eff_in = (spec->num_params == 0 && spec->num_inputs == 0) ? 1 : spec->num_inputs;
        if (eff_in != 1) {
            fprintf(stderr, "[TKM Parse Error] Operator '%s' expects %d data input(s) and cannot be used as a 1-input chain op.\n",
                    op_s, eff_in);
            exit(1);
        }
    }

    int nid = new_node(g, spec, cur_in, -1, -1, tag, scope_path);
    if (!strcmp(op_s, "PosEmbed1D") || !strcmp(op_s, "PosEmbed")) {
        g->nodes[nid].pos2d_mode = 2;
    } else if (!strcmp(op_s, "CondInput")) {
        g->nodes[nid].is_ext_cond = 1;
    } else if (!strcmp(op_s, "AdaRMSNorm")) {
        g->nodes[nid].adaln_rms = 1;
    }
    parse_args(g, p, &g->nodes[nid]);
    if ((spec->op == OP_CONV || spec->op == OP_CONV1D || spec->op == OP_FC) && !g->nodes[nid].no_bias) {
        int bid = new_node(g, tkm_find_spec_by_op(OP_BIAS), nid, -1, -1, tag, scope_path);
        /* Pair Bias directly with its owning Conv/FC scope so they expose <scope>.weight and <scope>.bias */
        snprintf(g->nodes[bid].scope_name, sizeof(g->nodes[bid].scope_name), "%s", g->nodes[nid].scope_name);
        return bid;
    }
    return nid;
}

static int parse_chain(TkmGraph *g, const char **p, int cur_in, const char *tag, const char *scope_path, TkmScopeTable *symtab) {
    int cur = parse_step(g, p, cur_in, tag, scope_path, symtab);
    while (1) {
        skip_ws(p);
        if ((*p)[0] == '-' && (*p)[1] == '>') {
            *p += 2;
            cur = parse_step(g, p, cur, tag, scope_path, symtab);
        } else break;
    }
    return cur;
}

static int parse_statement_block(TkmGraph *g, const char **p, int cur_tail, int stop_at_brace, const char *parent_scope, TkmScopeTable *symtab) {
    while (**p) {
        skip_ws(p);
        if (!**p) break;
        if (stop_at_brace && **p == '}') {
            (*p)++;
            break;
        }
        if (match_kw(p, "defop")) {
            /* Syntax: defop Name(p0[, p1, ...][, w[=1.0]][, default=1.5]) = <math_expr> [;|\n] */
            skip_ws(p);
            char op_name[64];
            read_label_ident(p, op_name, sizeof(op_name));
            if (isalnum((unsigned char)**p) || **p == '_') {
                fprintf(stderr, "[TKM Error] defop name exceeds 63-character limit.\n");
                exit(1);
            }
            skip_ws(p);
            int has_w = 0;
            float def_fval = 1.0f;
            char pnames_buf[8][16];
            const char *pnames[8];
            int n_pnames = 0;
            if (**p == '(') {
                (*p)++;
                while (**p && **p != ')') {
                    skip_ws(p);
                    char param[32];
                    read_label_ident(p, param, sizeof(param));
                    skip_ws(p);
                    if (!strcmp(param, "w")) {
                        has_w = 1;
                        if (**p == '=') { (*p)++; def_fval = (float)read_num(p); }
                    } else if (!strcmp(param, "default") || !strcmp(param, "fval")) {
                        if (**p == '=') { (*p)++; def_fval = (float)read_num(p); }
                    } else if (param[0]) {
                        if (n_pnames >= 8 || strlen(param) >= 16) {
                            fprintf(stderr, "[TKM Error] Too many or too long parameters in defop '%s'.\n", op_name);
                            exit(1);
                        }
                        snprintf(pnames_buf[n_pnames], sizeof(pnames_buf[n_pnames]), "%s", param);
                        pnames[n_pnames] = pnames_buf[n_pnames];
                        n_pnames++;
                    }
                    skip_ws(p);
                    if (**p == ',') (*p)++;
                    else if (**p != ')') break;
                }
                if (**p == ')') (*p)++;
            }
            skip_ws(p);
            if (**p == '=') (*p)++;
            while (**p == ' ' || **p == '\t') (*p)++;
            const char *estart = *p;
            while (**p && **p != '\n' && **p != '\r' && **p != ';' &&
                   **p != '#' && !((*p)[0] == '/' && (*p)[1] == '/')) {
                (*p)++;
            }
            const char *eend = *p;
            while (eend > estart && (eend[-1] == ' ' || eend[-1] == '\t')) eend--;
            if (**p == ';') (*p)++;
            size_t elen = (size_t)(eend - estart);
            char *expr_buf = (char*)malloc(elen + 1);
            if (!expr_buf) { fprintf(stderr, "[TKM Error] OOM parsing defop '%s'.\n", op_name); exit(1); }
            memcpy(expr_buf, estart, elen);
            expr_buf[elen] = '\0';
            int reg_rc;
            if (n_pnames == 0 && has_w) {
                const char *w_only[1] = { "w" };
                reg_rc = tkm_graph_register_multivar_op(g, op_name, w_only, 1, expr_buf, 1, def_fval,
                                                        "DSL defop (v14 weight-only hook)");
            } else if (n_pnames == 0 || (n_pnames == 1 && !strcmp(pnames[0], "x"))) {
                reg_rc = tkm_graph_register_formula_op(g, op_name, expr_buf, NULL, NULL, has_w, def_fval,
                                                       "DSL defop (graph-scoped static auto-diff)");
            } else {
                reg_rc = tkm_graph_register_multivar_op(g, op_name, pnames, n_pnames, expr_buf, has_w, def_fval,
                                                        "DSL defop (v14 multi-variable static auto-diff)");
            }
            if (reg_rc == -1) {
                fprintf(stderr, "[TKM Error] Failed to compile defop '%s' = %s\n", op_name, expr_buf);
                free(expr_buf);
                exit(1);
            }
            free(expr_buf);
            continue;
        }
        if (match_kw(p, "input")) {
            skip_ws(p); if (**p == ':') (*p)++;
            int is_tok = match_kw(p, "tokens") || match_kw(p, "token");
            int d0 = (int)read_num(p);
            int d1 = 1, d2 = 1;
            skip_ws(p);
            if (**p == 'x' || **p == 'X') {
                (*p)++;
                d1 = (int)read_num(p);
                skip_ws(p);
                if (**p == 'x' || **p == 'X') {
                    (*p)++;
                    d2 = (int)read_num(p);
                }
            } else if (is_tok) {
                /* `input: tokens 256` shorthand -> 1x256x1 */
                d1 = d0; d0 = 1; d2 = 1;
            }
            cur_tail = new_node(g, NULL, -1, -1, -1, "input", "input");
            g->nodes[cur_tail].H = d0;
            g->nodes[cur_tail].W = d1;
            g->nodes[cur_tail].C = d2;
            g->nodes[cur_tail].is_token_input = is_tok;
            record_scope_sym(symtab, "input", cur_tail);
            continue;
        }
        if (match_kw(p, "prng") || match_kw(p, "rng")) {
            skip_ws(p); if (**p == ':') (*p)++;
            char rname[32];
            read_label_ident(p, rname, sizeof(rname));
            g->default_rng = tkm_parse_rng_name(rname);
            continue;
        }
        if (match_kw(p, "optimizer") || match_kw(p, "opt")) {
            skip_ws(p); if (**p == ':') (*p)++;
            parse_optimizer_spec(&g->opt, p);
            continue;
        }
        if (match_kw(p, "dtype") || match_kw(p, "precision")) {
            skip_ws(p); if (**p == ':') (*p)++;
            char dmode[32];
            read_label_ident(p, dmode, sizeof(dmode));
            if (!strcmp(dmode, "bf16") || !strcmp(dmode, "BF16") || !strcmp(dmode, "bfloat16")) {
                g->compute_dtype = TKM_DTYPE_BF16;
            } else if (!strcmp(dmode, "fp16") || !strcmp(dmode, "FP16") || !strcmp(dmode, "half")) {
                g->compute_dtype = TKM_DTYPE_FP16;
            } else {
                fprintf(stderr, "[TKM Parser Warning] Unknown dtype '%s'; defaulting to FP16.\n", dmode);
                g->compute_dtype = TKM_DTYPE_FP16;
            }
            continue;
        }
        if (match_kw(p, "quant")) {
            skip_ws(p); if (**p == ':') (*p)++;
            char qmode[32];
            read_label_ident(p, qmode, sizeof(qmode));
            if (!strcmp(qmode, "w4a16") || !strcmp(qmode, "int4") || !strcmp(qmode, "q4") ||
                !strcmp(qmode, "W4A16") || !strcmp(qmode, "INT4")) {
                g->default_quant = TKM_QUANT_W4A16;
            } else if (!strcmp(qmode, "w8a16") || !strcmp(qmode, "int8") || !strcmp(qmode, "q8") ||
                       !strcmp(qmode, "W8A16") || !strcmp(qmode, "INT8")) {
                g->default_quant = TKM_QUANT_W8A16;
            } else if (!strcmp(qmode, "fp8") || !strcmp(qmode, "fp8_e4m3") || !strcmp(qmode, "e4m3") ||
                       !strcmp(qmode, "FP8") || !strcmp(qmode, "FP8_E4M3") || !strcmp(qmode, "F8_E4M3")) {
                g->default_quant = TKM_QUANT_FP8_E4M3;
            } else if (!strcmp(qmode, "fp8_e5m2") || !strcmp(qmode, "e5m2") ||
                       !strcmp(qmode, "FP8_E5M2") || !strcmp(qmode, "F8_E5M2")) {
                g->default_quant = TKM_QUANT_FP8_E5M2;
            } else if (!strcmp(qmode, "none") || !strcmp(qmode, "NONE") || !strcmp(qmode, "fp16") || !strcmp(qmode, "FP16") || !strcmp(qmode, "bf16") || !strcmp(qmode, "BF16")) {
                g->default_quant = TKM_QUANT_NONE;
            } else {
                fprintf(stderr, "[TKM Parser Warning] Unknown default quant '%s'; defaulting to NONE.\n", qmode);
                g->default_quant = TKM_QUANT_NONE;
            }
            skip_ws(p);
            if (**p == '(') {
                (*p)++;
                while (**p && **p != ')') {
                    skip_ws(p);
                    char key[32];
                    read_label_ident(p, key, sizeof(key));
                    skip_ws(p);
                    if (**p == '=') {
                        (*p)++;
                        float v = read_num(p);
                        if (!strcmp(key, "group") || !strcmp(key, "group_size")) {
                            g->default_quant_group = (int)v;
                        }
                    } else if (isdigit((unsigned char)key[0])) {
                        /* ignore */
                    }
                    skip_ws(p);
                    if (**p == ',') (*p)++;
                    else if (!key[0]) break;
                }
                if (**p == ')') (*p)++;
            }
            continue;
        }
        if (match_kw(p, "lora")) {
            skip_ws(p); if (**p == ':') (*p)++;
            skip_ws(p);
            int in_parens = 0;
            if (isalpha((unsigned char)**p)) {
                const char *save = *p;
                char k0[32];
                read_label_ident(p, k0, sizeof(k0));
                skip_ws(p);
                if (**p == '(') {
                    in_parens = 1;
                    (*p)++;
                } else {
                    *p = save;
                }
            } else if (**p == '(') {
                in_parens = 1;
                (*p)++;
            }
            while (**p) {
                skip_ws(p);
                if (in_parens && **p == ')') { (*p)++; break; }
                const char *save = *p;
                char key[32];
                read_label_ident(p, key, sizeof(key));
                skip_ws(p);
                if (**p == '=') {
                    (*p)++;
                    float v = read_num(p);
                    if (!strcmp(key, "r") || !strcmp(key, "rank")) g->default_lora_r = (int)v;
                    else if (!strcmp(key, "alpha")) g->default_lora_alpha = v;
                    skip_ws(p);
                    if (**p == ',') { (*p)++; continue; }
                    if (in_parens) continue;
                    break;
                } else {
                    *p = save;
                    if (!in_parens && isdigit((unsigned char)**p)) {
                        g->default_lora_r = (int)read_num(p);
                    }
                    break;
                }
            }
            continue;
        }
        if (match_kw(p, "kv_quant") || match_kw(p, "kvquant")) {
            skip_ws(p); if (**p == ':') (*p)++;
            char kvq[32];
            read_label_ident(p, kvq, sizeof(kvq));
            if (!strcmp(kvq, "int8") || !strcmp(kvq, "q8") || !strcmp(kvq, "w8") || !strcmp(kvq, "INT8")) {
                g->default_kv_quant = TKM_KV_INT8;
            } else if (!strcmp(kvq, "int4") || !strcmp(kvq, "q4") || !strcmp(kvq, "w4") || !strcmp(kvq, "INT4")) {
                g->default_kv_quant = TKM_KV_INT4;
            } else {
                g->default_kv_quant = TKM_KV_FP16;
            }
            continue;
        }
        if (match_kw(p, "flow")) {
            skip_ws(p); if (**p == ':') (*p)++;
            continue;
        }

        int explicit_ckpt = 0;
        if (match_kw(p, "checkpoint") || match_kw(p, "grad_checkpoint")) {
            skip_ws(p);
            if (**p == ':') {
                (*p)++;
                char cmode[32];
                read_label_ident(p, cmode, sizeof(cmode));
                if (!strcmp(cmode, "1") || !strcmp(cmode, "true") || !strcmp(cmode, "on") ||
                    !strcmp(cmode, "yes") || !strcmp(cmode, "TRUE") || !strcmp(cmode, "ON")) {
                    g->default_checkpoint = 1;
                } else {
                    g->default_checkpoint = 0;
                }
                continue;
            }
            explicit_ckpt = 1;
        }

        char label[32];
        read_label_ident(p, label, sizeof(label));
        if (!label[0]) break;

        skip_ws(p);
        int repeat_cnt = 1, has_repeat = 0;
        if (**p == 'x' || **p == 'X' || **p == '*') {
            const char *save = *p;
            (*p)++;
            skip_ws(p);
            if (isdigit((unsigned char)**p)) {
                repeat_cnt = (int)read_num(p);
                has_repeat = 1;
            } else {
                *p = save;
            }
        }
        skip_ws(p);
        if (match_kw(p, "checkpoint") || match_kw(p, "grad_checkpoint")) {
            explicit_ckpt = 1;
            skip_ws(p);
        }
        if (**p == ':') (*p)++;
        skip_ws(p);
        if (match_kw(p, "checkpoint") || match_kw(p, "grad_checkpoint")) {
            explicit_ckpt = 1;
            skip_ws(p);
        }

        if (**p == '{' && ((has_repeat && repeat_cnt >= 1) || explicit_ckpt)) {
            (*p)++;
            const char *body_start = *p;
            int total_iters = has_repeat ? repeat_cnt : 1;
            for (int r = 0; r < total_iters; r++) {
                char iter_scope[128], idx_part[48];
                if (has_repeat) {
                    snprintf(idx_part, sizeof(idx_part), "%s.%d", label, r);
                    join_scope(iter_scope, sizeof(iter_scope), parent_scope, idx_part);
                } else {
                    join_scope(iter_scope, sizeof(iter_scope), parent_scope, label);
                }
                int blk_start = g->num_nodes;
                const char *iter_p = body_start;
                cur_tail = parse_statement_block(g, &iter_p, cur_tail, 1, iter_scope, symtab);
                if ((explicit_ckpt || g->default_checkpoint) && g->num_nodes > blk_start) {
                    int cid = ++g->num_ckpt_blocks;
                    for (int k = blk_start; k < g->num_nodes; k++) {
                        if (g->nodes[k].ckpt_id == 0) g->nodes[k].ckpt_id = cid;
                    }
                }
                record_scope_sym(symtab, iter_scope, cur_tail);
                if (r == total_iters - 1) *p = iter_p;
            }
            record_scope_sym(symtab, label, cur_tail);
        } else {
            char child_scope[128];
            join_scope(child_scope, sizeof(child_scope), parent_scope, label);
            cur_tail = parse_chain(g, p, cur_tail, label, child_scope, symtab);
            if (strcmp(label, "flow") != 0) {
                record_scope_sym(symtab, child_scope, cur_tail);
                record_scope_sym(symtab, label, cur_tail);
            }
        }
    }
    return cur_tail;
}

static TkmScopeTable *g_active_symtab = NULL;

static void tkm_cleanup_active_symtab(void) {
    if (g_active_symtab) {
        free(g_active_symtab->entries);
        g_active_symtab->entries = NULL;
        g_active_symtab = NULL;
    }
}

void tkm_parse_dsl(TkmGraph *g, const char *dsl_text, int batch_size) {
    tkm_graph_init(g);
    g->batch_size              = batch_size;
    g->default_rng             = RNG_WANG_XORSHIFT32;
    g->default_quant           = TKM_QUANT_NONE;
    g->default_quant_group     = 128;
    g->default_lora_r          = 0;
    g->default_lora_alpha      = 32.0f;
    g->freeze_base             = 0;
    g->default_checkpoint      = 0;
    g->num_ckpt_blocks         = 0;
    g->opt.type                = OPT_SGD;
    g->opt.momentum            = 0.9f;
    g->opt.beta1               = 0.9f;
    g->opt.beta2               = 0.999f;
    g->opt.eps                 = 1e-8f;
    g->opt.weight_decay        = 1e-4f;
    g->opt.grad_clip           = 0.0f;
    g->opt.init_loss_scale     = 1.0f;
    g->opt.dynamic_loss_scale  = 0;
    g->opt.grad_accum_steps    = 1;
    g->opt.lr_sched            = TKM_LR_NONE;
    g->opt.warmup_steps        = 0;
    g->opt.total_steps         = 0;
    g->opt.min_lr_ratio        = 0.0f;

    TkmScopeTable symtab = { NULL, 0, 0 };
    g_active_symtab = &symtab;
    g_core_trap_cleanup = tkm_cleanup_active_symtab;
    const char *p = dsl_text;
    parse_statement_block(g, &p, -1, 0, "", &symtab);
    g_core_trap_cleanup = NULL;
    g_active_symtab = NULL;
    free(symtab.entries);

    /* Identify terminal head FCs (no downstream compute trunk ops; only logits/unpatchify/loss ops) */
    size_t n_alloc = (size_t)(g->num_nodes > 0 ? g->num_nodes : 1);
    uint8_t *is_term_head = (uint8_t*)calloc(n_alloc, sizeof(uint8_t));
    uint8_t *reach        = (uint8_t*)malloc(n_alloc * sizeof(uint8_t));
    for (int i = 0; i < g->num_nodes; i++) {
        if (g->nodes[i].dead || g->nodes[i].op != OP_FC) continue;
        memset(reach, 0, (size_t)g->num_nodes);
        reach[i] = 1;
        int trunk_consumer = 0;
        for (int j = i + 1; j < g->num_nodes; j++) {
            const TkmNode *cj = &g->nodes[j];
            if (cj->dead) continue;
            if ((cj->in0 >= 0 && reach[cj->in0]) ||
                (cj->in1 >= 0 && reach[cj->in1]) ||
                (cj->in2 >= 0 && reach[cj->in2])) {
                reach[j] = 1;
                if (cj->op == OP_FC || cj->op == OP_CONV || cj->op == OP_CONV1D ||
                    cj->op == OP_GQA_ATTN || cj->op == OP_CROSS_ATTN ||
                    cj->op == OP_MOE_FFN || cj->op == OP_GATED_DELTANET ||
                    cj->op == OP_GROUPNORM || cj->op == OP_ADALN ||
                    cj->op == OP_CONCAT || cj->op == OP_UPSAMPLE2D ||
                    cj->op == OP_ADD || cj->op == OP_MUL || cj->cat == CAT_NORM) {
                    trunk_consumer = 1;
                    break;
                }
            }
        }
        if (!trunk_consumer) is_term_head[i] = 1;
    }
    free(reach);

    for (int i = 0; i < g->num_nodes; i++) {
        TkmNode *nd = &g->nodes[i];
        if (nd->rng_type == RNG_DEFAULT) nd->rng_type = g->default_rng;
        if (nd->dead) continue;
        if (nd->op == OP_FC) {
            int is_tied = (nd->tie_target[0] != '\0' || nd->tie_nid >= 0);
            if (!nd->quant_explicit && !is_tied && !is_term_head[i]) {
                nd->quant_type = g->default_quant;
            }
            if ((nd->quant_type == TKM_QUANT_W4A16 || nd->quant_type == TKM_QUANT_W8A16) && nd->quant_group_size <= 0) {
                nd->quant_group_size = (g->default_quant_group > 0) ? g->default_quant_group : 128;
            }
            if (!nd->lora_explicit && !is_tied && !is_term_head[i]) {
                nd->lora_r = g->default_lora_r;
                if (nd->lora_alpha <= 0.0f) nd->lora_alpha = g->default_lora_alpha;
            } else if (nd->lora_r > 0 && nd->lora_alpha <= 0.0f) {
                nd->lora_alpha = g->default_lora_alpha;
            }
            if (nd->lora_r > 0) g->freeze_base = 1;
        } else if (nd->op == OP_MOE_FFN || nd->op == OP_GATED_DELTANET) {
            if (!nd->quant_explicit) nd->quant_type = g->default_quant;
            if ((nd->quant_type == TKM_QUANT_W4A16 || nd->quant_type == TKM_QUANT_W8A16) && nd->quant_group_size <= 0) {
                nd->quant_group_size = (g->default_quant_group > 0) ? g->default_quant_group : 128;
            }
            if (!nd->lora_explicit) {
                nd->lora_r = g->default_lora_r;
                if (nd->lora_alpha <= 0.0f) nd->lora_alpha = g->default_lora_alpha;
            } else if (nd->lora_r > 0 && nd->lora_alpha <= 0.0f) {
                nd->lora_alpha = g->default_lora_alpha;
            }
            if (nd->lora_r > 0) g->freeze_base = 1;
        }
    }
    free(is_term_head);
}

int tkm_graph_mark_checkpoint_range(TkmGraph *g, int start_nid, int end_nid) {
    if (!g || !g->nodes || g->num_nodes <= 0) return 0;
    if (start_nid < 1) start_nid = 1;
    if (end_nid >= g->num_nodes) end_nid = g->num_nodes - 1;
    if (start_nid > end_nid) return 0;
    int cid = ++g->num_ckpt_blocks;
    for (int i = start_nid; i <= end_nid; i++) {
        g->nodes[i].ckpt_id = cid;
    }
    return cid;
}

void tkm_graph_set_dtype(TkmGraph *g, TkmDType dtype) {
    if (!g) return;
    g->compute_dtype = (dtype == TKM_DTYPE_BF16) ? TKM_DTYPE_BF16 : TKM_DTYPE_FP16;
}

TkmDType tkm_graph_get_dtype(const TkmGraph *g) {
    if (!g) return TKM_DTYPE_FP16;
    return g->compute_dtype;
}

void tkm_graph_set_checkpointing(TkmGraph *g, int enabled) {
    if (!g) return;
    if (!enabled) {
        g->default_checkpoint = 0;
        g->num_ckpt_blocks = 0;
        if (g->nodes) {
            for (int i = 0; i < g->num_nodes; i++) {
                g->nodes[i].ckpt_id = 0;
                g->nodes[i].ckpt_recompute = 0;
                g->nodes[i].recomp_birth = -1;
                g->nodes[i].recomp_death = -1;
            }
        }
        return;
    }
    g->default_checkpoint = 1;
    if (!g->nodes || g->num_ckpt_blocks > 0 || g->num_nodes <= 2) return;

    /* Auto-segment repeated scope prefixes (e.g. "layer.0.", "blocks.1.") on already-parsed graphs */
    char cur_prefix[64] = "";
    int seg_start = -1;
    for (int i = 1; i < g->num_nodes; i++) {
        const char *sc = g->nodes[i].scope_name;
        char pfx[64] = "";
        const char *d1 = strchr(sc, '.');
        if (d1 && isdigit((unsigned char)d1[1])) {
            const char *d2 = strchr(d1 + 1, '.');
            size_t len = d2 ? (size_t)(d2 - sc) : strlen(sc);
            if (len > 0 && len < sizeof(pfx)) {
                memcpy(pfx, sc, len);
                pfx[len] = '\0';
            }
        }
        if (strcmp(pfx, cur_prefix) != 0) {
            if (cur_prefix[0] != '\0' && seg_start >= 1) {
                tkm_graph_mark_checkpoint_range(g, seg_start, i - 1);
            }
            snprintf(cur_prefix, sizeof(cur_prefix), "%s", pfx);
            seg_start = pfx[0] ? i : -1;
        }
    }
    if (cur_prefix[0] != '\0' && seg_start >= 1) {
        tkm_graph_mark_checkpoint_range(g, seg_start, g->num_nodes - 1);
    }
}

static int resolve_tie_target(const TkmGraph *g, int upto_id, const char *target) {
    for (int i = 1; i < upto_id; i++) {
        const TkmNode *cand = &g->nodes[i];
        if (cand->dead || cand->op != OP_EMBEDDING) continue;
        if (!strcmp(cand->scope_name, target)) return i;
        size_t tlen = strlen(target);
        if (strncmp(cand->tag, target, tlen) == 0 && cand->tag[tlen] == '_') return i;
    }
    return -1;
}

void tkm_infer_shapes(TkmGraph *g) {
    for (int i = 0; i < g->num_nodes; i++) {
        TkmNode *n = &g->nodes[i];
        if (n->dead || n->op == OP_INPUT) continue;
        if (n->in0 < 0 || n->in0 >= g->num_nodes) {
            fprintf(stderr, "[TKM Shape Error] Node #%d (%s) has invalid input index in0=%d.\n",
                    i, n->scope_name[0] ? n->scope_name : n->tag, n->in0);
            exit(1);
        }
        TkmNode *in0 = &g->nodes[n->in0];
        n->H = in0->H; n->W = in0->W; n->C = in0->C;
        switch (n->op) {
            case OP_CONV:
                if (n->s <= 0 || n->k <= 0) {
                    fprintf(stderr, "[TKM Shape Error] Conv #%d (%s) requires positive stride (%d) and kernel (%d).\n",
                            i, n->scope_name[0] ? n->scope_name : n->tag, n->s, n->k);
                    exit(1);
                }
                n->H = (in0->H + 2 * n->p + n->pad_b - n->k) / n->s + 1;
                n->W = (in0->W + 2 * n->p + n->pad_r - n->k) / n->s + 1;
                n->C = n->c_out;
                break;
            case OP_CONV1D: {
                int pad_total = n->causal ? ((n->k > 0 ? n->k : 1) - 1) : (2 * n->p);
                n->H = in0->H;
                n->W = (n->s > 0) ? ((in0->W + pad_total - n->k) / n->s + 1) : 0;
                n->C = n->c_out;
                break;
            }
            case OP_EMBEDDING:
                if (n->quant_type == TKM_QUANT_W4A16 || n->quant_type == TKM_QUANT_W8A16) {
                    if (n->quant_group_size <= 0) {
                        n->quant_group_size = (g->default_quant_group > 0) ? g->default_quant_group : 128;
                    }
                    if (n->quant_group_size % 8 != 0 || (n->c_out % n->quant_group_size) != 0 || (n->c_out % 8) != 0) {
                        fprintf(stderr, "[TKM Shape Error] Embedding #%d (%s): W4A16/W8A16 requires group(%d) %% 8 == 0 and dim(%d) %% group == 0.\n",
                                i, n->scope_name[0] ? n->scope_name : n->tag, n->quant_group_size, n->c_out);
                        exit(1);
                    }
                }
                n->C = n->c_out;
                break;
            case OP_MIXPOOL:
            case OP_AVGPOOL:
                if (n->k <= 0) {
                    fprintf(stderr, "[TKM Shape Error] Pool #%d (%s) requires positive kernel (%d).\n",
                            i, n->scope_name[0] ? n->scope_name : n->tag, n->k);
                    exit(1);
                }
                n->H = in0->H / n->k;
                n->W = in0->W / n->k;
                break;
            case OP_POS_EMBED_2D:
                n->H = in0->H;
                n->W = in0->W;
                n->C = in0->C;
                break;
            case OP_TIME_EMBED:
                n->H = 1;
                n->W = 1;
                n->C = n->c_out;
                break;
            case OP_GROUPNORM:
                if (n->norm_groups <= 0) n->norm_groups = 32;
                n->H = in0->H;
                n->W = in0->W;
                n->C = in0->C;
                break;
            case OP_ADALN:
                n->H = in0->H;
                n->W = in0->W;
                n->C = in0->C;
                break;
            case OP_PIXEL_SHUFFLE: {
                int r = (n->k > 0) ? n->k : 2;
                n->k = r;
                n->H = (r > 0) ? (in0->H / r) : 0;
                n->W = (r > 0) ? (in0->W / r) : 0;
                n->C = in0->C * r * r;
                break;
            }
            case OP_PIXEL_UNSHUFFLE: {
                int r = (n->k > 0) ? n->k : 2;
                n->k = r;
                n->H = in0->H * r;
                n->W = in0->W * r;
                n->C = (r > 0) ? (in0->C / (r * r)) : 0;
                break;
            }
            case OP_UPSAMPLE2D: {
                int r = (n->k > 0) ? n->k : 2;
                n->k = r;
                n->H = in0->H * r;
                n->W = in0->W * r;
                n->C = in0->C;
                break;
            }
            case OP_CONCAT: {
                TkmNode *in1 = (n->in1 >= 0) ? &g->nodes[n->in1] : NULL;
                n->H = in0->H;
                n->W = in0->W;
                n->C = in0->C + (in1 ? in1->C : 0);
                break;
            }
            case OP_FLATTEN:
                n->C = in0->H * in0->W * in0->C;
                n->H = 1;
                n->W = 1;
                break;
            case OP_FC:
                if (n->tie_target[0] && n->tie_nid < 0) {
                    n->tie_nid = resolve_tie_target(g, i, n->tie_target);
                }
                if (n->tie_nid >= 0 && n->c_out == 0) {
                    n->c_out = g->nodes[n->tie_nid].vocab_size;
                }
                if (n->tie_nid >= 0) {
                    const TkmNode *emb_t = &g->nodes[n->tie_nid];
                    if (emb_t->quant_type != TKM_QUANT_NONE) {
                        if (!n->quant_explicit) {
                            n->quant_type       = emb_t->quant_type;
                            n->quant_group_size = emb_t->quant_group_size;
                        } else if (n->quant_type != emb_t->quant_type) {
                            fprintf(stderr, "[TKM Shape Error] Node #%d (%s): weight-tied FC quant(%d) must match target Embedding quant(%d).\n",
                                    i, n->scope_name[0] ? n->scope_name : n->tag, (int)n->quant_type, (int)emb_t->quant_type);
                            exit(1);
                        }
                    } else if (n->quant_type != TKM_QUANT_NONE) {
                        fprintf(stderr, "[TKM Shape Error] Node #%d (%s): weight-tied FC cannot quantize against an FP16 Embedding.\n",
                                i, n->scope_name[0] ? n->scope_name : n->tag);
                        exit(1);
                    }
                }
                if (n->tie_nid >= 0 && n->lora_r > 0) {
                    fprintf(stderr, "[TKM Shape Error] Node #%d (%s): weight-tied FC cannot attach LoRA.\n",
                            i, n->scope_name[0] ? n->scope_name : n->tag);
                    exit(1);
                }
                if (n->quant_type == TKM_QUANT_W4A16 || n->quant_type == TKM_QUANT_W8A16) {
                    if (n->quant_group_size <= 0) {
                        n->quant_group_size = (g->default_quant_group > 0) ? g->default_quant_group : 128;
                    }
                    if (!n->quant_explicit &&
                        (n->quant_group_size % 8 != 0 || (in0->C % n->quant_group_size) != 0 || (in0->C % 8) != 0)) {
                        /* Keep small conditioning / projection FCs in FP16 when top-level quant group exceeds in_dim */
                        n->quant_type = TKM_QUANT_NONE;
                    } else if (n->quant_group_size % 8 != 0 || (in0->C % n->quant_group_size) != 0 || (in0->C % 8) != 0) {
                        fprintf(stderr, "[TKM Shape Error] Node #%d (%s): W4A16/W8A16 requires group(%d) %% 8 == 0 and in_dim(%d) %% group == 0.\n",
                                i, n->scope_name[0] ? n->scope_name : n->tag, n->quant_group_size, in0->C);
                        exit(1);
                    }
                }
                n->C = n->c_out;
                break;
            case OP_FC_TWIN_FUSED:
            case OP_FC_QKV_FUSED:
                if (n->quant_type == TKM_QUANT_W4A16 || n->quant_type == TKM_QUANT_W8A16) {
                    if (n->quant_group_size <= 0) {
                        n->quant_group_size = (g->default_quant_group > 0) ? g->default_quant_group : 128;
                    }
                    if (!n->quant_explicit &&
                        (n->quant_group_size % 8 != 0 || (in0->C % n->quant_group_size) != 0 || (in0->C % 8) != 0)) {
                        /* Keep small conditioning / projection FCs in FP16 when top-level quant group exceeds in_dim */
                        n->quant_type = TKM_QUANT_NONE;
                    } else if (n->quant_group_size % 8 != 0 || (in0->C % n->quant_group_size) != 0 || (in0->C % 8) != 0) {
                        fprintf(stderr, "[TKM Shape Error] Node #%d (%s): W4A16/W8A16 requires group(%d) %% 8 == 0 and in_dim(%d) %% group == 0.\n",
                                i, n->scope_name[0] ? n->scope_name : n->tag, n->quant_group_size, in0->C);
                        exit(1);
                    }
                }
                n->C = n->c_out;
                break;
            case OP_QKNORM:
                if (!n->q_c && n->c_out > 0 && n->c_out != in0->C)
                    tkm_core_fatal("[TKM Shape Error] QKNorm node #%d must preserve input C=%d (got %d).\n",
                                   i, in0->C, n->c_out);
                if (n->c_out > 0) n->C = n->c_out;
                break;
            case OP_MUL:
                if (n->c_out > 0) n->C = n->c_out;
                break;
            case OP_USER_FLUID:
                if (n->c_out > 0) n->C = n->c_out;
                if (n->in1 >= 0) {
                    const TkmNode *b1 = &g->nodes[n->in1];
                    if (in0->H != b1->H || in0->W != b1->W || in0->C != b1->C) {
                        fprintf(stderr, "[TKM Shape Error] Multi-input defop node #%d (%s) branch 1 mismatch: [%dx%dx%d] vs [%dx%dx%d]\n",
                                i, n->tag, in0->H, in0->W, in0->C, b1->H, b1->W, b1->C);
                        exit(1);
                    }
                }
                if (n->in2 >= 0) {
                    const TkmNode *b2 = &g->nodes[n->in2];
                    if (in0->H != b2->H || in0->W != b2->W || in0->C != b2->C) {
                        fprintf(stderr, "[TKM Shape Error] Multi-input defop node #%d (%s) branch 2 mismatch: [%dx%dx%d] vs [%dx%dx%d]\n",
                                i, n->tag, in0->H, in0->W, in0->C, b2->H, b2->W, b2->C);
                        exit(1);
                    }
                }
                break;
            case OP_GQA_ATTN:
                n->C = n->q_heads * n->head_dim;
                if (n->head_dim > 0) {
                    int roots[2] = { n->in0, n->in1 };
                    for (int br = 0; br < 2; br++) {
                        int cur = roots[br];
                        for (int hop = 0; hop < 8 && cur > 0; hop++) {
                            TkmNode *un = &g->nodes[cur];
                            if (un->op == OP_FC || un->op == OP_CONV || un->op == OP_CONV1D ||
                                un->op == OP_GQA_ATTN || un->op == OP_CROSS_ATTN ||
                                un->op == OP_GATED_DELTANET || un->op == OP_ADD || un->op == OP_MUL) break;
                            if ((un->op == OP_ROPE || un->op == OP_QKNORM) && un->head_dim == 0) {
                                un->head_dim = n->head_dim;
                            }
                            cur = un->in0;
                        }
                    }
                }
                break;
            case OP_CROSS_ATTN:
                if (n->kv_heads <= 0) n->kv_heads = n->q_heads;
                if (n->ctx_dim <= 0)  n->ctx_dim  = in0->C;
                n->c_out = in0->C;
                n->C     = in0->C;
                break;
            case OP_GATED_DELTANET: {
                if (n->q_heads <= 0 || n->head_dim <= 0 || n->head_dim > 128) {
                    fprintf(stderr, "[TKM Shape Error] GatedDeltaNet node #%d (%s): requires q_heads > 0 and 0 < head_dim <= 128 (got q_heads=%d, head_dim=%d).\n",
                            i, n->scope_name[0] ? n->scope_name : n->tag, n->q_heads, n->head_dim);
                    exit(1);
                }
                int inner = n->q_heads * n->head_dim;
                n->c_out = in0->C;
                n->C     = in0->C;
                if (n->quant_type == TKM_QUANT_W4A16 || n->quant_type == TKM_QUANT_W8A16) {
                    if (n->quant_group_size <= 0) {
                        n->quant_group_size = (g->default_quant_group > 0) ? g->default_quant_group : 128;
                    }
                    if (n->quant_group_size % 8 != 0 ||
                        (in0->C % n->quant_group_size) != 0 || (in0->C % 8) != 0 ||
                        inner <= 0 || (inner % n->quant_group_size) != 0 || (inner % 8) != 0) {
                        fprintf(stderr, "[TKM Shape Error] GatedDeltaNet node #%d (%s): W4A16/W8A16 requires group(%d) %% 8 == 0 and C(%d), heads*d(%d) divisible by group.\n",
                                i, n->scope_name[0] ? n->scope_name : n->tag, n->quant_group_size, in0->C, inner);
                        exit(1);
                    }
                }
                break;
            }
            case OP_MOE_FFN:
                n->c_out = in0->C;
                n->C     = in0->C;
                if (n->quant_type == TKM_QUANT_W4A16 || n->quant_type == TKM_QUANT_W8A16) {
                    if (n->quant_group_size <= 0) {
                        n->quant_group_size = (g->default_quant_group > 0) ? g->default_quant_group : 128;
                    }
                    if (n->quant_group_size % 8 != 0 ||
                        (in0->C % n->quant_group_size) != 0 || (in0->C % 8) != 0 ||
                        (n->moe_interm % n->quant_group_size) != 0 || (n->moe_interm % 8) != 0 ||
                        (n->moe_shared_interm > 0 && ((n->moe_shared_interm % n->quant_group_size) != 0 || (n->moe_shared_interm % 8) != 0))) {
                        fprintf(stderr, "[TKM Shape Error] MoE node #%d (%s): W4A16/W8A16 requires group(%d) %% 8 == 0 and C(%d), interm(%d), shared(%d) divisible by group.\n",
                                i, n->scope_name[0] ? n->scope_name : n->tag, n->quant_group_size, in0->C, n->moe_interm, n->moe_shared_interm);
                        exit(1);
                    }
                }
                break;
            case OP_ADD: {
                TkmNode *in1 = &g->nodes[n->in1];
                int exact_match = (in0->H == in1->H && in0->W == in1->W && in0->C == in1->C);
                int bcast_match = (in1->H == 1 && in1->W == 1 && in0->C == in1->C && (in0->C % 2) == 0);
                if (!exact_match && !bcast_match) {
                    fprintf(stderr, "[TKM Shape Error] Node #%d (%s) branch mismatch: [%dx%dx%d] vs [%dx%dx%d]\n",
                            i, n->tag, in0->H, in0->W, in0->C, in1->H, in1->W, in1->C);
                    exit(1);
                }
                break;
            }
            default: break;
        }
    }
}

static void add_karg(TkmKernelSig *sig, TkmArgKind kind, int nid, int name_slot, const char *ctype, const char *prefix) {
    if (sig->num_args >= TKM_MAX_KARGS) {
        fprintf(stderr, "[TKM Shape Error] Kernel '%s' exceeded TKM_MAX_KARGS (%d).\n", sig->func_name, TKM_MAX_KARGS);
        exit(1);
    }
    TkmKernelArg *a = &sig->args[sig->num_args++];
    a->kind = kind; a->node_id = nid;
    snprintf(a->c_type, sizeof(a->c_type), "%s", ctype);
    if (name_slot >= 0) snprintf(a->c_name, sizeof(a->c_name), "%s_s%d", prefix, name_slot);
    else                snprintf(a->c_name, sizeof(a->c_name), "%s", prefix);
}

static void bind_node_fwd_resources(const TkmGraph *g, TkmKernelSig *fs, const TkmNode *n, int slot) {
    const TkmOpSpec *spec = tkm_find_spec_for_node(g, n);
    if (!spec) return;
    uint32_t f = spec->res_flags;
    if ((f & RES_PARAM_BIAS) && !n->no_bias && (n->op != OP_QKNORM || n->q_c > 0))
        add_karg(fs, KARG_BIAS, n->id, slot, "const float2* __restrict__", "b_vec");
    if ((f & RES_PARAM_WEIGHT) && (n->op != OP_QKNORM || n->q_c == 0 || n->has_qknorm))
        add_karg(fs, KARG_WEIGHT_VEC, n->id, slot, "const float2* __restrict__", "w_vec");
    if (f & RES_PARAM_BETA)   add_karg(fs, KARG_BETA,        n->id,  slot, "const float2* __restrict__", "beta_vec");
    if ((f & RES_SAVE_ISTD) && (n->op != OP_QKNORM || n->q_c == 0 || n->has_qknorm))
        add_karg(fs, KARG_SAVE_ISTD,  n->id,  slot, "float* __restrict__",        "save_istd");
    if ((f & RES_SAVE_XHAT) && (n->op != OP_QKNORM || n->q_c == 0 || n->has_qknorm))
        add_karg(fs, KARG_SAVE_XHAT,  n->id,  slot, "__half2* __restrict__",      "save_xhat");
    if (f & RES_SAVE_MASK)    add_karg(fs, KARG_SAVE_MASK,   n->id,  slot, "uint16_t* __restrict__",     "save_mask");
    if (f & RES_RNG_SEED)     add_karg(fs, KARG_STEP_SEED,   n->id,  slot, "const uint32_t* __restrict__","d_seed");
    if (n->op == OP_ROPE || (n->op == OP_QKNORM && n->has_rope)) {
        add_karg(fs, KARG_POS_OFFSET, n->id,  slot, "const int* __restrict__",    "pos_off");
        if (n->mrope_sections[0] > 0) {
            add_karg(fs, KARG_MROPE_POS, n->id, slot, "const int* __restrict__", "mrope_pos");
        }
    }
    if ((f & RES_BRANCH_IN) && n->in1 >= 0)
        add_karg(fs, KARG_BRANCH_IN,  n->in1, slot, "const __half2* __restrict__", "branch_in");
    if ((f & RES_BRANCH_IN) && n->in2 >= 0)
        add_karg(fs, KARG_BRANCH_IN,  n->in2, slot, "const __half2* __restrict__", "branch2_in");
}

static void bind_node_bwd_resources(const TkmGraph *g, TkmKernelSig *bs, const TkmNode *n, int slot) {
    const TkmOpSpec *spec = tkm_find_spec_for_node(g, n);
    if (!spec) return;
    uint32_t f = spec->res_flags;
    if ((f & RES_BRANCH_IN) && n->in1 >= 0) {
        add_karg(bs, KARG_BRANCH_IN,   n->in1, slot, "const __half2* __restrict__", "branch_in");
        add_karg(bs, KARG_DBRANCH_OUT, n->in1, slot, "__half2* __restrict__",       "dbranch_out");
    }
    if ((f & RES_BRANCH_IN) && n->in2 >= 0) {
        add_karg(bs, KARG_BRANCH_IN,   n->in2, slot, "const __half2* __restrict__", "branch2_in");
        add_karg(bs, KARG_DBRANCH_OUT, n->in2, slot, "__half2* __restrict__",       "dbranch2_out");
    }
    if (f & RES_SAVE_MASK)    add_karg(bs, KARG_SAVE_MASK,   n->id,  slot, "const uint16_t* __restrict__", "save_mask");
    if ((f & RES_SAVE_XHAT) && (n->op != OP_QKNORM || n->q_c == 0 || n->has_qknorm))
        add_karg(bs, KARG_SAVE_XHAT,   n->id,  slot, "const __half2* __restrict__",  "save_xhat");
    if ((f & RES_SAVE_ISTD) && (n->op != OP_QKNORM || n->q_c == 0 || n->has_qknorm))
        add_karg(bs, KARG_SAVE_ISTD,   n->id,  slot, "const float* __restrict__",    "save_istd");
    if ((f & RES_PARAM_WEIGHT) && (n->op != OP_QKNORM || n->q_c == 0 || n->has_qknorm)) {
        add_karg(bs, KARG_WEIGHT_VEC,  n->id, slot, "const float2* __restrict__", "w_vec");
        add_karg(bs, KARG_DWEIGHT_VEC, n->id, slot, "float* __restrict__",        "dw_vec");
    }
    if (f & RES_PARAM_BETA) {
        add_karg(bs, KARG_BETA,  n->id, slot, "const float2* __restrict__", "beta_vec");
        add_karg(bs, KARG_DBETA, n->id, slot, "float* __restrict__",        "dbeta_vec");
    }
    if ((f & RES_PARAM_BIAS) && !n->no_bias && (n->op != OP_QKNORM || n->q_c > 0)) {
        add_karg(bs, KARG_BIAS,  n->id, slot, "const float2* __restrict__", "b_vec");
        add_karg(bs, KARG_DBIAS, n->id, slot, "float* __restrict__",        "db_vec");
    }
    if (n->op == OP_ROPE || (n->op == OP_QKNORM && n->has_rope)) {
        add_karg(bs, KARG_POS_OFFSET,  n->id, slot, "const int* __restrict__",    "pos_off");
        if (n->mrope_sections[0] > 0) {
            add_karg(bs, KARG_MROPE_POS, n->id, slot, "const int* __restrict__", "mrope_pos");
        }
    }
}

/* Internal launch arithmetic. Zero denotes an invalid or unrepresentable
   row count. Check before computing the signed product. */
int tkm_checked_plasma_rows(int batch, int height, int width) {
    if (batch <= 0 || height <= 0 || width <= 0 || batch > INT_MAX / height / width)
        return 0;
    return batch * height * width;
}

void tkm_compute_plasma_group_launch_dims(const TkmGraph *g, const PlasmaGroup *pg,
                                          int rows, int *out_fwd_grid_x,
                                          int *out_bwd_grid_x, int *out_block_x) {
    int fg = 1, bg = 1, bx = 256;
    if (pg->is_coord_group) {
        fg = bg = g->batch_size;
        bx = 256;
    } else {
        int C2 = pg->C / 2;
        int subwarp_mode = (!pg->is_qkv_prep && C2 > 0 && C2 <= 32 && (256 % C2 == 0));
        int cta_norm_mode = (!pg->is_qkv_prep && !subwarp_mode && pg->has_norm);
        if (cta_norm_mode) {
            int is_standalone_norm_vec4 = (pg->count == 1 && !pg->is_twin_epilogue &&
                                           pg->C >= 128 && (pg->C % 8) == 0 &&
                                           g->nodes[pg->node_ids[0]].cat == CAT_NORM);
            if (is_standalone_norm_vec4 && pg->C <= 512) {
                /* Warp-per-row vec4 path: 8 warps = 8 rows per 256-thread CTA, zero inner __syncthreads(). */
                int g_rows = rows / 8 + (rows % 8 != 0);
                fg = g_rows;
                bg = (g_rows > 512) ? 512 : g_rows;
                bx = 256;
            } else if (is_standalone_norm_vec4) {
                /* Large-C vec4 path: adaptive 128-thread (512<C<=1024) or 256-thread CTA per row. */
                bx = ((pg->C / 8) <= 128) ? 128 : 256;
                fg = rows;
                bg = (rows > 512) ? 512 : rows;
            } else {
                fg = rows;
                bg = (rows > 512) ? 512 : rows;
                bx = 256;
            }
        } else {
            int rows_per_blk = subwarp_mode ? (256 / C2) : TKM_ROWS_PER_CTA;
            fg = rows / rows_per_blk + (rows % rows_per_blk != 0);
            bg = fg;
            if (subwarp_mode && bg > 256)
                bg = 256;
            bx = 256;
        }
    }
    if (out_fwd_grid_x) *out_fwd_grid_x = fg;
    if (out_bwd_grid_x) *out_bwd_grid_x = bg;
    if (out_block_x)    *out_block_x    = bx;
}

static void build_group_abi(const TkmGraph *g, PlasmaGroup *pg) {
    TkmKernelSig *fs = &pg->fwd_sig, *bs = &pg->bwd_sig;
    memset(fs, 0, sizeof(*fs)); memset(bs, 0, sizeof(*bs));
    pg->dup_of_group = -1;
    pg->is_vec4_pointwise = 0;
    snprintf(fs->func_name, sizeof(fs->func_name), "tkm_plasma_fwd_g%d", pg->id);
    snprintf(bs->func_name, sizeof(bs->func_name), "tkm_plasma_bwd_g%d", pg->id);

    if (pg->is_coord_group) {
        int bx = 256;
        tkm_compute_plasma_group_launch_dims(g, pg, g->batch_size, &fs->grid_x, &bs->grid_x, &bx);
        fs->block_x = bs->block_x = bx;
        add_karg(fs, KARG_IN_MAIN,   pg->anchor_id,   -1, "const __half* __restrict__",   "in_img");
        add_karg(fs, KARG_OUT_MAIN,  pg->out_node_id, -1, "__half* __restrict__",         "out_img");
        add_karg(fs, KARG_STEP_SEED, pg->out_node_id, -1, "const uint32_t* __restrict__", "d_seed");

        add_karg(bs, KARG_DOUT_MAIN, pg->out_node_id, -1, "const __half* __restrict__",   "dout_img");
        add_karg(bs, KARG_DIN_MAIN,  pg->anchor_id,   -1, "__half* __restrict__",         "din_img");
        return;
    }

    if (pg->C % 2 != 0) {
        fprintf(stderr, "[TKM Shape Error] PlasmaGroup #%d has odd channel count %d; CUDA half2 kernels require an even channel count.\n",
                pg->id, pg->C);
        exit(1);
    }

    int rows = tkm_checked_plasma_rows(g->batch_size, pg->H, pg->W);
    if (!rows) {
        fprintf(stderr, "[TKM Error] Invalid PlasmaGroup row count (%d x %d x %d)\n",
                g->batch_size, pg->H, pg->W);
        exit(1);
    }
    int C2 = pg->C / 2;
    int subwarp_mode = (!pg->is_qkv_prep && C2 > 0 && C2 <= 32 && (256 % C2 == 0));

    /* Check eligibility for 128-bit uint4 (4 x __half2 = 8 x FP16/BF16) vectorized pointwise path.
     * Preconditions guaranteed by Tokamak's memory planner & IR:
     *   1. Anchor input and group output are dense, contiguous [rows, C] buffers with row stride == C
     *      (no strided/offset tensor views exist in PlasmaGroup ABI; verify anchor->C == pg->C and out->C == pg->C).
     *   2. C >= 8 and C % 8 == 0 (each row is a multiple of 16 bytes = sizeof(uint4)).
     *   3. All arena slots are 256-byte aligned (tkm_plan_memory_ex), ensuring 16-byte uint4 alignment. */
    if (!pg->is_qkv_prep && !pg->is_twin_epilogue && !pg->has_norm && !subwarp_mode &&
        pg->C >= 8 && (pg->C % 8) == 0) {
        const TkmNode *anc_n = (pg->anchor_id >= 0 && pg->anchor_id < g->num_nodes) ? &g->nodes[pg->anchor_id] : NULL;
        const TkmNode *out_n = (pg->out_node_id >= 0 && pg->out_node_id < g->num_nodes) ? &g->nodes[pg->out_node_id] : NULL;
        int vec4_ok = (anc_n && out_n && anc_n->C == pg->C && out_n->C == pg->C &&
                       anc_n->H == pg->H && anc_n->W == pg->W &&
                       out_n->H == pg->H && out_n->W == pg->W) ? 1 : 0;
        for (int i = 0; vec4_ok && i < pg->count; i++) {
            const TkmNode *cn = &g->nodes[pg->node_ids[i]];
            const TkmOpSpec *sp = tkm_find_spec_for_node(g, cn);
            if (cn->op == OP_ROPE || (sp && (sp->res_flags & (RES_RNG_SEED | RES_SAVE_MASK | RES_BRANCH_IN)))) {
                vec4_ok = 0;
                break;
            }
        }
        pg->is_vec4_pointwise = vec4_ok;
    }

    {
        int bx = 256;
        tkm_compute_plasma_group_launch_dims(g, pg, rows, &fs->grid_x, &bs->grid_x, &bx);
        fs->block_x = bs->block_x = bx;
    }

    add_karg(fs, KARG_IN_MAIN,   pg->anchor_id,   -1, "const __half2* __restrict__", "in_0");
    add_karg(fs, KARG_OUT_MAIN,  pg->out_node_id, -1, "__half2* __restrict__",       "out_0");

    add_karg(bs, KARG_DOUT_MAIN, pg->out_node_id, -1, "const __half2* __restrict__", "dout_0");
    add_karg(bs, KARG_IN_MAIN,   pg->anchor_id,   -1, "const __half2* __restrict__", "replay_in_0");
    add_karg(bs, KARG_DIN_MAIN,  pg->anchor_id,   -1, "__half2* __restrict__",       "din_0");

    if (pg->is_twin_epilogue) {
        const TkmNode *mul_n = &g->nodes[pg->node_ids[0]];
        for (int i = 0; i < mul_n->left_len; i++)  bind_node_fwd_resources(g, fs, &g->nodes[mul_n->left_nodes[i]],  100 + i);
        for (int i = 0; i < mul_n->right_len; i++) bind_node_fwd_resources(g, fs, &g->nodes[mul_n->right_nodes[i]], 200 + i);
        for (int i = 0; i < mul_n->left_len; i++)  bind_node_bwd_resources(g, bs, &g->nodes[mul_n->left_nodes[i]],  100 + i);
        for (int i = 0; i < mul_n->right_len; i++) bind_node_bwd_resources(g, bs, &g->nodes[mul_n->right_nodes[i]], 200 + i);
    }
    for (int i = 0; i < pg->count; i++) bind_node_fwd_resources(g, fs, &g->nodes[pg->node_ids[i]], i);
    for (int i = pg->count - 1; i >= 0; i--) bind_node_bwd_resources(g, bs, &g->nodes[pg->node_ids[i]], i);
}

/* MAINTENANCE GUARD: Keep in sync with TkmNode fields in include/tkm.h!
 * Every TkmNode field that influences PlasmaGroup CUDA codegen MUST be compared here;
 * if you add a new codegen-affecting field to TkmNode, update this function accordingly. */
static int tkm_nodes_struct_equal(const TkmGraph *g, const TkmNode *a, const TkmNode *b) {
    if (a->op != b->op || a->spec_id != b->spec_id) return 0;
    if (a->no_bias != b->no_bias || a->head_dim != b->head_dim) return 0;
    if (a->q_c != b->q_c || a->k_c != b->k_c || a->v_c != b->v_c) return 0;
    if (a->has_qknorm != b->has_qknorm || a->has_rope != b->has_rope) return 0;
    if (a->pos2d_mode != b->pos2d_mode || a->rope_2d != b->rope_2d) return 0;
    if ((a->in1 >= 0) != (b->in1 >= 0)) return 0;
    if ((a->in2 >= 0) != (b->in2 >= 0)) return 0;
    if (a->attn_score_spec_id != b->attn_score_spec_id ||
        a->attn_mask_spec_id  != b->attn_mask_spec_id ||
        a->attn_norm_spec_id  != b->attn_norm_spec_id ||
        a->ssm_decay_spec_id  != b->ssm_decay_spec_id ||
        a->ssm_beta_spec_id   != b->ssm_beta_spec_id ||
        a->ssm_state_spec_id  != b->ssm_state_spec_id) return 0;
    if (memcmp(&a->fval, &b->fval, sizeof(float)) != 0) return 0;
    if (memcmp(&a->fval2, &b->fval2, sizeof(float)) != 0) return 0;
    if (memcmp(&a->rope_theta, &b->rope_theta, sizeof(float)) != 0) return 0;
    if (memcmp(&a->rope_scale, &b->rope_scale, sizeof(float)) != 0) return 0;
    if (memcmp(&a->rope_low_freq_factor, &b->rope_low_freq_factor, sizeof(float)) != 0) return 0;
    if (memcmp(&a->rope_high_freq_factor, &b->rope_high_freq_factor, sizeof(float)) != 0) return 0;
    if (memcmp(&a->rope_original_context_length, &b->rope_original_context_length, sizeof(float)) != 0) return 0;
    if (memcmp(a->mrope_sections, b->mrope_sections, sizeof(a->mrope_sections)) != 0) return 0;
    const TkmOpSpec *sp = tkm_find_spec_for_node(g, a);
    if (sp && (sp->res_flags & RES_RNG_SEED)) return 0;
    return 1;
}

static int tkm_groups_struct_equal(const TkmGraph *g, const PlasmaGroup *a, const PlasmaGroup *b) {
    if (a->is_coord_group || b->is_coord_group) return 0;
    if (a->H != b->H || a->W != b->W || a->C != b->C) return 0;
    if (a->count != b->count || a->has_norm != b->has_norm) return 0;
    if (a->is_twin_epilogue != b->is_twin_epilogue || a->is_qkv_prep != b->is_qkv_prep) return 0;
    if (a->is_vec4_pointwise != b->is_vec4_pointwise) return 0;
    if (a->fwd_sig.num_args != b->fwd_sig.num_args || a->bwd_sig.num_args != b->bwd_sig.num_args) return 0;
    for (int i = 0; i < a->fwd_sig.num_args; i++) {
        if (a->fwd_sig.args[i].kind != b->fwd_sig.args[i].kind ||
            strcmp(a->fwd_sig.args[i].c_name, b->fwd_sig.args[i].c_name) != 0) return 0;
    }
    for (int i = 0; i < a->bwd_sig.num_args; i++) {
        if (a->bwd_sig.args[i].kind != b->bwd_sig.args[i].kind ||
            strcmp(a->bwd_sig.args[i].c_name, b->bwd_sig.args[i].c_name) != 0) return 0;
    }
    if (a->is_twin_epilogue) {
        const TkmNode *ma = &g->nodes[a->node_ids[0]];
        const TkmNode *mb = &g->nodes[b->node_ids[0]];
        if (ma->left_len != mb->left_len || ma->right_len != mb->right_len) return 0;
        for (int i = 0; i < ma->left_len; i++) {
            if (!tkm_nodes_struct_equal(g, &g->nodes[ma->left_nodes[i]], &g->nodes[mb->left_nodes[i]])) return 0;
        }
        for (int i = 0; i < ma->right_len; i++) {
            if (!tkm_nodes_struct_equal(g, &g->nodes[ma->right_nodes[i]], &g->nodes[mb->right_nodes[i]])) return 0;
        }
    }
    for (int i = 0; i < a->count; i++) {
        if (!tkm_nodes_struct_equal(g, &g->nodes[a->node_ids[i]], &g->nodes[b->node_ids[i]])) return 0;
    }
    return 1;
}

static void tkm_dedup_plasma_groups(TkmGraph *g) {
    for (int i = 0; i < g->num_groups; i++) {
        PlasmaGroup *pg = &g->groups[i];
        pg->dup_of_group = -1;
        for (int j = 0; j < i; j++) {
            if (g->groups[j].dup_of_group >= 0) continue;
            if (tkm_groups_struct_equal(g, &g->groups[j], pg)) {
                pg->dup_of_group = j;
                snprintf(pg->fwd_sig.func_name, sizeof(pg->fwd_sig.func_name), "%s", g->groups[j].fwd_sig.func_name);
                snprintf(pg->bwd_sig.func_name, sizeof(pg->bwd_sig.func_name), "%s", g->groups[j].bwd_sig.func_name);
                break;
            }
        }
    }
}

void tkm_rebuild_all_group_abis(TkmGraph *g) {
    if (!g) return;
    for (int gid = 0; gid < g->num_groups; gid++) {
        build_group_abi(g, &g->groups[gid]);
    }
    tkm_dedup_plasma_groups(g);
}

static void count_live_users(TkmGraph *g) {
    for (int i = 0; i < g->num_nodes; i++) g->nodes[i].users = 0;
    for (int i = 0; i < g->num_nodes; i++) {
        if (g->nodes[i].dead) continue;
        if (g->nodes[i].in0 >= 0) g->nodes[g->nodes[i].in0].users++;
        if (g->nodes[i].in1 >= 0) g->nodes[g->nodes[i].in1].users++;
        if (g->nodes[i].in2 >= 0) g->nodes[g->nodes[i].in2].users++;
    }
}

void tkm_optimize_and_bind_ex(TkmGraph *g, int enable_peephole, int enable_vertical_fusion) {
    int num_rules = 0;
    const TkmFusionRule *rules = tkm_get_fusion_rules(&num_rules);

    tkm_infer_shapes(g);

    for (int i = 0; i < g->num_nodes; i++) {
        TkmNode *n = &g->nodes[i];
        if (!n->dead && n->op == OP_EMBEDDING) {
            if (n->vocab_size <= 0 || n->c_out <= 0 || (n->c_out % 2 != 0) ||
                n->in0 != 0 || g->nodes[0].C != 1) {
                fprintf(stderr,
                        "[TKM Shape Error] Embedding node #%d (%s) requires vocab>0, even dim>0, and 1-channel token Input.\n",
                        i, n->tag);
                exit(1);
            }
        }
        if (!n->dead && n->op == OP_FC && n->tie_target[0]) {
            if (n->tie_nid < 0 || g->nodes[n->tie_nid].op != OP_EMBEDDING ||
                n->C != g->nodes[n->tie_nid].vocab_size ||
                g->nodes[n->in0].C != g->nodes[n->tie_nid].C) {
                fprintf(stderr,
                        "[TKM Shape Error] Tied FC node #%d (%s) target '%s' invalid or dimension mismatch (expected in=%d, out=%d).\n",
                        i, n->tag, n->tie_target,
                        n->tie_nid >= 0 ? g->nodes[n->tie_nid].C : -1,
                        n->tie_nid >= 0 ? g->nodes[n->tie_nid].vocab_size : -1);
                exit(1);
            }
        }
        if (!n->dead && n->op == OP_QKNORM && n->q_c == 0) {
            int hd = n->head_dim == 0 ? 64 : n->head_dim;
            if (hd < 2 || hd % 2 || n->C <= 0 || n->C % hd || !isfinite(n->fval) || n->fval <= 0.0f) {
                fprintf(stderr, "[TKM Shape Error] QKNorm node #%d requires even head_dim dividing C and finite positive eps (C=%d, d=%d, eps=%g).\n",
                        i, n->C, hd, n->fval);
                exit(1);
            }
        }
        if (!n->dead && n->op == OP_GQA_ATTN) {
            int wmma_hd = (n->head_dim == 64 || n->head_dim == 80 || n->head_dim == 96 || n->head_dim == 128);
            int spatial_hd = (!n->causal && n->window_2d == 0 && n->sliding_window == 0 &&
                              n->head_dim >= 8 && n->head_dim <= 512 && (n->head_dim % 2) == 0);
            if ((!wmma_hd && !spatial_hd) ||
                n->q_heads <= 0 || n->kv_heads <= 0 ||
                n->q_heads % n->kv_heads != 0 ||
                n->q_heads * n->head_dim != g->nodes[n->in0].C ||
                n->kv_heads * n->head_dim != g->nodes[n->in1].C ||
                n->kv_heads * n->head_dim != g->nodes[n->in2].C) {
                fprintf(stderr,
                        "[TKM Shape Error] GQA node #%d (%s) requires head_dim in {64,80,96,128} (or even 8..512 for non-causal spatial GQA), divisible query/KV heads, and Q/K/V widths matching the configured heads.\n",
                        i, n->tag);
                exit(1);
            }
            if (n->window_2d < 0 || (n->window_2d > 0 && (n->causal || n->H <= 1 || n->W <= 1))) {
                fprintf(stderr,
                        "[TKM Shape Error] GQA node #%d (%s) window_2d (%d) requires non-causal 2D spatial layout (H=%d, W=%d).\n",
                        i, n->tag, n->window_2d, n->H, n->W);
                exit(1);
            }
            if ((TKM_HAS_HOOK(n->attn_score_spec_id) ||
                 TKM_HAS_HOOK(n->attn_mask_spec_id) ||
                 TKM_HAS_HOOK(n->attn_norm_spec_id)) &&
                n->head_dim > 256) {
                fprintf(stderr,
                        "[TKM Shape Error] Hooked GQA node #%d (%s) requires head_dim <= 256 (got %d; JIT Attention static shared memory limit).\n",
                        i, n->tag, n->head_dim);
                exit(1);
            }
        }
        if (!n->dead && n->op == OP_MOE_FFN) {
            if (n->moe_experts < 2 || n->moe_experts > 256 ||
                n->moe_top_k < 1 || n->moe_top_k > n->moe_experts || n->moe_top_k > 16 ||
                n->moe_interm < 2 || (n->moe_interm % 2) != 0 ||
                n->moe_shared_interm < 0 || (n->moe_shared_interm > 0 && (n->moe_shared_interm < 2 || (n->moe_shared_interm % 2) != 0)) ||
                n->C < 2 || (n->C % 2) != 0) {
                fprintf(stderr,
                        "[TKM Shape Error] MoE node #%d (%s) requires 2<=experts<=256, 1<=top_k<=min(experts,16), and even C/interm/shared>=2 (got E=%d, k=%d, interm=%d, shared=%d, C=%d).\n",
                        i, n->tag, n->moe_experts, n->moe_top_k, n->moe_interm, n->moe_shared_interm, n->C);
                exit(1);
            }
        }
        if (!n->dead && n->op == OP_CONV1D) {
            const TkmNode *in0 = &g->nodes[n->in0];
            if (in0->H != 1 || n->k <= 0 || n->s <= 0 || n->p < 0 ||
                n->conv_groups < 1 || in0->C <= 0 || n->C <= 0 || (n->C % 2) != 0 ||
                (in0->C % n->conv_groups) != 0 || (n->C % n->conv_groups) != 0 ||
                n->W <= 0 || (n->causal && (n->p != 0 || n->s != 1))) {
                fprintf(stderr,
                        "[TKM Shape Error] Conv1D node #%d (%s) requires H=1, k>0, s>0, p>=0, divisible groups, even C_out, and (for causal=true) s=1,p=0.\n",
                        i, n->tag);
                exit(1);
            }
        }
        if (!n->dead && n->op == OP_CROSS_ATTN) {
            if (n->head_dim < 8 || n->head_dim > 512 || (n->head_dim % 2) != 0 ||
                n->q_heads <= 0 || n->kv_heads <= 0 || (n->q_heads % n->kv_heads) != 0 ||
                n->ctx_dim < 2 || (n->ctx_dim % 2) != 0 ||
                n->C < 2 || (n->C % 2) != 0 || n->H < 1 || n->W < 1) {
                fprintf(stderr,
                        "[TKM Shape Error] CrossGQA node #%d (%s) requires H>=1, W>=1, even 8<=head_dim<=512, divisible q/kv heads, and even C/ctx_dim>=2.\n",
                        i, n->tag);
                exit(1);
            }
        }
        if (!n->dead && n->op == OP_TIME_EMBED) {
            /* Default max_period=10000.0f when constructed programmatically without explicit fval */
            if (!n->is_ext_cond && !n->fval_explicit && n->fval == 0.0f) n->fval = 10000.0f;
            if (n->c_out < 2 || (n->c_out % 2) != 0 || (!n->is_ext_cond && !(n->fval > 0.0f))) {
                fprintf(stderr,
                        "[TKM Shape Error] TimeEmbed node #%d (%s) requires even dim>=2 and max_period>0 (got dim=%d, period=%g).\n",
                        i, n->tag, n->c_out, n->fval);
                exit(1);
            }
        }
        if (!n->dead && n->op == OP_GROUPNORM) {
            if (!n->fval_explicit && n->fval == 0.0f) n->fval = 1e-5f;
            if (n->C < 2 || (n->C % 2) != 0 || n->norm_groups < 1 || (n->C % n->norm_groups) != 0 || !(n->fval > 0.0f)) {
                fprintf(stderr,
                        "[TKM Shape Error] GroupNorm node #%d (%s) requires even C>=2 divisible by groups>0 and eps>0 (got C=%d, groups=%d, eps=%g).\n",
                        i, n->tag, n->C, n->norm_groups, n->fval);
                exit(1);
            }
        }
        if (!n->dead && n->op == OP_ADALN) {
            if (!n->fval_explicit && n->fval == 0.0f) n->fval = 1e-6f;
            const TkmNode *in0 = &g->nodes[n->in0];
            const TkmNode *in1 = (n->in1 >= 0) ? &g->nodes[n->in1] : NULL;
            if (!in1 || in0->C < 2 || (in0->C % 2) != 0 ||
                in1->H != 1 || in1->W != 1 || in1->C != 2 * in0->C || !(n->fval > 0.0f)) {
                fprintf(stderr,
                        "[TKM Shape Error] AdaLN node #%d (%s) requires [H,W,C] main input (even C>=2), [1,1,2*C] modulation branch, and eps>0.\n",
                        i, n->tag);
                exit(1);
            }
        }
        if (!n->dead && n->op == OP_UPSAMPLE2D) {
            const TkmNode *in0 = &g->nodes[n->in0];
            if (n->k < 1 || in0->H < 1 || in0->W < 1 || in0->C < 2 || (in0->C % 2) != 0) {
                fprintf(stderr,
                        "[TKM Shape Error] Upsample2D node #%d (%s) requires scale>=1, positive H/W, and even C>=2.\n",
                        i, n->tag);
                exit(1);
            }
        }
        if (!n->dead && n->op == OP_PIXEL_UNSHUFFLE) {
            const TkmNode *in0 = &g->nodes[n->in0];
            if (n->k < 1 || in0->H < 1 || in0->W < 1 || in0->C < n->k * n->k ||
                (in0->C % (n->k * n->k)) != 0 || (in0->C % 2) != 0 || n->C < 1) {
                fprintf(stderr,
                        "[TKM Shape Error] Unpatchify node #%d (%s) requires scale>=1, even in_C (%d) divisible by scale^2 (%d).\n",
                        i, n->tag, in0->C, n->k * n->k);
                exit(1);
            }
        }
        if (!n->dead && n->op == OP_CONCAT) {
            const TkmNode *in0 = &g->nodes[n->in0];
            const TkmNode *in1 = (n->in1 >= 0) ? &g->nodes[n->in1] : NULL;
            if (!in1 || in0->H != in1->H || in0->W != in1->W ||
                in0->C < 2 || (in0->C % 2) != 0 || in1->C < 2 || (in1->C % 2) != 0) {
                fprintf(stderr,
                        "[TKM Shape Error] Concat node #%d (%s) requires matching spatial HxW and even C>=2 on both branches.\n",
                        i, n->tag);
                exit(1);
            }
        }
        if (!n->dead && n->op == OP_GATED_DELTANET) {
            if (n->q_heads < 1 || n->head_dim < 4 || (n->head_dim % 2) != 0 || n->head_dim > 128 ||
                n->C < 2 || (n->C % 2) != 0 || n->H != 1) {
                fprintf(stderr,
                        "[TKM Shape Error] GatedDeltaNet node #%d (%s) requires H=1, heads>=1, even 4<=d<=128, and even C>=2 (got heads=%d, d=%d, C=%d).\n",
                        i, n->tag, n->q_heads, n->head_dim, n->C);
                exit(1);
            }
        }
        if (!n->dead && n->op == OP_ROPE &&
            (!(n->rope_theta > 0.0f) || !(n->rope_scale >= 1.0f) ||
             !(n->rope_low_freq_factor > 0.0f) ||
             !(n->rope_high_freq_factor > n->rope_low_freq_factor) ||
             !(n->rope_original_context_length > 0.0f))) {
            fprintf(stderr,
                    "[TKM Shape Error] RoPE node #%d (%s) requires theta>0, scale>=1, 0<low_freq_factor<high_freq_factor, and original_context_length>0.\n",
                    i, n->tag);
            exit(1);
        }
        if (!n->dead && n->op == OP_ROPE &&
            ((n->mrope_sections[0] | n->mrope_sections[1] | n->mrope_sections[2]) != 0)) {
            int eff_hd = n->head_dim > 0 ? n->head_dim : (n->C <= 128 ? n->C : 64);
            int sum_sec = n->mrope_sections[0] + n->mrope_sections[1] + n->mrope_sections[2];
            if (eff_hd <= 0 || (eff_hd % 2) != 0 ||
                n->mrope_sections[0] <= 0 || n->mrope_sections[1] <= 0 || n->mrope_sections[2] <= 0 ||
                sum_sec != eff_hd / 2) {
                fprintf(stderr,
                        "[TKM Shape Error] M-RoPE node #%d (%s) requires positive mrope_t/mrope_h/mrope_w summing to head_dim/2 (expected %d, got %d).\n",
                        i, n->tag, eff_hd / 2, sum_sec);
                exit(1);
            }
        }
        if (!n->dead && n->op == OP_ROPE && n->rope_2d) {
            int eff_hd = n->head_dim > 0 ? n->head_dim : (n->C <= 128 ? n->C : 64);
            if (eff_hd <= 0 || (eff_hd % 4) != 0 || n->H <= 1 || n->W <= 1 ||
                ((n->mrope_sections[0] | n->mrope_sections[1] | n->mrope_sections[2]) != 0)) {
                fprintf(stderr,
                        "[TKM Shape Error] 2D RoPE node #%d (%s) requires head_dim %% 4 == 0, H>1, W>1, and no M-RoPE sections (got hd=%d, %dx%d).\n",
                        i, n->tag, eff_hd, n->H, n->W);
                exit(1);
            }
        }
        if (!n->dead && n->op == OP_POS_EMBED_2D) {
            if (n->k <= 0 || n->H <= 0 || n->W <= 0 || n->C <= 0 || (n->C % 2 != 0)) {
                fprintf(stderr,
                        "[TKM Shape Error] PosEmbed2D node #%d (%s) requires grid>0, positive H/W, and even C>0 (got %dx%dx%d, grid=%d).\n",
                        i, n->tag, n->H, n->W, n->C, n->k);
                exit(1);
            }
        }
        if (!n->dead && n->op == OP_PIXEL_SHUFFLE) {
            const TkmNode *in0 = &g->nodes[n->in0];
            if (n->k < 1 || in0->H < n->k || in0->W < n->k ||
                (in0->H % n->k) != 0 || (in0->W % n->k) != 0 ||
                in0->C <= 0 || (in0->C % 2 != 0)) {
                fprintf(stderr,
                        "[TKM Shape Error] PixelShuffle node #%d (%s) requires divisible H/W (%dx%d by scale=%d) and even in_C (%d).\n",
                        i, n->tag, in0->H, in0->W, n->k, in0->C);
                exit(1);
            }
        }
        if (!n->dead && n->op == OP_MIXPOOL && n->C % 2 != 0) {
            fprintf(stderr, "[TKM Shape Error] MixPool node #%d (%s) has odd channel count %d; CUDA half2 kernels require an even channel count.\n",
                    i, n->tag, n->C);
            exit(1);
        }
        if (!n->dead && n->op == OP_AVGPOOL && n->C % 2 != 0) {
            fprintf(stderr, "[TKM Shape Error] AvgPool node #%d (%s) has odd channel count %d; CUDA half2 kernels require an even channel count.\n",
                    i, n->tag, n->C);
            exit(1);
        }
        if (!n->dead && n->op == OP_CONV) {
            if (n->k <= 0 || n->s <= 0 || n->p < 0 || n->pad_r < 0 || n->pad_b < 0 ||
                n->H <= 0 || n->W <= 0 || n->C <= 0) {
                fprintf(stderr, "[TKM Shape Error] Conv node #%d (%s) has invalid kernel/stride/padding/output shape.\n",
                        i, n->tag);
                exit(1);
            }
        }
        if (!n->dead && n->cat == CAT_COORD) {
            int p = n->in0;
            while (p >= 0 && g->nodes[p].cat == CAT_COORD) p = g->nodes[p].in0;
            if (p != 0 || g->nodes[0].op != OP_INPUT || g->nodes[0].is_token_input) {
                fprintf(stderr, "[TKM Shape Error] Augmentation node #%d (%s) must directly follow image Input.\n",
                        i, n->tag);
                exit(1);
            }
        }
        if (!n->dead && n->op == OP_MUL && n->in1 >= 0) {
            const TkmNode *in0 = &g->nodes[n->in0], *in1 = &g->nodes[n->in1];
            int exact_match = (in0->H == in1->H && in0->W == in1->W && in0->C == in1->C);
            int bcast_match = (in1->H == 1 && in1->W == 1 && in0->C == in1->C && (in0->C % 2) == 0);
            if (!exact_match && !bcast_match) {
                fprintf(stderr, "[TKM Shape Error] Mul node #%d (%s) branch mismatch: [%dx%dx%d] vs [%dx%dx%d]\n",
                        i, n->tag, in0->H, in0->W, in0->C, in1->H, in1->W, in1->C);
                exit(1);
            }
        }
        if (!n->dead) {
            const TkmOpSpec *spec = tkm_find_spec_for_node(g, n);
            if (spec && (spec->res_flags & RES_AUG_COLOR) && n->C != 3) {
                fprintf(stderr, "[TKM Shape Error] Color augmentation node #%d (%s) requires exactly 3 channels, got %d.\n",
                        i, n->tag, n->C);
                exit(1);
            }
        }
    }

    if (enable_peephole) {
        /* Destructive rewrites require exclusive inputs. Recount after bypasses
           that can redirect additional consumers to an earlier node. */
        count_live_users(g);
        for (int i = 0; i < g->num_nodes; i++) {
            if (g->nodes[i].dead) continue;
            for (int r = 0; r < num_rules; r++) {
                if (rules[r].match(g, i)) {
                    rules[r].apply(g, i);
                    if (g->nodes[i].dead) count_live_users(g);
                    break;
                }
            }
        }
    }

    tkm_infer_shapes(g);

    count_live_users(g);

    /* v14.2.0: cuBLASLt Epilogue Fusion — absorb standalone OP_BIAS (and OP_BIAS -> OP_RELU / OP_GELU)
     * into OP_FC so Forward runs as a single Tensor Core GEMM+Epilogue and Backward fuses dBias via BGRADA. */
    if (enable_peephole) {
        int epilogue_hits = 0;
        for (int i = 0; i < g->num_nodes; i++) {
            TkmNode *fc = &g->nodes[i];
            if (fc->dead || fc->op != OP_FC || fc->tie_nid >= 0 ||
                fc->quant_type != TKM_QUANT_NONE || fc->lora_r > 0 || fc->users != 1)
                continue;
            int bid = -1;
            for (int k = i + 1; k < g->num_nodes; k++) {
                if (!g->nodes[k].dead && g->nodes[k].in0 == i) { bid = k; break; }
            }
            if (bid < 0) continue;
            TkmNode *bn = &g->nodes[bid];
            if (bn->op != OP_BIAS || bn->ckpt_id != fc->ckpt_id || bn->in1 >= 0 || bn->in2 >= 0)
                continue;

            int absorb_nid = -1;
            int epi_kind = TKM_EPILOGUE_NONE;
            if (bn->users == 1) {
                int aid = -1;
                for (int k = bid + 1; k < g->num_nodes; k++) {
                    if (!g->nodes[k].dead && (g->nodes[k].in0 == bid || g->nodes[k].in1 == bid || g->nodes[k].in2 == bid)) {
                        aid = k;
                        break;
                    }
                }
                if (aid >= 0 && g->nodes[aid].in0 == bid && g->nodes[aid].in1 < 0 && g->nodes[aid].in2 < 0 &&
                    g->nodes[aid].ckpt_id == fc->ckpt_id &&
                    (g->nodes[aid].op == OP_RELU || g->nodes[aid].op == OP_GELU)) {
                    epi_kind = (g->nodes[aid].op == OP_RELU) ? TKM_EPILOGUE_RELU_BIAS : TKM_EPILOGUE_GELU_BIAS;
                    absorb_nid = aid;
                } else if (aid < 0 || (g->nodes[aid].cat != CAT_FLUID && g->nodes[aid].cat != CAT_NORM) ||
                           g->nodes[aid].in0 != bid || g->nodes[aid].ckpt_id != fc->ckpt_id) {
                    epi_kind = TKM_EPILOGUE_BIAS;
                    absorb_nid = bid;
                }
            } else {
                /* bn->users == 0 (graph output) or bn->users > 1 (residual skip): OP_BIAS would be a standalone group */
                epi_kind = TKM_EPILOGUE_BIAS;
                absorb_nid = bid;
            }

            if (epi_kind != TKM_EPILOGUE_NONE && absorb_nid >= 0) {
                fc->cublaslt_epilogue = epi_kind;
                fc->fused_bias_nid = bid;
                bn->dead = 1;
                if (absorb_nid != bid) g->nodes[absorb_nid].dead = 1;
                for (int k = absorb_nid + 1; k < g->num_nodes; k++) {
                    if (g->nodes[k].dead) continue;
                    if (g->nodes[k].in0 == absorb_nid) g->nodes[k].in0 = i;
                    if (g->nodes[k].in1 == absorb_nid) g->nodes[k].in1 = i;
                    if (g->nodes[k].in2 == absorb_nid) g->nodes[k].in2 = i;
                }
                epilogue_hits++;
            }
        }
        if (epilogue_hits > 0) {
            count_live_users(g);
            tkm_core_diag_printf("  [Rule Hit: cuBLASLt Epilogue Fusion] Fused %d FC epilogue(s) (Bias/ReLU/GELU)\n", epilogue_hits);
        }
    }

    g->num_groups = 0;
    for (int i = 0; i < g->num_nodes; i++) {
        TkmNode *n = &g->nodes[i];
        if (n->dead || n->plasma_grp >= 0) continue;

        if (n->cat == CAT_COORD) {
            int gid = tkm_graph_alloc_group(g);
            PlasmaGroup *pg = &g->groups[gid];
            pg->anchor_id = n->in0;
            pg->H = n->H; pg->W = n->W; pg->C = n->C;
            pg->is_coord_group = 1;

            int cur = i, seen_pixel_op = 0;
            while (cur >= 0 && cur < g->num_nodes && pg->count < TKM_MAX_GROUP_OPS) {
                TkmNode *cn = &g->nodes[cur];
                if (cn->dead || cn->plasma_grp >= 0 || cn->cat != CAT_COORD) break;
                if (cn->ckpt_id != n->ckpt_id) break;
                const TkmOpSpec *spec = tkm_find_spec_for_node(g, cn);
                int is_pix = spec && (spec->res_flags & (RES_AUG_PIXEL | RES_AUG_COLOR));
                if (seen_pixel_op && !is_pix) break;
                if (is_pix) seen_pixel_op = 1;
                if (cn->op == OP_BORDER_REFLECT) pg->use_reflect_border = 1;

                pg->node_ids[pg->count++] = cur;
                pg->out_node_id = cur;
                cn->plasma_grp = gid;
                if (!enable_vertical_fusion || cn->users > 1) break;
                int next_id = -1;
                for (int k = cur + 1; k < g->num_nodes; k++) {
                    if (!g->nodes[k].dead && g->nodes[k].in0 == cur) { next_id = k; break; }
                }
                cur = next_id;
            }
            tkm_core_diag_printf("  [Rule Hit: Fused 2D Coordinate+Pixel Pipeline] %d bricks -> PlasmaGroup #%d (PRNG=%s)\n",
                                 pg->count, gid, tkm_rng_name(n->rng_type));
            build_group_abi(g, pg);
            continue;
        }

        if (n->op == OP_QKNORM) {
            int gid = tkm_graph_alloc_group(g);
            PlasmaGroup *pg = &g->groups[gid];
            pg->anchor_id = n->in0;
            pg->H = n->H; pg->W = n->W; pg->C = n->C;
            pg->is_qkv_prep = 1;
            pg->node_ids[pg->count++] = i;
            pg->out_node_id = i;
            n->plasma_grp = gid;
            build_group_abi(g, pg);
            continue;
        }

        if (n->cat == CAT_NORM || n->cat == CAT_FLUID) {
            int is_bcast_merge = ((n->op == OP_ADD || n->op == OP_MUL) && n->in1 >= 0 &&
                                  (g->nodes[n->in0].H != g->nodes[n->in1].H || g->nodes[n->in0].W != g->nodes[n->in1].W));
            int is_odd_bias = (n->op == OP_BIAS && (n->C % 2) != 0);
            if (is_odd_bias || is_bcast_merge) continue;

            int gid = tkm_graph_alloc_group(g);
            PlasmaGroup *pg = &g->groups[gid];
            pg->anchor_id = n->in0;
            pg->H = n->H; pg->W = n->W; pg->C = n->C;
            if ((n->op == OP_MUL || n->op == OP_USER_FLUID) &&
                ((n->in0 >= 0 && g->nodes[n->in0].op == OP_FC_TWIN_FUSED) ||
                 n->left_len > 0 || n->right_len > 0))
                pg->is_twin_epilogue = 1;

            int cur = i;
            while (cur >= 0 && cur < g->num_nodes && pg->count < TKM_MAX_GROUP_OPS) {
                TkmNode *cn = &g->nodes[cur];
                if (cn->dead || cn->plasma_grp >= 0) break;
                if (cn->ckpt_id != n->ckpt_id) break;
                if (cn->cat != CAT_NORM && cn->cat != CAT_FLUID) break;
                /* QKNorm needs its own per-head reduction, even after an
                   unfused FC bias or an activation in a Q/K branch. */
                if (cn->op == OP_QKNORM) break;
                if ((cn->C % 2) != 0) break;
                if ((cn->op == OP_ADD || cn->op == OP_MUL) && cn->in1 >= 0 &&
                    (g->nodes[cn->in0].H != g->nodes[cn->in1].H || g->nodes[cn->in0].W != g->nodes[cn->in1].W)) break;
                if (cn->cat == CAT_NORM && pg->has_norm) break;

                pg->node_ids[pg->count++] = cur;
                pg->out_node_id = cur;
                cn->plasma_grp = gid;
                if (cn->cat == CAT_NORM) pg->has_norm = 1;
                if (!enable_vertical_fusion || cn->users > 1) break;

                int next_id = -1;
                for (int k = cur + 1; k < g->num_nodes; k++) {
                    if (!g->nodes[k].dead && g->nodes[k].in0 == cur) { next_id = k; break; }
                }
                cur = next_id;
            }
            build_group_abi(g, pg);
        }
    }
    tkm_dedup_plasma_groups(g);
}

void tkm_optimize_and_bind(TkmGraph *g) {
    tkm_optimize_and_bind_ex(g, 1, 1);
}

static void extend_death(TkmGraph *g, int nid, int step_t) {
    if (nid < 0 || nid >= g->num_nodes) return;
    if (g->nodes[nid].out_buf_id < 0) return;
    if (step_t > g->nodes[nid].live_death) g->nodes[nid].live_death = step_t;
}

static int intervals_overlap(int b0, int d0, int b1, int d1) {
    if (b0 < 0 || d0 < 0 || b1 < 0 || d1 < 0) return 0;
    return !(d0 < b1 || d1 < b0);
}

static int node_liveness_overlaps(const TkmNode *a, const TkmNode *b) {
    if (intervals_overlap(a->live_birth, a->live_death, b->live_birth, b->live_death)) return 1;
    if (intervals_overlap(a->live_birth, a->live_death, b->recomp_birth, b->recomp_death)) return 1;
    if (intervals_overlap(a->recomp_birth, a->recomp_death, b->live_birth, b->live_death)) return 1;
    if (intervals_overlap(a->recomp_birth, a->recomp_death, b->recomp_birth, b->recomp_death)) return 1;
    return 0;
}

static int range_conflicts(const TkmGraph *g, const int *placed_ids, int num_placed,
                           const TkmNode *cand_node, size_t cand_off, size_t cand_bytes,
                           size_t *out_next_block_start) {
    size_t next_start = (size_t)-1;
    size_t cand_end = cand_off + cand_bytes;
    for (int p = 0; p < num_placed; p++) {
        const TkmNode *pn = &g->nodes[placed_ids[p]];
        if (!node_liveness_overlaps(cand_node, pn)) continue;
        size_t p0 = pn->out_offset, p1 = p0 + pn->out_bytes;
        if (cand_off < p1 && p0 < cand_end) return 1;
        if (p0 >= cand_end && p0 < next_start) next_start = p0;
    }
    if (out_next_block_start) *out_next_block_start = next_start;
    return 0;
}

void tkm_plan_memory_ex(TkmGraph *g, int training_enabled) {
    int num_slots = 0;
    size_t grad_peak = 0, naive_bytes = 0;
    int last_live_id = 0;

    for (int i = 0; i < g->num_nodes; i++) {
        g->nodes[i].chunk_rows = 0;
        if (!g->nodes[i].dead) last_live_id = i;
    }

    int chunk_head_id = -1;
    int chunk_loss_id = -1;
    int chunk_head_rows = 0;
    if (last_live_id > 0) {
        const TkmNode *ln = &g->nodes[last_live_id];
        if ((ln->op == OP_SOFTMAX_CE || ln->op == OP_SOFTMAX_FOCAL || ln->op == OP_SOFTMAX_MSE) &&
            ln->in0 > 0 && !g->nodes[ln->in0].dead &&
            g->nodes[ln->in0].op == OP_FC && g->nodes[ln->in0].plasma_grp < 0 &&
            g->nodes[ln->in0].cublaslt_epilogue <= TKM_EPILOGUE_BIAS &&
            g->nodes[ln->in0].users == 1) {
            TkmNode *hn = &g->nodes[ln->in0];
            int total_rows = g->batch_size * hn->H * hn->W;
            int req_chunk = (ln->chunk_explicit > 0) ? ln->chunk_explicit :
                            ((training_enabled && hn->C >= 2048 && total_rows > 64) ? 64 : 0);
            if (req_chunk > 0 && req_chunk < g->batch_size) req_chunk = g->batch_size;
            if (req_chunk > 0 && req_chunk < total_rows) {
                chunk_head_id = hn->id;
                chunk_loss_id = last_live_id;
                chunk_head_rows = req_chunk;
                hn->chunk_rows = req_chunk;
            }
        }
    }

    for (int i = 0; i < g->num_nodes; i++) {
        TkmNode *n = &g->nodes[i];
        n->live_birth     = -1;
        n->live_death     = -1;
        n->ckpt_recompute = 0;
        n->recomp_birth   = -1;
        n->recomp_death   = -1;
        if (n->dead) continue;
        last_live_id = i;

        int eff_rows = (chunk_head_id >= 0 && (i == chunk_head_id || i == chunk_loss_id))
                       ? chunk_head_rows
                       : (g->batch_size * n->H * n->W);
        size_t bytes = (size_t)eff_rows * n->C * 2;
        bytes = (bytes + 255) & ~(size_t)255;
        naive_bytes += bytes;

        if (n->plasma_grp >= 0 && g->groups[n->plasma_grp].out_node_id != i) {
            n->out_buf_id  = -1;
            n->out_bytes   = 0;
            n->out_offset  = 0;
            n->grad_offset = 0;
            continue;
        }

        n->out_bytes   = bytes;
        n->out_buf_id  = num_slots++;
        n->live_birth  = i;
        n->live_death  = i;
        n->grad_offset = training_enabled ? grad_peak : 0;
        if (training_enabled) grad_peak += bytes;
    }

    int N = g->num_nodes;
    int end_timeline = 2 * N;
    extend_death(g, 0, end_timeline);
    extend_death(g, last_live_id, end_timeline);

    /* Forward liveness consumers (t = 0 .. N - 1) */
    for (int i = 0; i < N; i++) {
        const TkmNode *n = &g->nodes[i];
        if (n->dead) continue;
        if (n->plasma_grp >= 0) {
            const PlasmaGroup *pg = &g->groups[n->plasma_grp];
            if (pg->out_node_id != i) continue;
            extend_death(g, pg->anchor_id, i);
            for (int a = 0; a < pg->fwd_sig.num_args; a++) {
                if (pg->fwd_sig.args[a].kind == KARG_BRANCH_IN)
                    extend_death(g, pg->fwd_sig.args[a].node_id, i);
            }
        } else {
            extend_death(g, n->in0, i);
            extend_death(g, n->in1, i);
            extend_death(g, n->in2, i);
        }
    }

    /* Determine checkpoint-interior nodes whose activations can expire after block forward
       and be recomputed deterministically right before block backward. */
    if (training_enabled && g->num_ckpt_blocks > 0 && N > 1) {
        uint8_t *is_pinned = (uint8_t*)calloc((size_t)N, sizeof(uint8_t));
        int *blk_lo = (int*)malloc((size_t)(g->num_ckpt_blocks + 1) * sizeof(int));
        int *blk_hi = (int*)malloc((size_t)(g->num_ckpt_blocks + 1) * sizeof(int));
        if (!is_pinned || !blk_lo || !blk_hi) {
            free(is_pinned); free(blk_lo); free(blk_hi);
            fprintf(stderr, "[TKM Error] Out of memory in tkm_plan_memory_ex (ckpt tables)\n");
            exit(1);
        }
        /* Normalize interleaved ckpt_id runs so every checkpoint block occupies a
           disjoint, contiguous topological interval in g->nodes[1..N-1]. */
        {
            int orig_max = g->num_ckpt_blocks;
            uint8_t *seen_cid = (uint8_t*)calloc((size_t)(orig_max + 1), sizeof(uint8_t));
            if (!seen_cid) {
                free(is_pinned); free(blk_lo); free(blk_hi);
                fprintf(stderr, "[TKM Error] Out of memory in tkm_plan_memory_ex (seen_cid)\n");
                exit(1);
            }
            int active_orig = 0;
            int active_mapped = 0;
            for (int i = 1; i < N; i++) {
                TkmNode *n = &g->nodes[i];
                if (n->dead || n->ckpt_id <= 0 || n->ckpt_id > orig_max) continue;
                int orig = n->ckpt_id;
                if (orig == active_orig) {
                    n->ckpt_id = active_mapped;
                } else {
                    if (!seen_cid[orig]) {
                        seen_cid[orig] = 1;
                        active_mapped = orig;
                    } else {
                        active_mapped = ++g->num_ckpt_blocks;
                    }
                    active_orig = orig;
                    n->ckpt_id = active_mapped;
                }
            }
            free(seen_cid);
            if (g->num_ckpt_blocks > orig_max) {
                int *nlo = (int*)realloc(blk_lo, (size_t)(g->num_ckpt_blocks + 1) * sizeof(int));
                if (!nlo) {
                    free(is_pinned); free(blk_lo); free(blk_hi);
                    fprintf(stderr, "[TKM Error] Out of memory in tkm_plan_memory_ex (blk_lo realloc)\n");
                    exit(1);
                }
                blk_lo = nlo;
                int *nhi = (int*)realloc(blk_hi, (size_t)(g->num_ckpt_blocks + 1) * sizeof(int));
                if (!nhi) {
                    free(is_pinned); free(blk_lo); free(blk_hi);
                    fprintf(stderr, "[TKM Error] Out of memory in tkm_plan_memory_ex (blk_hi realloc)\n");
                    exit(1);
                }
                blk_hi = nhi;
            }
        }
        for (int c = 0; c <= g->num_ckpt_blocks; c++) {
            blk_lo[c] = N;
            blk_hi[c] = -1;
        }
        for (int i = 0; i < N; i++) {
            const TkmNode *n = &g->nodes[i];
            if (n->dead) continue;
            int cid = n->ckpt_id;
            if (cid > 0 && cid <= g->num_ckpt_blocks) {
                if (i < blk_lo[cid]) blk_lo[cid] = i;
                if (i > blk_hi[cid]) blk_hi[cid] = i;
            }
            if (i == 0 || i == last_live_id || i == chunk_head_id || i == chunk_loss_id ||
                n->op == OP_INPUT || n->op == OP_SOFTMAX_CE || n->op == OP_SOFTMAX_FOCAL ||
                n->op == OP_SOFTMAX_MSE || n->op == OP_MSE_LOSS) {
                is_pinned[i] = 1;
            }
            if (n->plasma_grp >= 0) {
                const PlasmaGroup *pg = &g->groups[n->plasma_grp];
                if (pg->out_node_id != i) continue;
                int u = pg->anchor_id;
                if (u >= 0 && u < N && g->nodes[u].ckpt_id > 0 && g->nodes[u].ckpt_id != cid)
                    is_pinned[u] = 1;
                for (int a = 0; a < pg->fwd_sig.num_args; a++) {
                    if (pg->fwd_sig.args[a].kind == KARG_BRANCH_IN) {
                        int bn = pg->fwd_sig.args[a].node_id;
                        if (bn >= 0 && bn < N && g->nodes[bn].ckpt_id > 0 && g->nodes[bn].ckpt_id != cid)
                            is_pinned[bn] = 1;
                    }
                }
                for (int a = 0; a < pg->bwd_sig.num_args; a++) {
                    if (pg->bwd_sig.args[a].kind == KARG_BRANCH_IN) {
                        int bn = pg->bwd_sig.args[a].node_id;
                        if (bn >= 0 && bn < N && g->nodes[bn].ckpt_id > 0 && g->nodes[bn].ckpt_id != cid)
                            is_pinned[bn] = 1;
                    }
                }
            } else {
                int ins[3] = { n->in0, n->in1, n->in2 };
                for (int k = 0; k < 3; k++) {
                    int u = ins[k];
                    if (u >= 0 && u < N && g->nodes[u].ckpt_id > 0 && g->nodes[u].ckpt_id != cid)
                        is_pinned[u] = 1;
                }
            }
        }

        for (int i = 1; i < N; i++) {
            TkmNode *n = &g->nodes[i];
            if (n->dead || n->out_buf_id < 0) continue;
            int cid = n->ckpt_id;
            if (cid > 0 && cid <= g->num_ckpt_blocks && !is_pinned[i] && blk_lo[cid] <= blk_hi[cid]) {
                n->ckpt_recompute = 1;
                n->recomp_birth   = 2 * N - blk_hi[cid];
                n->recomp_death   = 2 * N - blk_lo[cid];
            }
        }

        /* Any non-recomputed (pinned or external) tensor read by a recomputed op inside block cid
           must stay alive in d_arena until block cid finishes its recompute+backward window (2*N - blk_lo[cid]). */
        for (int i = 1; i < N; i++) {
            const TkmNode *n = &g->nodes[i];
            if (n->dead || !n->ckpt_recompute) continue;
            int cid = n->ckpt_id;
            int recomp_end_t = 2 * N - blk_lo[cid];
            if (n->plasma_grp >= 0) {
                const PlasmaGroup *pg = &g->groups[n->plasma_grp];
                if (pg->out_node_id != i) continue;
                int u = pg->anchor_id;
                if (u >= 0 && u < N && !g->nodes[u].ckpt_recompute)
                    extend_death(g, u, recomp_end_t);
                for (int a = 0; a < pg->fwd_sig.num_args; a++) {
                    if (pg->fwd_sig.args[a].kind == KARG_BRANCH_IN) {
                        int bn = pg->fwd_sig.args[a].node_id;
                        if (bn >= 0 && bn < N && !g->nodes[bn].ckpt_recompute)
                            extend_death(g, bn, recomp_end_t);
                    }
                }
            } else {
                int ins[3] = { n->in0, n->in1, n->in2 };
                for (int k = 0; k < 3; k++) {
                    int u = ins[k];
                    if (u >= 0 && u < N && !g->nodes[u].ckpt_recompute)
                        extend_death(g, u, recomp_end_t);
                }
            }
        }

        free(blk_hi);
        free(blk_lo);
        free(is_pinned);
    }

    /* Backward liveness readers of forward activations (t = N + 1 .. 2*N - 1) */
    if (training_enabled) {
        for (int i = N - 1; i >= 1; i--) {
            const TkmNode *n = &g->nodes[i];
            if (n->dead) continue;
            int bwd_t = 2 * N - i;
            if (n->plasma_grp >= 0) {
                const PlasmaGroup *pg = &g->groups[n->plasma_grp];
                if (pg->out_node_id != i) continue;
                if (pg->anchor_id >= 0 && !g->nodes[pg->anchor_id].ckpt_recompute)
                    extend_death(g, pg->anchor_id, bwd_t);
                for (int a = 0; a < pg->bwd_sig.num_args; a++) {
                    if (pg->bwd_sig.args[a].kind == KARG_BRANCH_IN) {
                        int bn = pg->bwd_sig.args[a].node_id;
                        if (bn >= 0 && !g->nodes[bn].ckpt_recompute)
                            extend_death(g, bn, bwd_t);
                    }
                }
            } else {
                switch (n->op) {
                    case OP_FC:
                    case OP_FC_TWIN_FUSED:
                    case OP_FC_QKV_FUSED:
                    case OP_MOE_FFN:
                    case OP_GATED_DELTANET:
                    case OP_CROSS_ATTN:
                    case OP_CONV:
                    case OP_CONV1D:
                    case OP_POS_EMBED_2D:
                    case OP_PIXEL_SHUFFLE:
                    case OP_PIXEL_UNSHUFFLE:
                    case OP_UPSAMPLE2D:
                    case OP_GROUPNORM:
                    case OP_MSE_LOSS:
                    case OP_EMBEDDING:
                        if (n->in0 >= 0 && !g->nodes[n->in0].ckpt_recompute)
                            extend_death(g, n->in0, bwd_t);
                        break;
                    case OP_ADALN:
                    case OP_MUL:
                        if (n->in0 >= 0 && !g->nodes[n->in0].ckpt_recompute)
                            extend_death(g, n->in0, bwd_t);
                        if (n->in1 >= 0 && !g->nodes[n->in1].ckpt_recompute)
                            extend_death(g, n->in1, bwd_t);
                        break;
                    case OP_GQA_ATTN:
                        if (!n->ckpt_recompute)
                            extend_death(g, i, bwd_t);
                        if (n->in0 >= 0 && !g->nodes[n->in0].ckpt_recompute)
                            extend_death(g, n->in0, bwd_t);
                        if (n->in1 >= 0 && !g->nodes[n->in1].ckpt_recompute)
                            extend_death(g, n->in1, bwd_t);
                        if (n->in2 >= 0 && !g->nodes[n->in2].ckpt_recompute)
                            extend_death(g, n->in2, bwd_t);
                        break;
                    case OP_SOFTMAX:
                        if (!n->ckpt_recompute)
                            extend_death(g, i, bwd_t);
                        break;
                    default:
                        break;
                }
            }
        }
    }

    /* Best-fit interval coloring for d_arena (256-byte aligned, provably zero live overlap) */
    size_t n_cap_p = (size_t)(N > 0 ? N : 1);
    int    *placed_ids = (int*)malloc(n_cap_p * sizeof(int));
    size_t *cands      = (size_t*)malloc((n_cap_p + 1) * sizeof(size_t));
    if (!placed_ids || !cands) {
        free(placed_ids); free(cands);
        fprintf(stderr, "[TKM Error] Out of memory in tkm_plan_memory_ex (arena coloring)\n");
        exit(1);
    }
    int num_placed = 0;
    size_t peak_bytes = 0;
    size_t nc = 1;
    cands[0] = 0;

    for (int i = 0; i < N; i++) {
        TkmNode *n = &g->nodes[i];
        if (n->dead || n->out_buf_id < 0) continue;

        size_t bytes = n->out_bytes;
        size_t best_in_peak_off = (size_t)-1;
        size_t best_in_peak_gap = (size_t)-1;
        size_t best_grow_off    = peak_bytes;
        size_t best_grow_peak   = peak_bytes + bytes;

        for (size_t c = 0; c < nc; c++) {
            size_t cand = cands[c];
            size_t next_blk = (size_t)-1;
            if (range_conflicts(g, placed_ids, num_placed, n, cand, bytes, &next_blk))
                continue;
            if (cand + bytes <= peak_bytes) {
                size_t gap_end = (next_blk < peak_bytes) ? next_blk : peak_bytes;
                size_t gap_sz  = gap_end - cand;
                if (gap_sz < best_in_peak_gap || (gap_sz == best_in_peak_gap && cand < best_in_peak_off)) {
                    best_in_peak_gap = gap_sz;
                    best_in_peak_off = cand;
                }
            } else {
                size_t new_pk = cand + bytes;
                if (new_pk < best_grow_peak) {
                    best_grow_peak = new_pk;
                    best_grow_off  = cand;
                }
            }
        }

        if (best_in_peak_off != (size_t)-1) {
            n->out_offset = best_in_peak_off;
        } else {
            n->out_offset = best_grow_off;
            peak_bytes    = best_grow_peak;
        }
        placed_ids[num_placed++] = i;

        /* Placed slices never move during this plan. Reusing a slice can
           repeat its end offset thousands of times in deep graphs. Keep
           each candidate once in first-seen order, but keep every live
           interval in placed_ids for the conflict and gap checks. */
        size_t end = n->out_offset + bytes;
        size_t c = 0;
        while (c < nc && cands[c] != end) ++c;
        if (c == nc) cands[nc++] = end;
    }

    free(cands);
    free(placed_ids);
    g->total_arena_bytes = peak_bytes;
    g->grad_arena_bytes  = grad_peak;
    g->naive_arena_bytes = naive_bytes;
    g->memory_planned    = training_enabled ? 2 : 1;
}

void tkm_plan_memory(TkmGraph *g) {
    tkm_plan_memory_ex(g, 1);
}

void tkm_dump_summary(const TkmGraph *g, FILE *out) {
    double naive_mb = g->naive_arena_bytes / (1024.0 * 1024.0);
    double peak_mb  = g->total_arena_bytes / (1024.0 * 1024.0);
    double saved    = 100.0 * (1.0 - peak_mb / (naive_mb > 0 ? naive_mb : 1.0));

    const char *sched_s = (g->opt.lr_sched == TKM_LR_COSINE) ? " | LR:Cosine" :
                          (g->opt.lr_sched == TKM_LR_LINEAR) ? " | LR:Linear" :
                          (g->opt.lr_sched == TKM_LR_CONSTANT_WARMUP) ? " | LR:Warmup" : "";
    fprintf(out, "  [Default PRNG ] %s | [Optimizer] %s%s (Accum=%d%s)\n",
            tkm_rng_name(g->default_rng), g->opt.type == OPT_ADAMW ? "AdamW" : "Nesterov-SGD",
            g->freeze_base ? " (QLoRA/LoRA Base Frozen)" : "",
            g->opt.grad_accum_steps > 1 ? g->opt.grad_accum_steps : 1,
            sched_s);
    int recomp_cnt = 0;
    for (int i = 1; i < g->num_nodes; i++) {
        if (!g->nodes[i].dead && g->nodes[i].ckpt_recompute) recomp_cnt++;
    }
    int uniq_grps = 0, vec4_grps = 0;
    for (int i = 0; i < g->num_groups; i++) {
        if (g->groups[i].dup_of_group < 0) {
            uniq_grps++;
            if (g->groups[i].is_vec4_pointwise) vec4_grps++;
        }
    }
    if (g->num_groups > 0) {
        double dedup_pct = 100.0 * (1.0 - (double)uniq_grps / (double)g->num_groups);
        fprintf(out, "  [JIT Kernels  ] %d PlasmaGroups -> %d Unique Kernels (%.1f%% deduplicated, %d 128-bit vec4)\n",
                g->num_groups, uniq_grps, dedup_pct, vec4_grps);
    }
    fprintf(out, "  [Arena Planner] Unfused Activation Memory: %.2f MB -> Liveness-Colored Arena: %.2f MB (Saved %.1f%%)%s\n",
            naive_mb, peak_mb, saved,
            g->num_ckpt_blocks > 0 ? "" : "\n");
    if (g->num_ckpt_blocks > 0) {
        fprintf(out, "  [Checkpointing] %d Checkpoint Blocks | %d Interior Activations Recomputed on Backward\n\n",
                g->num_ckpt_blocks, recomp_cnt);
    }
    fprintf(out, " ID | %-22s | %-16s | In:(0,1) | Out Shape     | Memory Confinement\n", "Scope / Tag", "OpType");
    fprintf(out, "----+------------------------+------------------+----------+---------------+----------------------------------\n");
    for (int i = 0; i < g->num_nodes; i++) {
        const TkmNode *n = &g->nodes[i];
        if (n->dead) continue;
        const TkmOpSpec *spec = tkm_find_spec_for_node(g, n);
        const char *op_s = spec ? spec->dsl_name : "Input";
        char mem_s[96];
        if (n->out_buf_id < 0) {
            snprintf(mem_s, sizeof(mem_s), "Register-Only (Plasma #%d)", n->plasma_grp);
        } else if (n->plasma_grp >= 0) {
            snprintf(mem_s, sizeof(mem_s), "Slot #%d (Off:%5zuKB) [Plasma #%d Out]", n->out_buf_id, n->out_offset / 1024, n->plasma_grp);
        } else {
            snprintf(mem_s, sizeof(mem_s), "Slot #%d (Off:%5zuKB) [Anchor Out]", n->out_buf_id, n->out_offset / 1024);
        }
        const char *disp = n->scope_name[0] ? n->scope_name : n->tag;
        fprintf(out, " #%2d| %-22s | %-16s | (%2d,%3d) | [%2dx%3dx%4d] | %s\n",
                n->id, disp, op_s, n->in0, n->in1, n->H, n->W, n->C, mem_s);
    }
    fprintf(out, "\n");
}

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
    int    oom;
} TkmJsonBuf;

static int tkm_jb_grow(TkmJsonBuf *jb, size_t extra) {
    if (jb->oom) return 0;
    if (jb->len + extra + 1 <= jb->cap) return 1;
    size_t ncap = jb->cap ? jb->cap * 2 : 1024;
    while (ncap < jb->len + extra + 1) {
        if (ncap > ((size_t)1 << 28)) { jb->oom = 1; return 0; }
        ncap *= 2;
    }
    char *p = (char *)realloc(jb->data, ncap);
    if (!p) { jb->oom = 1; return 0; }
    jb->data = p;
    jb->cap  = ncap;
    return 1;
}

static void tkm_jb_puts(TkmJsonBuf *jb, const char *s) {
    if (!s || jb->oom) return;
    size_t n = strlen(s);
    if (!tkm_jb_grow(jb, n)) return;
    memcpy(jb->data + jb->len, s, n);
    jb->len += n;
    jb->data[jb->len] = '\0';
}

static void tkm_jb_printf(TkmJsonBuf *jb, const char *fmt, ...) {
    if (jb->oom) return;
    va_list ap;
    va_start(ap, fmt);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need < 0) return;
    if (!tkm_jb_grow(jb, (size_t)need)) return;
    va_start(ap, fmt);
    vsnprintf(jb->data + jb->len, jb->cap - jb->len, fmt, ap);
    va_end(ap);
    jb->len += (size_t)need;
}

static void tkm_jb_json_str(TkmJsonBuf *jb, const char *s) {
    if (jb->oom) return;
    tkm_jb_puts(jb, "\"");
    if (s) {
        for (const unsigned char *p = (const unsigned char *)s; *p && !jb->oom; p++) {
            unsigned char c = *p;
            if (c == '"')       tkm_jb_puts(jb, "\\\"");
            else if (c == '\\') tkm_jb_puts(jb, "\\\\");
            else if (c == '\b') tkm_jb_puts(jb, "\\b");
            else if (c == '\f') tkm_jb_puts(jb, "\\f");
            else if (c == '\n') tkm_jb_puts(jb, "\\n");
            else if (c == '\r') tkm_jb_puts(jb, "\\r");
            else if (c == '\t') tkm_jb_puts(jb, "\\t");
            else if (c < 0x20)  tkm_jb_printf(jb, "\\u%04x", (unsigned int)c);
            else {
                if (tkm_jb_grow(jb, 1)) {
                    jb->data[jb->len++] = (char)c;
                    jb->data[jb->len]   = '\0';
                }
            }
        }
    }
    tkm_jb_puts(jb, "\"");
}

static const char *tkm_arena_cat_name(TkmOpCat cat) {
    switch (cat) {
        case CAT_ANCHOR:  return "Anchor";
        case CAT_FLUID:   return "Fluid";
        case CAT_NORM:    return "Norm";
        case CAT_SPATIAL: return "Spatial";
        case CAT_COORD:   return "Coord";
        default:          return "Other";
    }
}

void tkm_free_string(char *s) {
    free(s);
}

char *tkm_graph_export_arena_json(const TkmGraph *g, int train_mode) {
    if (!g || g->num_nodes < 0 || (g->num_nodes > 0 && !g->nodes)) return NULL;
    if (g->num_groups < 0 || (g->num_groups > 0 && !g->groups)) return NULL;

    int tm;
    if (g->memory_planned == 1 || g->memory_planned == 2) {
        int planned_tm = (g->memory_planned == 2) ? 1 : 0;
        if (train_mode < 0) {
            tm = planned_tm;
        } else {
            tm = train_mode ? 1 : 0;
            if (tm != planned_tm) return NULL;
        }
    } else {
        tm = (train_mode < 0) ? 1 : (train_mode ? 1 : 0);
    }

    int uniq_grps = 0, vec4_grps = 0;
    for (int i = 0; i < g->num_groups; i++) {
        if (g->groups[i].dup_of_group < 0) uniq_grps++;
        if (g->groups[i].is_vec4_pointwise) vec4_grps++;
    }
    double savings_pct = (g->naive_arena_bytes > 0 && g->total_arena_bytes <= g->naive_arena_bytes)
        ? 100.0 * (double)(g->naive_arena_bytes - g->total_arena_bytes) / (double)g->naive_arena_bytes
        : 0.0;
    const char *dtype_s = (g->compute_dtype == TKM_DTYPE_BF16) ? "bf16" : "fp16";

    TkmJsonBuf jb;
    memset(&jb, 0, sizeof(jb));

    tkm_jb_printf(&jb,
        "{\n"
        "  \"schema_version\": 1,\n"
        "  \"batch_size\": %d,\n"
        "  \"compute_dtype\": \"%s\",\n"
        "  \"train_mode\": %s,\n"
        "  \"summary\": {\n"
        "    \"arena_bytes\": %llu,\n"
        "    \"grad_arena_bytes\": %llu,\n"
        "    \"naive_arena_bytes\": %llu,\n"
        "    \"arena_savings_pct\": %.1f,\n"
        "    \"num_groups\": %d,\n"
        "    \"unique_kernels\": %d,\n"
        "    \"vec4_groups\": %d\n"
        "  },\n"
        "  \"groups\": [",
        g->batch_size,
        dtype_s,
        tm ? "true" : "false",
        (unsigned long long)g->total_arena_bytes,
        (unsigned long long)(tm ? g->grad_arena_bytes : 0),
        (unsigned long long)g->naive_arena_bytes,
        savings_pct,
        g->num_groups,
        uniq_grps,
        vec4_grps);

    for (int gi = 0; gi < g->num_groups; gi++) {
        const PlasmaGroup *pg = &g->groups[gi];
        tkm_jb_puts(&jb, gi > 0 ? ",\n    {" : "\n    {");
        tkm_jb_printf(&jb, "\"id\":%d,\"func\":", pg->id);
        tkm_jb_json_str(&jb, pg->fwd_sig.func_name);
        tkm_jb_puts(&jb, ",\"bwd_func\":");
        tkm_jb_json_str(&jb, tm ? pg->bwd_sig.func_name : "");
        tkm_jb_printf(&jb, ",\"anchor_id\":%d,\"out_node_id\":%d,\"shape\":[%d,%d,%d]",
                      pg->anchor_id, pg->out_node_id, pg->H, pg->W, pg->C);
        tkm_jb_printf(&jb, ",\"dup_of\":%d,\"has_norm\":%s,\"is_twin_epilogue\":%s,\"is_vec4\":%s,\"node_ids\":[",
                      pg->dup_of_group,
                      pg->has_norm ? "true" : "false",
                      pg->is_twin_epilogue ? "true" : "false",
                      pg->is_vec4_pointwise ? "true" : "false");
        for (int k = 0; k < pg->count; k++) {
            tkm_jb_printf(&jb, "%s%d", k > 0 ? "," : "", pg->node_ids[k]);
        }
        tkm_jb_puts(&jb, "]}");
    }
    tkm_jb_puts(&jb, g->num_groups > 0 ? "\n  ],\n  \"nodes\": [" : "],\n  \"nodes\": [");

    int emitted = 0;
    for (int i = 0; i < g->num_nodes; i++) {
        const TkmNode *n = &g->nodes[i];
        if (n->dead) continue;
        const TkmOpSpec *sp = tkm_find_spec_for_node(g, n);
        const char *nm = n->scope_name[0] ? n->scope_name : (n->tag[0] ? n->tag : "");
        const char *op_s = sp ? sp->dsl_name : "Unknown";
        const char *cat_s = (n->op == OP_USER_FLUID) ? "Formula" : tkm_arena_cat_name(n->cat);
        tkm_jb_puts(&jb, emitted > 0 ? ",\n    {" : "\n    {");
        tkm_jb_printf(&jb, "\"id\":%d,\"name\":", n->id);
        tkm_jb_json_str(&jb, nm);
        tkm_jb_puts(&jb, ",\"op\":");
        tkm_jb_json_str(&jb, op_s);
        tkm_jb_puts(&jb, ",\"cat\":");
        tkm_jb_json_str(&jb, cat_s);
        tkm_jb_printf(&jb,
            ",\"group_id\":%d,\"in\":[%d,%d,%d],\"shape\":[%d,%d,%d],"
            "\"slot\":%d,\"out_offset\":%llu,\"out_bytes\":%llu,\"grad_offset\":%llu,"
            "\"live_birth\":%d,\"live_death\":%d,\"ckpt_id\":%d,\"is_custom\":%s}",
            n->plasma_grp,
            n->in0, n->in1, n->in2,
            n->H, n->W, n->C,
            n->out_buf_id,
            (unsigned long long)n->out_offset,
            (unsigned long long)n->out_bytes,
            (unsigned long long)(tm ? n->grad_offset : 0),
            n->live_birth,
            n->live_death,
            n->ckpt_id,
            (n->op == OP_USER_FLUID) ? "true" : "false");
        emitted++;
    }
    tkm_jb_puts(&jb, emitted > 0 ? "\n  ]\n}\n" : "]\n}\n");

    if (jb.oom) {
        free(jb.data);
        return NULL;
    }
    return jb.data;
}

static void tkm_core_copy_trap_err(char *err_buf, size_t err_cap, const char *fallback) {
    if (!err_buf || err_cap == 0) return;
    const char *src = g_core_trap_msg[0] ? g_core_trap_msg : fallback;
    size_t len = strlen(src);
    while (len > 0 && (src[len - 1] == '\n' || src[len - 1] == '\r')) len--;
    if (len >= err_cap) len = err_cap - 1;
    memcpy(err_buf, src, len);
    err_buf[len] = '\0';
}

int tkm_parse_dsl_safe(TkmGraph *g, const char *dsl_text, int batch_size,
                       char *err_buf, size_t err_cap) {
    if (!g || !dsl_text || !dsl_text[0] || batch_size <= 0) {
        if (err_buf && err_cap > 0)
            snprintf(err_buf, err_cap, "Invalid arguments to tkm_parse_dsl_safe (empty DSL or batch <= 0).");
        return 0;
    }
    g_core_trap_msg[0] = '\0';
    g_core_trap_active = 1;
    if (setjmp(g_core_trap_jmp) != 0) {
        g_core_trap_active = 0;
        g_core_trap_cleanup = NULL;
        tkm_graph_free(g);
        tkm_core_copy_trap_err(err_buf, err_cap, "DSL parse error.");
        return 0;
    }
    tkm_parse_dsl(g, dsl_text, batch_size);
    g_core_trap_active = 0;
    if (g->num_nodes <= 0) {
        tkm_graph_free(g);
        if (err_buf && err_cap > 0)
            snprintf(err_buf, err_cap, "DSL produced an empty graph (missing 'input:' or 'flow:' block).");
        return 0;
    }
    return 1;
}

int tkm_optimize_and_bind_safe(TkmGraph *g, char *err_buf, size_t err_cap) {
    if (!g || g->num_nodes <= 0) {
        if (err_buf && err_cap > 0)
            snprintf(err_buf, err_cap, "Cannot optimize an empty graph.");
        return 0;
    }
    g_core_trap_msg[0] = '\0';
    g_core_trap_active = 1;
    if (setjmp(g_core_trap_jmp) != 0) {
        g_core_trap_active = 0;
        tkm_core_copy_trap_err(err_buf, err_cap, "Graph shape inference or fusion error.");
        return 0;
    }
    tkm_optimize_and_bind(g);
    g_core_trap_active = 0;
    return 1;
}

int tkm_verify_registry(void) {
    int errors = 0;
    for (int i = 0; i < OP_COUNT; i++) {
        if (i == OP_USER_FLUID) continue;
        const TkmOpSpec *spec = tkm_find_spec_by_op((TkmOpType)i);
        if (!spec) {
            fprintf(stderr, "[Registry Error] Op enum %d has no entry in TKM_OP_REGISTRY[]!\n", i);
            errors++;
        }
    }
    for (int i = 0; i < tkm_get_spec_count(); i++) {
        const TkmOpSpec *spec = tkm_find_spec_by_index(i);
        if (spec->cat == CAT_NORM && !(spec->res_flags & RES_SAVE_XHAT)) {
            fprintf(stderr, "[Registry Error] Normalization op '%s' must declare RES_SAVE_XHAT!\n", spec->dsl_name);
            errors++;
        }
        if (spec->cat == CAT_FLUID &&
            ((spec->fwd_cuda || spec->fwd_expr) != (spec->bwd_cuda || spec->bwd_expr))) {
            fprintf(stderr, "[Registry Error] Operator '%s' must provide both forward and backward definitions!\n", spec->dsl_name);
            errors++;
        }
        if ((spec->fwd_cuda && spec->fwd_expr) || (spec->bwd_cuda && spec->bwd_expr)) {
            fprintf(stderr, "[Registry Error] Operator '%s' cannot mix CUDA snippets and math expressions per direction!\n", spec->dsl_name);
            errors++;
        }
        if (spec->op == OP_USER_FLUID && (spec->res_flags & RES_PARAM_WEIGHT) && !spec->bwd_w_expr) {
            fprintf(stderr, "[Registry Error] Parameterized formula operator '%s' must provide bwd_w_expr!\n", spec->dsl_name);
            errors++;
        }
        if (spec->fwd_expr || spec->bwd_expr || spec->bwd_w_expr) {
            const float probes[] = { -1.0f, 0.25f, 1.5f };
            float w_probe = (spec->default_fval != 0.0f) ? spec->default_fval : 0.8f;
            for (size_t p = 0; p < sizeof(probes) / sizeof(probes[0]); p++) {
                float ignored;
                if ((spec->fwd_expr && !tkm_eval_math_expr_w(spec->fwd_expr, probes[p], w_probe, spec->default_fval, &ignored)) ||
                    (spec->bwd_expr && !tkm_eval_math_expr_w(spec->bwd_expr, probes[p], w_probe, spec->default_fval, &ignored)) ||
                    (spec->bwd_w_expr && !tkm_eval_math_expr_w(spec->bwd_w_expr, probes[p], w_probe, spec->default_fval, &ignored))) {
                    fprintf(stderr, "[Registry Error] Operator '%s' has an invalid math expression.\n", spec->dsl_name);
                    errors++;
                    break;
                }
            }
        }
    }
    return errors;
}
