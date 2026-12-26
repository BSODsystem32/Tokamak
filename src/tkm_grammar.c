// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/*
 * src/tkm_grammar.c -- Standalone Pure-C EBNF & JSON Schema Constrained Decoding Engine
 *   Optional companion module (NOT linked into libtkm core).
 *   Features:
 *     - Byte-level pushdown automaton supporting full EBNF rules, string literals,
 *       negated/ranged byte character classes, grouping (...), and ?, *, + quantifiers
 *     - OpenAI response_format compiler: json_object and json_schema (object, properties,
 *       required, additionalProperties, array, items, minItems/maxItems, string, integer,
 *       number, boolean, null, enum, const, anyOf/oneOf, $defs/$ref)
 *     - Vocabulary Byte-Trie + Self-Loop Subtree Pruning + 64-entry state-hash LRU cache
 */
#include "tkm_grammar.h"
#include <ctype.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
   Dynamic String Builder (Zero -Wformat-truncation Risk)
   ========================================================================= */
typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} GramStrBuf;

static int gsb_init(GramStrBuf *b, size_t init_cap) {
    b->data = (char*)malloc(init_cap > 0 ? init_cap : 1024);
    if (!b->data) return 0;
    b->len = 0;
    b->cap = init_cap > 0 ? init_cap : 1024;
    b->data[0] = '\0';
    return 1;
}

static void gsb_free(GramStrBuf *b) {
    if (b && b->data) {
        free(b->data);
        b->data = NULL;
    }
}

static int gsb_append_n(GramStrBuf *b, const char *s, size_t n) {
    if (!b || (!s && n > 0)) return 0;
    if (b->len + n + 1 > b->cap) {
        size_t ncap = b->cap ? b->cap * 2 : 1024;
        while (ncap < b->len + n + 1) ncap *= 2;
        char *nb = (char*)realloc(b->data, ncap);
        if (!nb) return 0;
        b->data = nb;
        b->cap = ncap;
    }
    if (n > 0) memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
    return 1;
}

static int gsb_append(GramStrBuf *b, const char *s) {
    return s ? gsb_append_n(b, s, strlen(s)) : 1;
}

static int gsb_appendf(GramStrBuf *b, const char *fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need < 0) { va_end(ap2); return 0; }
    if (b->len + (size_t)need + 1 > b->cap) {
        size_t ncap = b->cap ? b->cap * 2 : 1024;
        while (ncap < b->len + (size_t)need + 1) ncap *= 2;
        char *nb = (char*)realloc(b->data, ncap);
        if (!nb) { va_end(ap2); return 0; }
        b->data = nb;
        b->cap = ncap;
    }
    vsnprintf(b->data + b->len, (size_t)need + 1, fmt, ap2);
    va_end(ap2);
    b->len += (size_t)need;
    return 1;
}

/* =========================================================================
   EBNF IR & Byte Pushdown Automaton
   ========================================================================= */
#define TKM_GRAM_MAX_FRAMES  48
#define TKM_GRAM_MAX_STACKS  256
#define TKM_GRAM_LRU_SLOTS   64

typedef enum {
    GELEM_BYTE_CLASS = 0,
    GELEM_NONTERM    = 1
} GramElemKind;

typedef struct {
    GramElemKind kind;
    uint32_t     char_bits[8];
    int          rule_id;
} GramElem;

typedef struct {
    GramElem *elems;
    int       num_elems;
    int       cap_elems;
} GramAlt;

typedef struct {
    char     name[64];
    GramAlt *alts;
    int      num_alts;
    int      cap_alts;
} GramRule;

typedef struct {
    uint16_t rule_id;
    uint16_t alt_id;
    uint16_t elem_id;
} GramFrame;

typedef struct {
    uint16_t  len;
    GramFrame frames[TKM_GRAM_MAX_FRAMES];
} GramStack;

typedef struct {
    int       n_stacks;
    int       complete;
    uint64_t  hash;
    GramStack stacks[TKM_GRAM_MAX_STACKS];
} GramState;

typedef struct {
    uint8_t  byte;
    uint32_t child;
} TrieEdge;

typedef struct {
    uint32_t child_mask[8];
    uint32_t subtree_byte_union[8];
    uint32_t edge_off;
    uint32_t sub_off;
    uint32_t sub_cnt;
    uint16_t edge_cnt;
    uint16_t leaf_cnt;
} TrieNode;

struct TkmVocabTrie {
    int       vocab_size;
    int       max_tok_bytes;
    TrieNode *nodes;
    uint32_t  num_nodes;
    TrieEdge *edges;
    uint32_t  num_edges;
    int32_t  *subtree_toks;
    uint32_t  num_toks;
};

typedef struct {
    uint64_t  state_hash;
    int       complete;
    uint64_t  last_use;
    uint32_t *bits;
} GramLruSlot;

struct TkmGrammar {
    const TkmTokenizer *tok;
    const TkmVocabTrie *trie;
    TkmVocabTrie       *owned_trie;
    int                 vocab_size;
    int                 mask_words;

    GramRule           *rules;
    int                 num_rules;
    int                 cap_rules;
    int                 next_aux_id;

    GramState           cur_state;
    GramState          *depth_states;
    int                 depth_cap;
    int32_t             eos_id;

    GramLruSlot         lru[TKM_GRAM_LRU_SLOTS];
    uint64_t            lru_clock;
};

static int gram_find_or_add_rule(TkmGrammar *g, const char *name) {
    for (int i = 0; i < g->num_rules; i++) {
        if (!strcmp(g->rules[i].name, name)) return i;
    }
    if (g->num_rules >= g->cap_rules) {
        int ncap = g->cap_rules ? g->cap_rules * 2 : 32;
        GramRule *nr = (GramRule*)realloc(g->rules, (size_t)ncap * sizeof(GramRule));
        if (!nr) return -1;
        g->rules = nr;
        g->cap_rules = ncap;
    }
    int idx = g->num_rules++;
    GramRule *r = &g->rules[idx];
    memset(r, 0, sizeof(*r));
    snprintf(r->name, sizeof(r->name), "%.*s", (int)(sizeof(r->name) - 1), name);
    return idx;
}

static int gram_rule_add_alt(GramRule *r) {
    if (r->num_alts >= r->cap_alts) {
        int ncap = r->cap_alts ? r->cap_alts * 2 : 4;
        GramAlt *na = (GramAlt*)realloc(r->alts, (size_t)ncap * sizeof(GramAlt));
        if (!na) return -1;
        r->alts = na;
        r->cap_alts = ncap;
    }
    int idx = r->num_alts++;
    memset(&r->alts[idx], 0, sizeof(GramAlt));
    return idx;
}

static int gram_alt_add_elem(GramAlt *a, const GramElem *e) {
    if (a->num_elems >= a->cap_elems) {
        int ncap = a->cap_elems ? a->cap_elems * 2 : 8;
        GramElem *ne = (GramElem*)realloc(a->elems, (size_t)ncap * sizeof(GramElem));
        if (!ne) return 0;
        a->elems = ne;
        a->cap_elems = ncap;
    }
    a->elems[a->num_elems++] = *e;
    return 1;
}

/* =========================================================================
   EBNF Parser (Recursive Descent)
   ========================================================================= */
typedef struct {
    TkmGrammar *g;
    const char *p;
    const char *end;
} EbnfCur;

static void ebnf_skip_ws(EbnfCur *c, int stop_at_newline) {
    while (c->p < c->end) {
        unsigned char ch = (unsigned char)*c->p;
        if (ch == '\n' || ch == '\r') {
            if (stop_at_newline) break;
            c->p++;
            continue;
        }
        if (ch == ' ' || ch == '\t') {
            c->p++;
            continue;
        }
        if (ch == '#') {
            while (c->p < c->end && *c->p != '\n' && *c->p != '\r') c->p++;
            continue;
        }
        break;
    }
}

static int ebnf_is_ident_start(unsigned char ch) {
    return (isalpha(ch) || ch == '_');
}

static int ebnf_is_ident_char(unsigned char ch) {
    return (isalnum(ch) || ch == '_' || ch == '-');
}

static void ebnf_skip_ws_multiline_if_cont(EbnfCur *c) {
    for (;;) {
        ebnf_skip_ws(c, 1);
        if (c->p >= c->end) break;
        if (*c->p == '\n' || *c->p == '\r') {
            const char *save = c->p;
            while (save < c->end && (*save == ' ' || *save == '\t' || *save == '\r' || *save == '\n')) save++;
            while (save < c->end && *save == '#') {
                while (save < c->end && *save != '\n' && *save != '\r') save++;
                while (save < c->end && (*save == ' ' || *save == '\t' || *save == '\r' || *save == '\n')) save++;
            }
            if (save >= c->end) { c->p = save; break; }
            /* Look ahead for "<ident> ::=" starting a new rule */
            if (ebnf_is_ident_start((unsigned char)*save)) {
                const char *q = save + 1;
                while (q < c->end && ebnf_is_ident_char((unsigned char)*q)) q++;
                while (q < c->end && (*q == ' ' || *q == '\t')) q++;
                if (q + 3 <= c->end && q[0] == ':' && q[1] == ':' && q[2] == '=') {
                    break;
                }
            }
            c->p = save;
            continue;
        }
        break;
    }
}

static int ebnf_hex_val(char ch) {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
    if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
    return -1;
}

static int ebnf_parse_char_escape(EbnfCur *c, uint8_t *out_byte) {
    if (c->p >= c->end) return 0;
    char ch = *c->p++;
    if (ch != '\\') {
        *out_byte = (uint8_t)ch;
        return 1;
    }
    if (c->p >= c->end) return 0;
    char e = *c->p++;
    switch (e) {
        case 'n':  *out_byte = '\n'; return 1;
        case 'r':  *out_byte = '\r'; return 1;
        case 't':  *out_byte = '\t'; return 1;
        case 'b':  *out_byte = '\b'; return 1;
        case 'f':  *out_byte = '\f'; return 1;
        case '\\': *out_byte = '\\'; return 1;
        case '"':  *out_byte = '"';  return 1;
        case ']':  *out_byte = ']';  return 1;
        case '[':  *out_byte = '[';  return 1;
        case '-':  *out_byte = '-';  return 1;
        case 'x': {
            if (c->p + 2 <= c->end) {
                int h1 = ebnf_hex_val(c->p[0]);
                int h2 = ebnf_hex_val(c->p[1]);
                if (h1 >= 0 && h2 >= 0) {
                    c->p += 2;
                    *out_byte = (uint8_t)((h1 << 4) | h2);
                    return 1;
                }
            }
            *out_byte = 'x';
            return 1;
        }
        default: *out_byte = (uint8_t)e; return 1;
    }
}

static int ebnf_parse_expr_into_rule(EbnfCur *c, int rule_id, int depth);

static int ebnf_parse_seq(EbnfCur *c, GramAlt *alt, int depth) {
    if (depth > 64) return 0;
    TkmGrammar *g = c->g;
    for (;;) {
        ebnf_skip_ws_multiline_if_cont(c);
        if (c->p >= c->end) break;
        char ch = *c->p;
        if (ch == '|' || ch == ')' || ch == ';' || ch == '\n' || ch == '\r') break;

        if (ch == '"') {
            c->p++;
            GramAlt seq_tmp;
            memset(&seq_tmp, 0, sizeof(seq_tmp));
            while (c->p < c->end && *c->p != '"') {
                uint8_t b = 0;
                if (!ebnf_parse_char_escape(c, &b)) { free(seq_tmp.elems); return 0; }
                GramElem e;
                memset(&e, 0, sizeof(e));
                e.kind = GELEM_BYTE_CLASS;
                e.char_bits[b >> 5] |= (1u << (b & 31));
                gram_alt_add_elem(&seq_tmp, &e);
            }
            if (c->p >= c->end || *c->p != '"') { free(seq_tmp.elems); return 0; }
            c->p++;

            ebnf_skip_ws(c, 1);
            char quant = (c->p < c->end && (*c->p == '?' || *c->p == '*' || *c->p == '+')) ? *c->p : '\0';
            if (quant && seq_tmp.num_elems > 0) {
                c->p++;
                char aux_name[64];
                snprintf(aux_name, sizeof(aux_name), "__aux_%d", g->next_aux_id++);
                int aux_id = gram_find_or_add_rule(g, aux_name);
                if (aux_id < 0) { free(seq_tmp.elems); return 0; }
                int a0 = gram_rule_add_alt(&g->rules[aux_id]);
                for (int i = 0; i < seq_tmp.num_elems; i++) {
                    gram_alt_add_elem(&g->rules[aux_id].alts[a0], &seq_tmp.elems[i]);
                }
                if (quant == '*') {
                    GramElem self_e; memset(&self_e, 0, sizeof(self_e));
                    self_e.kind = GELEM_NONTERM; self_e.rule_id = aux_id;
                    gram_alt_add_elem(&g->rules[aux_id].alts[a0], &self_e);
                    gram_rule_add_alt(&g->rules[aux_id]); /* empty alt */
                } else if (quant == '+') {
                    int a1 = gram_rule_add_alt(&g->rules[aux_id]);
                    for (int i = 0; i < seq_tmp.num_elems; i++) {
                        gram_alt_add_elem(&g->rules[aux_id].alts[a1], &seq_tmp.elems[i]);
                    }
                    GramElem self_e; memset(&self_e, 0, sizeof(self_e));
                    self_e.kind = GELEM_NONTERM; self_e.rule_id = aux_id;
                    gram_alt_add_elem(&g->rules[aux_id].alts[a1], &self_e);
                } else {
                    gram_rule_add_alt(&g->rules[aux_id]); /* empty alt for '?' */
                }
                GramElem ref_e; memset(&ref_e, 0, sizeof(ref_e));
                ref_e.kind = GELEM_NONTERM; ref_e.rule_id = aux_id;
                gram_alt_add_elem(alt, &ref_e);
            } else {
                if (quant) c->p++;
                for (int i = 0; i < seq_tmp.num_elems; i++) {
                    gram_alt_add_elem(alt, &seq_tmp.elems[i]);
                }
            }
            free(seq_tmp.elems);
            continue;
        }

        GramElem atom;
        memset(&atom, 0, sizeof(atom));
        if (ch == '[') {
            c->p++;
            int neg = 0;
            if (c->p < c->end && *c->p == '^') { neg = 1; c->p++; }
            atom.kind = GELEM_BYTE_CLASS;
            while (c->p < c->end && *c->p != ']') {
                uint8_t b1 = 0;
                if (!ebnf_parse_char_escape(c, &b1)) return 0;
                if (c->p + 1 < c->end && c->p[0] == '-' && c->p[1] != ']') {
                    c->p++;
                    uint8_t b2 = 0;
                    if (!ebnf_parse_char_escape(c, &b2)) return 0;
                    uint8_t lo = (b1 <= b2) ? b1 : b2;
                    uint8_t hi = (b1 <= b2) ? b2 : b1;
                    for (int b = (int)lo; b <= (int)hi; b++) {
                        atom.char_bits[b >> 5] |= (1u << (b & 31));
                    }
                } else {
                    atom.char_bits[b1 >> 5] |= (1u << (b1 & 31));
                }
            }
            if (c->p >= c->end || *c->p != ']') return 0;
            c->p++;
            if (neg) {
                for (int w = 0; w < 8; w++) atom.char_bits[w] = ~atom.char_bits[w];
            }
        } else if (ch == '(') {
            c->p++;
            char sub_name[64];
            snprintf(sub_name, sizeof(sub_name), "__grp_%d", g->next_aux_id++);
            int sub_id = gram_find_or_add_rule(g, sub_name);
            if (sub_id < 0 || !ebnf_parse_expr_into_rule(c, sub_id, depth + 1)) return 0;
            ebnf_skip_ws(c, 0);
            if (c->p >= c->end || *c->p != ')') return 0;
            c->p++;
            atom.kind = GELEM_NONTERM;
            atom.rule_id = sub_id;
        } else if (ebnf_is_ident_start((unsigned char)ch)) {
            const char *start = c->p++;
            while (c->p < c->end && ebnf_is_ident_char((unsigned char)*c->p)) c->p++;
            size_t len = (size_t)(c->p - start);
            char rname[64];
            size_t cp = (len < sizeof(rname) - 1) ? len : (sizeof(rname) - 1);
            memcpy(rname, start, cp);
            rname[cp] = '\0';
            int rid = gram_find_or_add_rule(g, rname);
            if (rid < 0) return 0;
            atom.kind = GELEM_NONTERM;
            atom.rule_id = rid;
        } else {
            return 0;
        }

        ebnf_skip_ws(c, 1);
        if (c->p < c->end && (*c->p == '?' || *c->p == '*' || *c->p == '+')) {
            char quant = *c->p++;
            char aux_name[64];
            snprintf(aux_name, sizeof(aux_name), "__aux_%d", g->next_aux_id++);
            int aux_id = gram_find_or_add_rule(g, aux_name);
            if (aux_id < 0) return 0;
            int a0 = gram_rule_add_alt(&g->rules[aux_id]);
            gram_alt_add_elem(&g->rules[aux_id].alts[a0], &atom);
            if (quant == '*') {
                GramElem self_e; memset(&self_e, 0, sizeof(self_e));
                self_e.kind = GELEM_NONTERM; self_e.rule_id = aux_id;
                gram_alt_add_elem(&g->rules[aux_id].alts[a0], &self_e);
                gram_rule_add_alt(&g->rules[aux_id]);
            } else if (quant == '+') {
                int a1 = gram_rule_add_alt(&g->rules[aux_id]);
                gram_alt_add_elem(&g->rules[aux_id].alts[a1], &atom);
                GramElem self_e; memset(&self_e, 0, sizeof(self_e));
                self_e.kind = GELEM_NONTERM; self_e.rule_id = aux_id;
                gram_alt_add_elem(&g->rules[aux_id].alts[a1], &self_e);
            } else {
                gram_rule_add_alt(&g->rules[aux_id]);
            }
            GramElem ref_e; memset(&ref_e, 0, sizeof(ref_e));
            ref_e.kind = GELEM_NONTERM; ref_e.rule_id = aux_id;
            gram_alt_add_elem(alt, &ref_e);
        } else {
            gram_alt_add_elem(alt, &atom);
        }
    }
    return 1;
}

static int ebnf_parse_expr_into_rule(EbnfCur *c, int rule_id, int depth) {
    if (depth > 64) return 0;
    for (;;) {
        int alt_id = gram_rule_add_alt(&c->g->rules[rule_id]);
        if (alt_id < 0) return 0;
        GramAlt *alt = &c->g->rules[rule_id].alts[alt_id];
        if (!ebnf_parse_seq(c, alt, depth)) return 0;
        ebnf_skip_ws_multiline_if_cont(c);
        if (c->p < c->end && *c->p == '|') {
            c->p++;
            continue;
        }
        break;
    }
    return 1;
}

static int ebnf_parse_all(TkmGrammar *g, const char *text) {
    EbnfCur cur;
    cur.g   = g;
    cur.p   = text;
    cur.end = text + strlen(text);
    for (;;) {
        ebnf_skip_ws(&cur, 0);
        if (cur.p >= cur.end) break;
        if (*cur.p == ';') { cur.p++; continue; }
        if (!ebnf_is_ident_start((unsigned char)*cur.p)) return 0;
        const char *start = cur.p++;
        while (cur.p < cur.end && ebnf_is_ident_char((unsigned char)*cur.p)) cur.p++;
        size_t len = (size_t)(cur.p - start);
        char rname[64];
        size_t cp = (len < sizeof(rname) - 1) ? len : (sizeof(rname) - 1);
        memcpy(rname, start, cp);
        rname[cp] = '\0';

        ebnf_skip_ws(&cur, 1);
        if (cur.p + 3 > cur.end || cur.p[0] != ':' || cur.p[1] != ':' || cur.p[2] != '=') return 0;
        cur.p += 3;

        int rid = gram_find_or_add_rule(g, rname);
        if (rid < 0) return 0;
        if (!ebnf_parse_expr_into_rule(&cur, rid, 0)) return 0;
        ebnf_skip_ws(&cur, 1);
        if (cur.p < cur.end && *cur.p == ';') cur.p++;
    }
    if (g->num_rules == 0) return 0;
    for (int i = 0; i < g->num_rules; i++) {
        if (g->rules[i].num_alts == 0) return 0;
    }
    return 1;
}

/* =========================================================================
   Pushdown Automaton State Expansion & Step
   ========================================================================= */
static uint64_t gram_hash_stack(const GramStack *st) {
    uint64_t h = 14695981039346656037ULL;
    h ^= (uint64_t)st->len;
    h *= 1099511628211ULL;
    for (int i = 0; i < st->len; i++) {
        uint64_t packed = ((uint64_t)st->frames[i].rule_id << 32) |
                          ((uint64_t)st->frames[i].alt_id << 16) |
                          (uint64_t)st->frames[i].elem_id;
        h ^= packed;
        h *= 1099511628211ULL;
    }
    return h;
}

static int gram_stack_eq(const GramStack *a, const GramStack *b) {
    if (a->len != b->len) return 0;
    return memcmp(a->frames, b->frames, (size_t)a->len * sizeof(GramFrame)) == 0;
}

static void gram_state_finalize_hash(GramState *s) {
    /* Insertion sort stacks for canonical permutation-invariant hashing */
    for (int i = 1; i < s->n_stacks; i++) {
        GramStack key = s->stacks[i];
        int j = i - 1;
        while (j >= 0 && gram_stack_eq(&s->stacks[j], &key) == 0 &&
               gram_hash_stack(&s->stacks[j]) > gram_hash_stack(&key)) {
            s->stacks[j + 1] = s->stacks[j];
            j--;
        }
        s->stacks[j + 1] = key;
    }
    uint64_t h = 14695981039346656037ULL;
    h ^= (uint64_t)s->complete;
    h *= 1099511628211ULL;
    h ^= (uint64_t)s->n_stacks;
    h *= 1099511628211ULL;
    for (int i = 0; i < s->n_stacks; i++) {
        h ^= gram_hash_stack(&s->stacks[i]);
        h *= 1099511628211ULL;
    }
    s->hash = h;
}

static void gram_state_push_unique(GramState *dst, const GramStack *st) {
    if (st->len == 0) {
        dst->complete = 1;
        return;
    }
    for (int i = 0; i < dst->n_stacks; i++) {
        if (gram_stack_eq(&dst->stacks[i], st)) return;
    }
    if (dst->n_stacks < TKM_GRAM_MAX_STACKS) {
        dst->stacks[dst->n_stacks++] = *st;
    }
}

typedef struct {
    GramStack items[512];
    int       count;
} GramWorkQueue;

static void gram_wq_push(GramWorkQueue *wq, const GramStack *st) {
    for (int i = 0; i < wq->count; i++) {
        if (gram_stack_eq(&wq->items[i], st)) return;
    }
    if (wq->count < 512) wq->items[wq->count++] = *st;
}

static void gram_state_copy(GramState *dst, const GramState *src) {
    dst->n_stacks = src->n_stacks;
    dst->complete = src->complete;
    dst->hash     = src->hash;
    if (src->n_stacks > 0) {
        memcpy(dst->stacks, src->stacks, (size_t)src->n_stacks * sizeof(GramStack));
    }
}

static void gram_expand_state(const TkmGrammar *g, GramState *s) {
    GramWorkQueue wq;
    wq.count = 0;
    for (int i = 0; i < s->n_stacks; i++) gram_wq_push(&wq, &s->stacks[i]);

    s->n_stacks = 0;
    s->complete = 0;

    for (int wi = 0; wi < wq.count; wi++) {
        GramStack st = wq.items[wi];
        if (st.len == 0) {
            s->complete = 1;
            continue;
        }
        GramFrame top = st.frames[st.len - 1];
        const GramRule *r = &g->rules[top.rule_id];
        const GramAlt  *a = &r->alts[top.alt_id];
        if ((int)top.elem_id >= a->num_elems) {
            st.len--;
            if (st.len == 0) {
                s->complete = 1;
            } else {
                st.frames[st.len - 1].elem_id++;
                gram_wq_push(&wq, &st);
            }
            continue;
        }
        const GramElem *el = &a->elems[top.elem_id];
        if (el->kind == GELEM_NONTERM) {
            int sub_rid = el->rule_id;
            const GramRule *sr = &g->rules[sub_rid];
            int is_tail = ((int)top.elem_id + 1 == a->num_elems);
            if (!is_tail && st.len >= TKM_GRAM_MAX_FRAMES) continue;
            /* Guard direct left-recursive epsilon loops */
            int self_cnt = 0;
            for (int k = 0; k < st.len; k++) {
                if (st.frames[k].rule_id == (uint16_t)sub_rid &&
                    st.frames[k].elem_id == 0) {
                    self_cnt++;
                }
            }
            if (!is_tail && self_cnt >= 2) continue;
            for (int ai = 0; ai < sr->num_alts; ai++) {
                GramStack nst = st;
                if (is_tail) {
                    nst.frames[nst.len - 1].rule_id = (uint16_t)sub_rid;
                    nst.frames[nst.len - 1].alt_id  = (uint16_t)ai;
                    nst.frames[nst.len - 1].elem_id = 0;
                } else {
                    nst.frames[nst.len].rule_id = (uint16_t)sub_rid;
                    nst.frames[nst.len].alt_id  = (uint16_t)ai;
                    nst.frames[nst.len].elem_id = 0;
                    nst.len++;
                }
                gram_wq_push(&wq, &nst);
            }
        } else {
            gram_state_push_unique(s, &st);
        }
    }
    gram_state_finalize_hash(s);
}

static void gram_step_byte(const TkmGrammar *g, const GramState *src, uint8_t b, GramState *dst) {
    dst->n_stacks = 0;
    dst->complete = 0;
    uint32_t bit = (1u << (b & 31));
    int w = b >> 5;
    for (int i = 0; i < src->n_stacks; i++) {
        const GramStack *st = &src->stacks[i];
        if (st->len == 0) continue;
        GramFrame top = st->frames[st->len - 1];
        const GramElem *el = &g->rules[top.rule_id].alts[top.alt_id].elems[top.elem_id];
        if (el->kind == GELEM_BYTE_CLASS && (el->char_bits[w] & bit)) {
            if (dst->n_stacks < TKM_GRAM_MAX_STACKS) {
                GramStack nst = *st;
                nst.frames[nst.len - 1].elem_id++;
                dst->stacks[dst->n_stacks++] = nst;
            }
        }
    }
    if (dst->n_stacks > 0) gram_expand_state(g, dst);
    else dst->hash = 0;
}

static int gram_state_eq(const GramState *a, const GramState *b) {
    if (a->n_stacks != b->n_stacks || a->complete != b->complete || a->hash != b->hash) return 0;
    for (int i = 0; i < a->n_stacks; i++) {
        if (!gram_stack_eq(&a->stacks[i], &b->stacks[i])) return 0;
    }
    return 1;
}

static void gram_state_allowed_bytes(const TkmGrammar *g, const GramState *s, uint32_t out_mask[8]) {
    memset(out_mask, 0, 8 * sizeof(uint32_t));
    for (int i = 0; i < s->n_stacks; i++) {
        const GramStack *st = &s->stacks[i];
        if (st->len == 0) continue;
        GramFrame top = st->frames[st->len - 1];
        const GramElem *el = &g->rules[top.rule_id].alts[top.alt_id].elems[top.elem_id];
        if (el->kind == GELEM_BYTE_CLASS) {
            for (int w = 0; w < 8; w++) out_mask[w] |= el->char_bits[w];
        }
    }
}

/* =========================================================================
   Vocabulary Byte-Trie Builder & Self-Loop Pruning DFS (v9.0.0)
   ========================================================================= */
typedef struct {
    uint32_t child;
    uint32_t next_edge;
    uint8_t  byte;
} TrieBuildEdge;

typedef struct {
    int32_t  tok_id;
    uint32_t next_tok;
} TrieBuildLeaf;

typedef struct {
    uint32_t first_edge;
    uint32_t first_leaf;
    uint16_t edge_cnt;
    uint16_t leaf_cnt;
} TrieBuildNode;

typedef struct {
    TrieBuildNode *nodes;
    uint32_t       n_nodes, cap_nodes;
    TrieBuildEdge *edges;
    uint32_t       n_edges, cap_edges;
    TrieBuildLeaf *leaves;
    uint32_t       n_leaves, cap_leaves;
} TrieBuildCtx;

static uint32_t tbc_new_node(TrieBuildCtx *ctx) {
    if (ctx->n_nodes >= ctx->cap_nodes) {
        uint32_t nc = ctx->cap_nodes ? ctx->cap_nodes * 2u : 4096u;
        TrieBuildNode *nn = (TrieBuildNode*)realloc(ctx->nodes, (size_t)nc * sizeof(TrieBuildNode));
        if (!nn) return UINT32_MAX;
        ctx->nodes = nn;
        ctx->cap_nodes = nc;
    }
    uint32_t id = ctx->n_nodes++;
    ctx->nodes[id].first_edge = UINT32_MAX;
    ctx->nodes[id].first_leaf = UINT32_MAX;
    ctx->nodes[id].edge_cnt   = 0;
    ctx->nodes[id].leaf_cnt   = 0;
    return id;
}

static uint32_t tbc_find_or_add_child(TrieBuildCtx *ctx, uint32_t u, uint8_t b) {
    for (uint32_t ei = ctx->nodes[u].first_edge; ei != UINT32_MAX; ei = ctx->edges[ei].next_edge) {
        if (ctx->edges[ei].byte == b) return ctx->edges[ei].child;
    }
    uint32_t ch = tbc_new_node(ctx);
    if (ch == UINT32_MAX) return UINT32_MAX;
    if (ctx->n_edges >= ctx->cap_edges) {
        uint32_t nc = ctx->cap_edges ? ctx->cap_edges * 2u : 4096u;
        TrieBuildEdge *ne = (TrieBuildEdge*)realloc(ctx->edges, (size_t)nc * sizeof(TrieBuildEdge));
        if (!ne) return UINT32_MAX;
        ctx->edges = ne;
        ctx->cap_edges = nc;
    }
    uint32_t ei = ctx->n_edges++;
    ctx->edges[ei].byte      = b;
    ctx->edges[ei].child     = ch;
    ctx->edges[ei].next_edge = ctx->nodes[u].first_edge;
    ctx->nodes[u].first_edge = ei;
    ctx->nodes[u].edge_cnt++;
    return ch;
}

static int tbc_add_leaf(TrieBuildCtx *ctx, uint32_t u, int32_t tok_id) {
    if (ctx->n_leaves >= ctx->cap_leaves) {
        uint32_t nc = ctx->cap_leaves ? ctx->cap_leaves * 2u : 4096u;
        TrieBuildLeaf *nl = (TrieBuildLeaf*)realloc(ctx->leaves, (size_t)nc * sizeof(TrieBuildLeaf));
        if (!nl) return 0;
        ctx->leaves = nl;
        ctx->cap_leaves = nc;
    }
    uint32_t li = ctx->n_leaves++;
    ctx->leaves[li].tok_id   = tok_id;
    ctx->leaves[li].next_tok = ctx->nodes[u].first_leaf;
    ctx->nodes[u].first_leaf = li;
    ctx->nodes[u].leaf_cnt++;
    return 1;
}

static int trie_edge_cmp(const void *a, const void *b) {
    const TrieEdge *ea = (const TrieEdge*)a;
    const TrieEdge *eb = (const TrieEdge*)b;
    return (int)ea->byte - (int)eb->byte;
}

static void trie_flatten_dfs(const TrieBuildCtx *ctx, TkmVocabTrie *t, uint32_t src_u, uint32_t dst_u) {
    const TrieBuildNode *bn = &ctx->nodes[src_u];
    TrieNode *tn = &t->nodes[dst_u];
    memset(tn, 0, sizeof(*tn));

    tn->sub_off  = t->num_toks;
    tn->leaf_cnt = bn->leaf_cnt;
    for (uint32_t li = bn->first_leaf; li != UINT32_MAX; li = ctx->leaves[li].next_tok) {
        t->subtree_toks[t->num_toks++] = ctx->leaves[li].tok_id;
    }

    tn->edge_off = t->num_edges;
    tn->edge_cnt = bn->edge_cnt;
    t->num_edges += bn->edge_cnt;

    uint32_t e_idx = tn->edge_off;
    for (uint32_t ei = bn->first_edge; ei != UINT32_MAX; ei = ctx->edges[ei].next_edge) {
        uint8_t b = ctx->edges[ei].byte;
        t->edges[e_idx].byte  = b;
        t->edges[e_idx].child = ctx->edges[ei].child; /* Temporarily store src child id */
        tn->child_mask[b >> 5] |= (1u << (b & 31));
        tn->subtree_byte_union[b >> 5] |= (1u << (b & 31));
        e_idx++;
    }
    if (tn->edge_cnt > 1) {
        qsort(&t->edges[tn->edge_off], tn->edge_cnt, sizeof(TrieEdge), trie_edge_cmp);
    }
    for (uint16_t k = 0; k < tn->edge_cnt; k++) {
        uint32_t src_c = t->edges[tn->edge_off + k].child;
        uint32_t dst_c = t->num_nodes++;
        t->edges[tn->edge_off + k].child = dst_c;
        trie_flatten_dfs(ctx, t, src_c, dst_c);
        for (int w = 0; w < 8; w++) {
            tn->subtree_byte_union[w] |= t->nodes[dst_c].subtree_byte_union[w];
        }
    }
    tn->sub_cnt = t->num_toks - tn->sub_off;
}

TkmVocabTrie *tkm_vocab_trie_build(const TkmTokenizer *tok) {
    if (!tok) return NULL;
    int V = tkm_tokenizer_vocab_size(tok);
    if (V <= 0) return NULL;

    TrieBuildCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    if (tbc_new_node(&ctx) == UINT32_MAX) return NULL; /* Root = 0 */

    int max_len = 1;
    int32_t tok_total = 0;
    for (int32_t id = 0; id < V; id++) {
        if (tkm_tokenizer_is_special(tok, id)) continue;
        size_t blen = 0;
        const uint8_t *bytes = tkm_tokenizer_token_bytes(tok, id, &blen);
        if (!bytes || blen == 0) continue;
        if ((int)blen > max_len) max_len = (int)blen;
        uint32_t u = 0;
        for (size_t k = 0; k < blen; k++) {
            u = tbc_find_or_add_child(&ctx, u, bytes[k]);
            if (u == UINT32_MAX) {
                free(ctx.nodes); free(ctx.edges); free(ctx.leaves);
                return NULL;
            }
        }
        if (!tbc_add_leaf(&ctx, u, id)) {
            free(ctx.nodes); free(ctx.edges); free(ctx.leaves);
            return NULL;
        }
        tok_total++;
    }

    TkmVocabTrie *t = (TkmVocabTrie*)calloc(1, sizeof(TkmVocabTrie));
    if (!t) {
        free(ctx.nodes); free(ctx.edges); free(ctx.leaves);
        return NULL;
    }
    t->vocab_size    = V;
    t->max_tok_bytes = max_len;
    t->nodes         = (TrieNode*)malloc((size_t)ctx.n_nodes * sizeof(TrieNode));
    t->edges         = (TrieEdge*)malloc((size_t)(ctx.n_edges > 0 ? ctx.n_edges : 1u) * sizeof(TrieEdge));
    t->subtree_toks  = (int32_t*)malloc((size_t)(tok_total > 0 ? tok_total : 1) * sizeof(int32_t));
    if (!t->nodes || !t->edges || !t->subtree_toks) {
        free(ctx.nodes); free(ctx.edges); free(ctx.leaves);
        tkm_vocab_trie_free(t);
        return NULL;
    }

    t->num_nodes = 1; /* Root at 0 */
    t->num_edges = 0;
    t->num_toks  = 0;
    trie_flatten_dfs(&ctx, t, 0, 0);

    free(ctx.nodes);
    free(ctx.edges);
    free(ctx.leaves);
    return t;
}

void tkm_vocab_trie_free(TkmVocabTrie *trie) {
    if (!trie) return;
    free(trie->nodes);
    free(trie->edges);
    free(trie->subtree_toks);
    free(trie);
}

static void gram_trie_dfs(const TkmGrammar *g, uint32_t node_id, int depth,
                          const GramState *st, const uint32_t *active_self_mask,
                          uint32_t *lbits) {
    const TkmVocabTrie *t = g->trie;
    const TrieNode *u = &t->nodes[node_id];

    if (st->n_stacks == 0) {
        if (st->complete && node_id != 0) {
            const int32_t *lt = &t->subtree_toks[u->sub_off];
            for (uint16_t k = 0; k < u->leaf_cnt; k++) {
                int32_t id = lt[k];
                lbits[id >> 5] |= (1u << (id & 31));
            }
        }
        return;
    }

    if (active_self_mask) {
        int covered = 1;
        for (int w = 0; w < 8; w++) {
            if ((u->subtree_byte_union[w] & ~active_self_mask[w]) != 0u) {
                covered = 0;
                break;
            }
        }
        if (covered) {
            const int32_t *stoks = &t->subtree_toks[u->sub_off];
            for (uint32_t k = 0; k < u->sub_cnt; k++) {
                int32_t id = stoks[k];
                lbits[id >> 5] |= (1u << (id & 31));
            }
            return;
        }
    }

    if (node_id != 0 && u->leaf_cnt > 0) {
        const int32_t *lt = &t->subtree_toks[u->sub_off];
        for (uint16_t k = 0; k < u->leaf_cnt; k++) {
            int32_t id = lt[k];
            lbits[id >> 5] |= (1u << (id & 31));
        }
    }

    if (u->edge_cnt == 0 || depth >= g->trie->max_tok_bytes) return;

    uint32_t st_allowed[8];
    gram_state_allowed_bytes(g, st, st_allowed);

    uint32_t local_self[8];
    const uint32_t *self_mask = active_self_mask;
    if (!self_mask && u->sub_cnt >= 128u) {
        int cand_cnt = 0;
        for (int w = 0; w < 8; w++) {
            uint32_t x = u->subtree_byte_union[w] & st_allowed[w];
            while (x) { cand_cnt++; x &= x - 1u; }
        }
        if (cand_cnt >= 4) {
            memset(local_self, 0, sizeof(local_self));
            int any_self = 0;
            GramState *probe = &g->depth_states[g->trie->max_tok_bytes + 2];
            for (int w = 0; w < 8; w++) {
                uint32_t cand = u->subtree_byte_union[w] & st_allowed[w];
                while (cand) {
                    int bit = 0;
                    uint32_t tmp = cand;
                    while ((tmp & 1u) == 0u) { tmp >>= 1; bit++; }
                    uint8_t b = (uint8_t)((w << 5) | bit);
                    gram_step_byte(g, st, b, probe);
                    if (gram_state_eq(probe, st)) {
                        local_self[w] |= (1u << bit);
                        any_self = 1;
                    }
                    cand &= cand - 1u;
                }
            }
            if (any_self) {
                self_mask = local_self;
                int covered = 1;
                for (int w = 0; w < 8; w++) {
                    if ((u->subtree_byte_union[w] & ~self_mask[w]) != 0u) {
                        covered = 0;
                        break;
                    }
                }
                if (covered) {
                    const int32_t *stoks = &t->subtree_toks[u->sub_off];
                    for (uint32_t k = 0; k < u->sub_cnt; k++) {
                        int32_t id = stoks[k];
                        lbits[id >> 5] |= (1u << (id & 31));
                    }
                    return;
                }
            }
        }
    }

    GramState *nxt = &g->depth_states[depth + 1];
    const TrieEdge *edges = &t->edges[u->edge_off];
    for (uint16_t ei = 0; ei < u->edge_cnt; ei++) {
        uint8_t b = edges[ei].byte;
        int w = b >> 5;
        uint32_t bm = 1u << (b & 31);
        if ((st_allowed[w] & bm) == 0u) continue;
        if (self_mask && (self_mask[w] & bm) != 0u) {
            gram_trie_dfs(g, edges[ei].child, depth + 1, st, self_mask, lbits);
            continue;
        }
        gram_step_byte(g, st, b, nxt);
        if (nxt->n_stacks > 0 || nxt->complete) {
            const uint32_t *child_self = (self_mask && gram_state_eq(nxt, st)) ? self_mask : NULL;
            gram_trie_dfs(g, edges[ei].child, depth + 1, nxt, child_self, lbits);
        }
    }
}

void tkm_grammar_reset(TkmGrammar *g) {
    if (!g) return;
    memset(&g->cur_state, 0, sizeof(g->cur_state));
    if (g->num_rules <= 0) return;
    int root_id = 0;
    for (int i = 0; i < g->num_rules; i++) {
        if (!strcmp(g->rules[i].name, "root")) { root_id = i; break; }
    }
    for (int ai = 0; ai < g->rules[root_id].num_alts && g->cur_state.n_stacks < TKM_GRAM_MAX_STACKS; ai++) {
        GramStack *st = &g->cur_state.stacks[g->cur_state.n_stacks++];
        st->len = 1;
        st->frames[0].rule_id = (uint16_t)root_id;
        st->frames[0].alt_id  = (uint16_t)ai;
        st->frames[0].elem_id = 0;
    }
    gram_expand_state(g, &g->cur_state);
}

void tkm_grammar_free(TkmGrammar *g) {
    if (!g) return;
    for (int i = 0; i < g->num_rules; i++) {
        for (int a = 0; a < g->rules[i].num_alts; a++) {
            free(g->rules[i].alts[a].elems);
        }
        free(g->rules[i].alts);
    }
    free(g->rules);
    tkm_vocab_trie_free(g->owned_trie);
    free(g->depth_states);
    for (int s = 0; s < TKM_GRAM_LRU_SLOTS; s++) free(g->lru[s].bits);
    free(g);
}

TkmGrammar *tkm_grammar_from_ebnf_with_trie(const TkmTokenizer *tok,
                                            const TkmVocabTrie *shared_trie,
                                            const char *ebnf_text) {
    if (!tok || !ebnf_text || !ebnf_text[0]) return NULL;
    if ((unsigned char)ebnf_text[0] == 0xEF &&
        (unsigned char)ebnf_text[1] == 0xBB &&
        (unsigned char)ebnf_text[2] == 0xBF) {
        ebnf_text += 3;
        if (!ebnf_text[0]) return NULL;
    }
    TkmGrammar *g = (TkmGrammar*)calloc(1, sizeof(TkmGrammar));
    if (!g) return NULL;
    g->tok = tok;
    g->vocab_size = tkm_tokenizer_vocab_size(tok);
    g->mask_words = (g->vocab_size + 31) / 32;
    g->eos_id = tkm_tokenizer_eos_id(tok);
    if (g->vocab_size <= 0 || !ebnf_parse_all(g, ebnf_text)) {
        tkm_grammar_free(g);
        return NULL;
    }
    if (shared_trie && shared_trie->vocab_size == g->vocab_size) {
        g->trie = shared_trie;
    } else {
        g->owned_trie = tkm_vocab_trie_build(tok);
        g->trie = g->owned_trie;
    }
    if (!g->trie) {
        tkm_grammar_free(g);
        return NULL;
    }
    g->depth_cap = g->trie->max_tok_bytes + 4;
    g->depth_states = (GramState*)calloc((size_t)g->depth_cap, sizeof(GramState));
    if (!g->depth_states) {
        tkm_grammar_free(g);
        return NULL;
    }
    tkm_grammar_reset(g);
    if (g->cur_state.n_stacks == 0 && !g->cur_state.complete) {
        tkm_grammar_free(g);
        return NULL;
    }
    return g;
}

TkmGrammar *tkm_grammar_from_ebnf(const TkmTokenizer *tok, const char *ebnf_text) {
    return tkm_grammar_from_ebnf_with_trie(tok, NULL, ebnf_text);
}

int tkm_grammar_is_complete(const TkmGrammar *g) {
    if (!g) return 0;
    return g->cur_state.complete ? 1 : 0;
}

static void gram_copy_bitmask_to_out(const uint32_t *src, int tok_vocab, int tok_words,
                                     uint32_t *out_bitmask, int out_vocab) {
    int out_words = (out_vocab + 31) / 32;
    int copy_words = (tok_words < out_words) ? tok_words : out_words;
    memset(out_bitmask, 0, (size_t)out_words * sizeof(uint32_t));
    if (copy_words > 0) {
        memcpy(out_bitmask, src, (size_t)copy_words * sizeof(uint32_t));
    }
    if (out_vocab < tok_vocab && (out_vocab & 31) != 0 && out_words > 0) {
        out_bitmask[out_words - 1] &= ((1u << (out_vocab & 31)) - 1u);
    }
}

int tkm_grammar_compute_bitmask(TkmGrammar *g, uint32_t *out_bitmask, int vocab_size) {
    if (!g || !out_bitmask || vocab_size <= 0) return 0;

    uint64_t h = g->cur_state.hash;
    for (int s = 0; s < TKM_GRAM_LRU_SLOTS; s++) {
        if (g->lru[s].bits && g->lru[s].state_hash == h && g->lru[s].complete == g->cur_state.complete) {
            g->lru[s].last_use = ++g->lru_clock;
            gram_copy_bitmask_to_out(g->lru[s].bits, g->vocab_size, g->mask_words, out_bitmask, vocab_size);
            return 1;
        }
    }

    int vic = 0;
    for (int s = 0; s < TKM_GRAM_LRU_SLOTS; s++) {
        if (!g->lru[s].bits) { vic = s; break; }
        if (g->lru[s].last_use < g->lru[vic].last_use) vic = s;
    }
    if (!g->lru[vic].bits) {
        g->lru[vic].bits = (uint32_t*)malloc((size_t)g->mask_words * sizeof(uint32_t));
    }
    if (!g->lru[vic].bits) return 0;

    uint32_t *lbits = g->lru[vic].bits;
    memset(lbits, 0, (size_t)g->mask_words * sizeof(uint32_t));

    if (g->trie && g->trie->num_nodes > 0) {
        gram_trie_dfs(g, 0u, 0, &g->cur_state, NULL, lbits);
    }

    if (g->cur_state.complete && g->eos_id >= 0 && g->eos_id < g->vocab_size) {
        lbits[g->eos_id >> 5] |= (1u << (g->eos_id & 31));
    }

    g->lru[vic].state_hash = h;
    g->lru[vic].complete   = g->cur_state.complete;
    g->lru[vic].last_use   = ++g->lru_clock;
    gram_copy_bitmask_to_out(lbits, g->vocab_size, g->mask_words, out_bitmask, vocab_size);
    return 1;
}

int tkm_audit_grammar_bruteforce_bitmask(TkmGrammar *g, uint32_t *out_bitmask, int vocab_size) {
    if (!g || !out_bitmask || vocab_size <= 0) return 0;
    int words = (vocab_size + 31) / 32;
    memset(out_bitmask, 0, (size_t)words * sizeof(uint32_t));

    GramState *st  = (GramState*)malloc(sizeof(GramState));
    GramState *nxt = (GramState*)malloc(sizeof(GramState));
    if (!st || !nxt) { free(st); free(nxt); return 0; }

    int V = g->vocab_size < vocab_size ? g->vocab_size : vocab_size;
    for (int tid = 0; tid < V; tid++) {
        if (tid == g->eos_id) {
            if (g->cur_state.complete) out_bitmask[tid >> 5] |= (1u << (tid & 31));
            continue;
        }
        if (tkm_tokenizer_is_special(g->tok, tid)) continue;
        size_t blen = 0;
        const uint8_t *bytes = tkm_tokenizer_token_bytes(g->tok, tid, &blen);
        if (!bytes || blen == 0) continue;

        gram_state_copy(st, &g->cur_state);
        int ok = 1;
        for (size_t k = 0; k < blen; k++) {
            if (st->n_stacks == 0) { ok = 0; break; }
            gram_step_byte(g, st, bytes[k], nxt);
            gram_state_copy(st, nxt);
            if (st->n_stacks == 0 && !st->complete) { ok = 0; break; }
            if (k + 1 < blen && st->n_stacks == 0) { ok = 0; break; }
        }
        if (ok) out_bitmask[tid >> 5] |= (1u << (tid & 31));
    }

    free(st);
    free(nxt);
    return 1;
}

int tkm_grammar_accept_token(TkmGrammar *g, int32_t token_id) {
    if (!g || token_id < 0 || token_id >= g->vocab_size) return 0;
    if (token_id == g->eos_id) {
        if (!g->cur_state.complete) return 0;
        g->cur_state.n_stacks = 0;
        g->cur_state.complete = 1;
        gram_state_finalize_hash(&g->cur_state);
        return 1;
    }
    if (tkm_tokenizer_is_special(g->tok, token_id)) return 0;
    size_t blen = 0;
    const uint8_t *bytes = tkm_tokenizer_token_bytes(g->tok, token_id, &blen);
    if (!bytes || blen == 0) return 0;

    GramState *st  = &g->depth_states[0];
    GramState *nxt = &g->depth_states[1];
    gram_state_copy(st, &g->cur_state);
    for (size_t k = 0; k < blen; k++) {
        if (st->n_stacks == 0) return 0;
        gram_step_byte(g, st, bytes[k], nxt);
        gram_state_copy(st, nxt);
        if (st->n_stacks == 0 && !st->complete) return 0;
        if (k + 1 < blen && st->n_stacks == 0) return 0;
    }
    gram_state_copy(&g->cur_state, st);
    return 1;
}

/* =========================================================================
   v12.3.0 Lightweight Grammar Snapshot / Restore & Speculative Draft Filter
   ========================================================================= */
struct TkmGrammarSnapshot {
    GramState state;
};

TkmGrammarSnapshot *tkm_grammar_snapshot_create(const TkmGrammar *g) {
    if (!g) return NULL;
    TkmGrammarSnapshot *snap = (TkmGrammarSnapshot*)malloc(sizeof(TkmGrammarSnapshot));
    if (!snap) return NULL;
    gram_state_copy(&snap->state, &g->cur_state);
    return snap;
}

void tkm_grammar_snapshot_capture(const TkmGrammar *g, TkmGrammarSnapshot *snap) {
    if (!g || !snap) return;
    gram_state_copy(&snap->state, &g->cur_state);
}

void tkm_grammar_snapshot_restore(TkmGrammar *g, const TkmGrammarSnapshot *snap) {
    if (!g || !snap) return;
    gram_state_copy(&g->cur_state, &snap->state);
}

void tkm_grammar_snapshot_free(TkmGrammarSnapshot *snap) {
    free(snap);
}

int tkm_grammar_filter_spec_draft(TkmGrammar *g,
                                  const int32_t *draft_tokens, int num_draft,
                                  uint32_t *out_step_bitmasks, int vocab_size) {
    if (!g || num_draft < 0) return 0;
    int mask_words = (vocab_size > 0) ? ((vocab_size + 31) / 32) : g->mask_words;
    if (out_step_bitmasks && vocab_size > 0) {
        if (!tkm_grammar_compute_bitmask(g, out_step_bitmasks, vocab_size)) return 0;
    }
    if (!draft_tokens || num_draft == 0) return 0;

    GramState saved;
    gram_state_copy(&saved, &g->cur_state);

    int accepted = 0;
    for (int i = 0; i < num_draft; i++) {
        int32_t tok = draft_tokens[i];
        if (!tkm_grammar_accept_token(g, tok)) break;
        accepted++;
        if (out_step_bitmasks && vocab_size > 0) {
            tkm_grammar_compute_bitmask(g, out_step_bitmasks + (size_t)accepted * (size_t)mask_words, vocab_size);
        }
        if (tok == g->eos_id) break;
    }

    gram_state_copy(&g->cur_state, &saved);
    return accepted;
}

/* =========================================================================
   JSON Schema AST Parser & EBNF Compiler
   ========================================================================= */
typedef enum {
    JVAL_NULL = 0, JVAL_BOOL, JVAL_NUM, JVAL_STR, JVAL_ARR, JVAL_OBJ
} JValKind;

typedef struct JVal JVal;
typedef struct {
    char *key;
    JVal *val;
} JKV;

struct JVal {
    JValKind kind;
    int      bval;
    double   dval;
    char    *raw_num;
    char    *sval;
    JVal   **items;
    int      n_items;
    JKV     *kvs;
    int      n_kvs;
};

static void jval_free(JVal *v) {
    if (!v) return;
    free(v->raw_num);
    free(v->sval);
    for (int i = 0; i < v->n_items; i++) jval_free(v->items[i]);
    free(v->items);
    for (int i = 0; i < v->n_kvs; i++) { free(v->kvs[i].key); jval_free(v->kvs[i].val); }
    free(v->kvs);
    free(v);
}

static const JVal *jobj_get(const JVal *obj, const char *key) {
    if (!obj || obj->kind != JVAL_OBJ) return NULL;
    for (int i = 0; i < obj->n_kvs; i++) {
        if (!strcmp(obj->kvs[i].key, key)) return obj->kvs[i].val;
    }
    return NULL;
}

typedef struct {
    const char *p;
    const char *end;
} JCur;

static void jcur_ws(JCur *c) {
    while (c->p < c->end && (*c->p == ' ' || *c->p == '\t' || *c->p == '\r' || *c->p == '\n')) c->p++;
}

static char *jcur_parse_str(JCur *c) {
    if (c->p >= c->end || *c->p != '"') return NULL;
    c->p++;
    GramStrBuf sb;
    if (!gsb_init(&sb, 64)) return NULL;
    while (c->p < c->end && *c->p != '"') {
        unsigned char ch = (unsigned char)*c->p++;
        if (ch == '\\') {
            if (c->p >= c->end) { gsb_free(&sb); return NULL; }
            char e = *c->p++;
            switch (e) {
                case '"':  gsb_append_n(&sb, "\"", 1); break;
                case '\\': gsb_append_n(&sb, "\\", 1); break;
                case '/':  gsb_append_n(&sb, "/", 1);  break;
                case 'b':  gsb_append_n(&sb, "\b", 1); break;
                case 'f':  gsb_append_n(&sb, "\f", 1); break;
                case 'n':  gsb_append_n(&sb, "\n", 1); break;
                case 'r':  gsb_append_n(&sb, "\r", 1); break;
                case 't':  gsb_append_n(&sb, "\t", 1); break;
                case 'u': {
                    if (c->p + 4 <= c->end) {
                        uint32_t cp = 0;
                        int ok = 1;
                        for (int i = 0; i < 4; i++) {
                            int hv = ebnf_hex_val(c->p[i]);
                            if (hv < 0) { ok = 0; break; }
                            cp = (cp << 4) | (uint32_t)hv;
                        }
                        if (ok) {
                            c->p += 4;
                            char u8[4];
                            size_t ul = 0;
                            if (cp <= 0x7Fu) { u8[0] = (char)cp; ul = 1; }
                            else if (cp <= 0x7FFu) { u8[0] = (char)(0xC0u | (cp >> 6)); u8[1] = (char)(0x80u | (cp & 0x3Fu)); ul = 2; }
                            else { u8[0] = (char)(0xE0u | (cp >> 12)); u8[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu)); u8[2] = (char)(0x80u | (cp & 0x3Fu)); ul = 3; }
                            gsb_append_n(&sb, u8, ul);
                        }
                    }
                    break;
                }
                default: gsb_append_n(&sb, &e, 1); break;
            }
        } else {
            gsb_append_n(&sb, (const char*)&ch, 1);
        }
    }
    if (c->p >= c->end || *c->p != '"') { gsb_free(&sb); return NULL; }
    c->p++;
    return sb.data;
}

static JVal *jcur_parse_val(JCur *c, int depth) {
    if (depth > 64) return NULL;
    jcur_ws(c);
    if (c->p >= c->end) return NULL;
    char ch = *c->p;
    if (ch == '"') {
        char *s = jcur_parse_str(c);
        if (!s) return NULL;
        JVal *v = (JVal*)calloc(1, sizeof(JVal));
        if (!v) { free(s); return NULL; }
        v->kind = JVAL_STR; v->sval = s;
        return v;
    }
    if (ch == '{') {
        c->p++;
        JVal *v = (JVal*)calloc(1, sizeof(JVal));
        if (!v) return NULL;
        v->kind = JVAL_OBJ;
        jcur_ws(c);
        if (c->p < c->end && *c->p == '}') { c->p++; return v; }
        int cap = 0;
        for (;;) {
            jcur_ws(c);
            char *k = jcur_parse_str(c);
            if (!k) { jval_free(v); return NULL; }
            jcur_ws(c);
            if (c->p >= c->end || *c->p != ':') { free(k); jval_free(v); return NULL; }
            c->p++;
            JVal *fv = jcur_parse_val(c, depth + 1);
            if (!fv) { free(k); jval_free(v); return NULL; }
            if (v->n_kvs >= cap) {
                int ncap = cap ? cap * 2 : 8;
                JKV *nkvs = (JKV*)realloc(v->kvs, (size_t)ncap * sizeof(JKV));
                if (!nkvs) { free(k); jval_free(fv); jval_free(v); return NULL; }
                v->kvs = nkvs;
                cap = ncap;
            }
            v->kvs[v->n_kvs].key = k;
            v->kvs[v->n_kvs].val = fv;
            v->n_kvs++;
            jcur_ws(c);
            if (c->p >= c->end) { jval_free(v); return NULL; }
            if (*c->p == '}') { c->p++; break; }
            if (*c->p != ',') { jval_free(v); return NULL; }
            c->p++;
        }
        return v;
    }
    if (ch == '[') {
        c->p++;
        JVal *v = (JVal*)calloc(1, sizeof(JVal));
        if (!v) return NULL;
        v->kind = JVAL_ARR;
        jcur_ws(c);
        if (c->p < c->end && *c->p == ']') { c->p++; return v; }
        int cap = 0;
        for (;;) {
            JVal *iv = jcur_parse_val(c, depth + 1);
            if (!iv) { jval_free(v); return NULL; }
            if (v->n_items >= cap) {
                int ncap = cap ? cap * 2 : 8;
                JVal **nitems = (JVal**)realloc(v->items, (size_t)ncap * sizeof(JVal*));
                if (!nitems) { jval_free(iv); jval_free(v); return NULL; }
                v->items = nitems;
                cap = ncap;
            }
            v->items[v->n_items++] = iv;
            jcur_ws(c);
            if (c->p >= c->end) { jval_free(v); return NULL; }
            if (*c->p == ']') { c->p++; break; }
            if (*c->p != ',') { jval_free(v); return NULL; }
            c->p++;
        }
        return v;
    }
    if (c->p + 4 <= c->end && !memcmp(c->p, "true", 4)) {
        c->p += 4;
        JVal *v = (JVal*)calloc(1, sizeof(JVal));
        if (!v) return NULL;
        v->kind = JVAL_BOOL; v->bval = 1;
        return v;
    }
    if (c->p + 5 <= c->end && !memcmp(c->p, "false", 5)) {
        c->p += 5;
        JVal *v = (JVal*)calloc(1, sizeof(JVal));
        if (!v) return NULL;
        v->kind = JVAL_BOOL; v->bval = 0;
        return v;
    }
    if (c->p + 4 <= c->end && !memcmp(c->p, "null", 4)) {
        c->p += 4;
        JVal *v = (JVal*)calloc(1, sizeof(JVal));
        if (!v) return NULL;
        v->kind = JVAL_NULL;
        return v;
    }
    if (ch == '-' || isdigit((unsigned char)ch)) {
        const char *st = c->p;
        char *endp = NULL;
        double d = strtod(st, &endp);
        if (!endp || endp == st || endp > c->end) return NULL;
        c->p = endp;
        JVal *v = (JVal*)calloc(1, sizeof(JVal));
        if (!v) return NULL;
        v->kind = JVAL_NUM; v->dval = d;
        size_t nl = (size_t)(endp - st);
        v->raw_num = (char*)malloc(nl + 1);
        if (!v->raw_num) { free(v); return NULL; }
        memcpy(v->raw_num, st, nl);
        v->raw_num[nl] = '\0';
        return v;
    }
    return NULL;
}

static void gsb_append_ebnf_escaped_str(GramStrBuf *sb, const char *s) {
    gsb_append(sb, "\"");
    for (const unsigned char *p = (const unsigned char*)s; *p; p++) {
        unsigned char c = *p;
        if (c == '"')       gsb_append(sb, "\\\"");
        else if (c == '\\') gsb_append(sb, "\\\\");
        else if (c == '\n') gsb_append(sb, "\\n");
        else if (c == '\r') gsb_append(sb, "\\r");
        else if (c == '\t') gsb_append(sb, "\\t");
        else if (c < 0x20u || c == 0x7Fu) gsb_appendf(sb, "\\x%02x", (unsigned)c);
        else gsb_append_n(sb, (const char*)p, 1);
    }
    gsb_append(sb, "\"");
}

static void gsb_append_json_str_literal(GramStrBuf *sb, const char *s) {
    /* Emit EBNF string literal matching a JSON string literal "\"...\"" */
    GramStrBuf jstr;
    gsb_init(&jstr, 64);
    gsb_append(&jstr, "\"");
    for (const unsigned char *p = (const unsigned char*)s; *p; p++) {
        unsigned char c = *p;
        if (c == '"')       gsb_append(&jstr, "\\\"");
        else if (c == '\\') gsb_append(&jstr, "\\\\");
        else if (c == '\n') gsb_append(&jstr, "\\n");
        else if (c == '\r') gsb_append(&jstr, "\\r");
        else if (c == '\t') gsb_append(&jstr, "\\t");
        else gsb_append_n(&jstr, (const char*)p, 1);
    }
    gsb_append(&jstr, "\"");
    gsb_append_ebnf_escaped_str(sb, jstr.data);
    gsb_free(&jstr);
}

static const char *JSON_BASE_EBNF =
    "ws ::= [ \\t\\n\\r]*\n"
    "jint ::= \"-\"? (\"0\" | [1-9] [0-9]*)\n"
    "jnum ::= \"-\"? (\"0\" | [1-9] [0-9]*) (\".\" [0-9]+)? ([eE] [+-]? [0-9]+)?\n"
    "jbool ::= \"true\" | \"false\"\n"
    "jnull ::= \"null\"\n"
    "hex ::= [0-9a-fA-F]\n"
    "jchar ::= [^\"\\\\\\x00-\\x1f] | \"\\\\\" ([\"\\\\/bfnrt] | \"u\" hex hex hex hex)\n"
    "jstr ::= \"\\\"\" jchar* \"\\\"\"\n"
    "jval ::= jstr | jnum | jbool | jnull | jobj | jarr\n"
    "jpair ::= jstr ws \":\" ws jval ws\n"
    "jobj_tail ::= \",\" ws jpair jobj_tail | \"\"\n"
    "jobj ::= \"{\" ws (jpair jobj_tail)? \"}\"\n"
    "jarr_tail ::= \",\" ws jval ws jarr_tail | \"\"\n"
    "jarr ::= \"[\" ws (jval ws jarr_tail)? \"]\"\n";

typedef struct {
    const JVal *root_doc;
    GramStrBuf  rules_sb;
    int         next_id;
} SchemaGenCtx;

static const JVal *resolve_json_ref(const JVal *doc, const char *ref) {
    if (!doc || !ref) return NULL;
    if (strncmp(ref, "#/", 2) != 0) return NULL;
    const char *p = ref + 2;
    const JVal *cur = doc;
    while (*p) {
        const char *sl = strchr(p, '/');
        size_t len = sl ? (size_t)(sl - p) : strlen(p);
        char *seg = (char*)malloc(len + 1);
        memcpy(seg, p, len); seg[len] = '\0';
        cur = jobj_get(cur, seg);
        free(seg);
        if (!cur) return NULL;
        p = sl ? (sl + 1) : (p + len);
    }
    return cur;
}

static int compile_schema_node(SchemaGenCtx *ctx, const JVal *sch, const char *rule_name, int depth) {
    if (!sch || depth > 32) return 0;
    if (sch->kind == JVAL_BOOL) {
        return gsb_appendf(&ctx->rules_sb, "%s ::= jval\n", rule_name);
    }
    if (sch->kind != JVAL_OBJ) return 0;

    const JVal *ref = jobj_get(sch, "$ref");
    if (ref && ref->kind == JVAL_STR) {
        const JVal *target = resolve_json_ref(ctx->root_doc, ref->sval);
        if (target) return compile_schema_node(ctx, target, rule_name, depth + 1);
    }

    const JVal *cnst = jobj_get(sch, "const");
    if (cnst) {
        if (cnst->kind == JVAL_STR) {
            gsb_appendf(&ctx->rules_sb, "%s ::= ", rule_name);
            gsb_append_json_str_literal(&ctx->rules_sb, cnst->sval);
            return gsb_append(&ctx->rules_sb, "\n");
        }
        if (cnst->kind == JVAL_NUM) return gsb_appendf(&ctx->rules_sb, "%s ::= \"%s\"\n", rule_name, cnst->raw_num);
        if (cnst->kind == JVAL_BOOL) return gsb_appendf(&ctx->rules_sb, "%s ::= \"%s\"\n", rule_name, cnst->bval ? "true" : "false");
        if (cnst->kind == JVAL_NULL) return gsb_appendf(&ctx->rules_sb, "%s ::= \"null\"\n", rule_name);
    }

    const JVal *enm = jobj_get(sch, "enum");
    if (enm && enm->kind == JVAL_ARR && enm->n_items > 0) {
        gsb_appendf(&ctx->rules_sb, "%s ::= ", rule_name);
        for (int i = 0; i < enm->n_items; i++) {
            const JVal *ev = enm->items[i];
            if (i > 0) gsb_append(&ctx->rules_sb, " | ");
            if (ev->kind == JVAL_STR) gsb_append_json_str_literal(&ctx->rules_sb, ev->sval);
            else if (ev->kind == JVAL_NUM) gsb_appendf(&ctx->rules_sb, "\"%s\"", ev->raw_num);
            else if (ev->kind == JVAL_BOOL) gsb_appendf(&ctx->rules_sb, "\"%s\"", ev->bval ? "true" : "false");
            else if (ev->kind == JVAL_NULL) gsb_append(&ctx->rules_sb, "\"null\"");
            else gsb_append(&ctx->rules_sb, "jval");
        }
        return gsb_append(&ctx->rules_sb, "\n");
    }

    const JVal *uni = jobj_get(sch, "anyOf");
    if (!uni) uni = jobj_get(sch, "oneOf");
    if (uni && uni->kind == JVAL_ARR && uni->n_items > 0) {
        GramStrBuf alts;
        gsb_init(&alts, 128);
        gsb_appendf(&alts, "%s ::= ", rule_name);
        for (int i = 0; i < uni->n_items; i++) {
            char sub[64];
            snprintf(sub, sizeof(sub), "s_%d", ctx->next_id++);
            if (!compile_schema_node(ctx, uni->items[i], sub, depth + 1)) { gsb_free(&alts); return 0; }
            if (i > 0) gsb_append(&alts, " | ");
            gsb_append(&alts, sub);
        }
        gsb_append(&alts, "\n");
        int ok = gsb_append(&ctx->rules_sb, alts.data);
        gsb_free(&alts);
        return ok;
    }

    const JVal *tval = jobj_get(sch, "type");
    if (tval && tval->kind == JVAL_ARR && tval->n_items > 0) {
        tval = tval->items[0];
    }
    const char *tstr = (tval && tval->kind == JVAL_STR) ? tval->sval : NULL;
    const JVal *props = jobj_get(sch, "properties");
    if (!tstr && props && props->kind == JVAL_OBJ) tstr = "object";
    const JVal *items = jobj_get(sch, "items");
    if (!tstr && items) tstr = "array";
    if (!tstr) return gsb_appendf(&ctx->rules_sb, "%s ::= jval\n", rule_name);

    if (!strcmp(tstr, "string"))  return gsb_appendf(&ctx->rules_sb, "%s ::= jstr\n", rule_name);
    if (!strcmp(tstr, "integer")) return gsb_appendf(&ctx->rules_sb, "%s ::= jint\n", rule_name);
    if (!strcmp(tstr, "number"))  return gsb_appendf(&ctx->rules_sb, "%s ::= jnum\n", rule_name);
    if (!strcmp(tstr, "boolean")) return gsb_appendf(&ctx->rules_sb, "%s ::= jbool\n", rule_name);
    if (!strcmp(tstr, "null"))    return gsb_appendf(&ctx->rules_sb, "%s ::= jnull\n", rule_name);

    if (!strcmp(tstr, "array")) {
        if (!items) return gsb_appendf(&ctx->rules_sb, "%s ::= jarr\n", rule_name);
        char irule[64];
        snprintf(irule, sizeof(irule), "s_%d", ctx->next_id++);
        if (!compile_schema_node(ctx, items, irule, depth + 1)) return 0;
        const JVal *vmin = jobj_get(sch, "minItems");
        const JVal *vmax = jobj_get(sch, "maxItems");
        int mn = (vmin && vmin->kind == JVAL_NUM) ? (int)vmin->dval : 0;
        int mx = (vmax && vmax->kind == JVAL_NUM) ? (int)vmax->dval : -1;
        if (mn < 0 || mn > 256 || mx > 256) return 0;
        if (mn <= 0 && mx < 0) {
            char trule[64];
            snprintf(trule, sizeof(trule), "s_%d", ctx->next_id++);
            gsb_appendf(&ctx->rules_sb, "%s ::= \",\" ws %s ws %s | \"\"\n", trule, irule, trule);
            return gsb_appendf(&ctx->rules_sb, "%s ::= \"[\" ws (%s ws %s)? \"]\"\n", rule_name, irule, trule);
        }
        gsb_appendf(&ctx->rules_sb, "%s ::= \"[\" ws ", rule_name);
        if (mn > 0 && (mx < 0 || mn <= mx)) {
            gsb_appendf(&ctx->rules_sb, "%s ws ", irule);
            for (int i = 1; i < mn; i++) gsb_appendf(&ctx->rules_sb, "\",\" ws %s ws ", irule);
        }
        if (mx < 0) {
            char trule[64];
            snprintf(trule, sizeof(trule), "s_%d", ctx->next_id++);
            gsb_appendf(&ctx->rules_sb, "%s \"]\"\n", trule);
            return gsb_appendf(&ctx->rules_sb, "%s ::= \",\" ws %s ws %s | \"\"\n", trule, irule, trule);
        } else {
            int rem = (mn > 0) ? (mx - mn) : mx;
            if (mn == 0 && rem > 0) {
                /* Zero or up to mx items */
                char opt_ch[64]; snprintf(opt_ch, sizeof(opt_ch), "s_%d", ctx->next_id++);
                gsb_appendf(&ctx->rules_sb, "%s \"]\"\n", opt_ch);
                gsb_appendf(&ctx->rules_sb, "%s ::= (%s ws", opt_ch, irule);
                for (int k = 1; k < rem; k++) gsb_appendf(&ctx->rules_sb, " (\",\" ws %s ws)?", irule);
                return gsb_append(&ctx->rules_sb, ")?\n");
            }
            for (int k = 0; k < rem; k++) gsb_appendf(&ctx->rules_sb, "(\",\" ws %s ws)? ", irule);
            return gsb_append(&ctx->rules_sb, "\"]\"\n");
        }
    }

    if (!strcmp(tstr, "object")) {
        if (!props || props->kind != JVAL_OBJ || props->n_kvs == 0) {
            return gsb_appendf(&ctx->rules_sb, "%s ::= jobj\n", rule_name);
        }
        int M = props->n_kvs;
        int *is_req = (int*)calloc((size_t)M, sizeof(int));
        const JVal *req = jobj_get(sch, "required");
        if (req && req->kind == JVAL_ARR) {
            for (int r = 0; r < req->n_items; r++) {
                if (req->items[r]->kind != JVAL_STR) continue;
                for (int k = 0; k < M; k++) {
                    if (!strcmp(props->kvs[k].key, req->items[r]->sval)) is_req[k] = 1;
                }
            }
        }
        int all_req = 1;
        for (int k = 0; k < M; k++) if (!is_req[k]) { all_req = 0; break; }

        char (*kv_rules)[64] = (char(*)[64])malloc((size_t)M * 64);
        for (int k = 0; k < M; k++) {
            char vrule[64];
            snprintf(vrule, sizeof(vrule), "s_%d", ctx->next_id++);
            if (!compile_schema_node(ctx, props->kvs[k].val, vrule, depth + 1)) {
                free(kv_rules); free(is_req); return 0;
            }
            snprintf(kv_rules[k], 64, "s_%d", ctx->next_id++);
            gsb_appendf(&ctx->rules_sb, "%s ::= ", kv_rules[k]);
            gsb_append_json_str_literal(&ctx->rules_sb, props->kvs[k].key);
            gsb_appendf(&ctx->rules_sb, " ws \":\" ws %s ws\n", vrule);
        }

        if (all_req) {
            gsb_appendf(&ctx->rules_sb, "%s ::= \"{\" ws ", rule_name);
            for (int k = 0; k < M; k++) {
                if (k > 0) gsb_append(&ctx->rules_sb, "\",\" ws ");
                gsb_appendf(&ctx->rules_sb, "%s ", kv_rules[k]);
            }
            gsb_append(&ctx->rules_sb, "\"}\"\n");
        } else {
            /* Right-linear optional/required member selector preventing invalid commas */
            char (*first_r)[64] = (char(*)[64])malloc((size_t)(M + 1) * 64);
            char (*after_r)[64] = (char(*)[64])malloc((size_t)(M + 1) * 64);
            for (int k = 0; k <= M; k++) {
                snprintf(first_r[k], 64, "s_%d", ctx->next_id++);
                snprintf(after_r[k], 64, "s_%d", ctx->next_id++);
            }
            gsb_appendf(&ctx->rules_sb, "%s ::= \"\"\n", first_r[M]);
            gsb_appendf(&ctx->rules_sb, "%s ::= \"\"\n", after_r[M]);
            for (int k = M - 1; k >= 0; k--) {
                if (is_req[k]) {
                    gsb_appendf(&ctx->rules_sb, "%s ::= %s %s\n", first_r[k], kv_rules[k], after_r[k + 1]);
                    gsb_appendf(&ctx->rules_sb, "%s ::= \",\" ws %s %s\n", after_r[k], kv_rules[k], after_r[k + 1]);
                } else {
                    gsb_appendf(&ctx->rules_sb, "%s ::= %s %s | %s\n", first_r[k], kv_rules[k], after_r[k + 1], first_r[k + 1]);
                    gsb_appendf(&ctx->rules_sb, "%s ::= \",\" ws %s %s | %s\n", after_r[k], kv_rules[k], after_r[k + 1], after_r[k + 1]);
                }
            }
            gsb_appendf(&ctx->rules_sb, "%s ::= \"{\" ws %s \"}\"\n", rule_name, first_r[0]);
            free(first_r);
            free(after_r);
        }
        free(kv_rules);
        free(is_req);
        return 1;
    }

    return gsb_appendf(&ctx->rules_sb, "%s ::= jval\n", rule_name);
}

TkmGrammar *tkm_grammar_json_object_with_trie(const TkmTokenizer *tok,
                                              const TkmVocabTrie *shared_trie) {
    if (!tok) return NULL;
    GramStrBuf sb;
    if (!gsb_init(&sb, 1024)) return NULL;
    gsb_append(&sb, JSON_BASE_EBNF);
    gsb_append(&sb, "root ::= ws jobj ws\n");
    TkmGrammar *g = tkm_grammar_from_ebnf_with_trie(tok, shared_trie, sb.data);
    gsb_free(&sb);
    return g;
}

TkmGrammar *tkm_grammar_json_object(const TkmTokenizer *tok) {
    return tkm_grammar_json_object_with_trie(tok, NULL);
}

TkmGrammar *tkm_grammar_from_json_schema_with_trie(const TkmTokenizer *tok,
                                                   const TkmVocabTrie *shared_trie,
                                                   const char *schema_json, size_t schema_len) {
    if (!tok || !schema_json) return NULL;
    if (schema_len == 0) schema_len = strlen(schema_json);
    if (schema_len >= 3 &&
        (unsigned char)schema_json[0] == 0xEF &&
        (unsigned char)schema_json[1] == 0xBB &&
        (unsigned char)schema_json[2] == 0xBF) {
        schema_json += 3;
        schema_len  -= 3;
    }
    JCur jc = { schema_json, schema_json + schema_len };
    JVal *doc = jcur_parse_val(&jc, 0);
    if (!doc) return NULL;

    const JVal *target = doc;
    if (doc->kind == JVAL_OBJ && !jobj_get(doc, "type") &&
        !jobj_get(doc, "properties") && !jobj_get(doc, "enum")) {
        const JVal *inner = jobj_get(doc, "schema");
        if (inner && inner->kind == JVAL_OBJ) target = inner;
    }

    SchemaGenCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.root_doc = target;
    ctx.next_id = 1;
    if (!gsb_init(&ctx.rules_sb, 2048)) { jval_free(doc); return NULL; }
    gsb_append(&ctx.rules_sb, JSON_BASE_EBNF);

    int ok = compile_schema_node(&ctx, target, "schema_root", 0);
    gsb_append(&ctx.rules_sb, "root ::= ws schema_root ws\n");

    TkmGrammar *g = ok ? tkm_grammar_from_ebnf_with_trie(tok, shared_trie, ctx.rules_sb.data) : NULL;
    gsb_free(&ctx.rules_sb);
    jval_free(doc);
    return g;
}

TkmGrammar *tkm_grammar_from_json_schema(const TkmTokenizer *tok,
                                         const char *schema_json, size_t schema_len) {
    return tkm_grammar_from_json_schema_with_trie(tok, NULL, schema_json, schema_len);
}
