// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/* src/tkm_formula.c -- Formula AST, Symbolic Auto-Diff, Simplifier & DAG CSE Codegen */
#include "tkm_formula.h"

#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TKM_PI_F64                3.14159265358979323846
#define TKM_2_SQRTPI_F64          1.12837916709551257390  /* 2 / sqrt(pi) */
#define TKM_FORMULA_MAX_DEPTH     256
#define TKM_FORMULA_MAX_AST_DEPTH 512

typedef enum {
    FN_CONST = 0,
    FN_X,
    FN_W,
    FN_FVAL,
    FN_NEG,
    FN_ADD,
    FN_SUB,
    FN_MUL,
    FN_DIV,
    FN_POW,
    FN_MAX,
    FN_MIN,
    FN_EXP,
    FN_LOG,
    FN_LOG1P,
    FN_SQRT,
    FN_RSQRT,
    FN_SIN,
    FN_COS,
    FN_TANH,
    FN_ERF,
    FN_ATAN,
    FN_ABS,
    FN_STEP,
    FN_SIGMOID,
    FN_WHERE
} TkmFKind;

typedef struct {
    TkmFKind kind;
    int      a;
    int      b;
    int      c;
    double   val;
} TkmFNode;

typedef struct {
    TkmFNode *nodes;
    int       count;
    int       cap;
    int       oom;
} TkmFArena;

typedef struct {
    char  *buf;
    size_t len;
    size_t cap;
    int    oom;
} FStrBuf;

static void fsb_init(FStrBuf *sb) {
    sb->cap = 512;
    sb->len = 0;
    sb->buf = (char*)malloc(sb->cap);
    sb->oom = (sb->buf == NULL);
    if (sb->buf) sb->buf[0] = '\0';
}

static void fsb_fail(FStrBuf *sb) {
    free(sb->buf);
    sb->buf = NULL;
    sb->len = 0;
    sb->cap = 0;
    sb->oom = 1;
}

static void fsb_printf(FStrBuf *sb, const char *fmt, ...) {
    if (sb->oom || !sb->buf) return;
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need < 0) { fsb_fail(sb); va_end(ap2); return; }
    if (sb->len + (size_t)need + 1 > sb->cap) {
        size_t ncap = sb->cap;
        while (sb->len + (size_t)need + 1 > ncap) ncap *= 2;
        char *nb = (char*)realloc(sb->buf, ncap);
        if (!nb) {
            fsb_fail(sb);
            va_end(ap2);
            return;
        }
        sb->buf = nb;
        sb->cap = ncap;
    }
    vsnprintf(sb->buf + sb->len, sb->cap - sb->len, fmt, ap2);
    sb->len += (size_t)need;
    va_end(ap2);
}

static void farena_init(TkmFArena *ar) {
    ar->nodes = NULL;
    ar->count = 0;
    ar->cap   = 0;
    ar->oom   = 0;
}

static void farena_free(TkmFArena *ar) {
    free(ar->nodes);
    ar->nodes = NULL;
    ar->count = 0;
    ar->cap   = 0;
}

static int f_is_const(const TkmFArena *ar, int id, double *out_v) {
    if (id < 0 || id >= ar->count) return 0;
    if (ar->nodes[id].kind == FN_CONST) {
        if (out_v) *out_v = ar->nodes[id].val;
        return 1;
    }
    return 0;
}

static int f_is_const_eq(const TkmFArena *ar, int id, double target) {
    double v = 0.0;
    return f_is_const(ar, id, &v) && v == target;
}

/* Raw node interning (hash-consing by exact structural equality) */
static int f_intern(TkmFArena *ar, TkmFKind kind, int a, int b, int c, double val) {
    if (ar->oom) return -1;
    if (kind == FN_CONST && val == 0.0) val = 0.0; /* normalize -0.0 */
    if (kind == FN_ADD || kind == FN_MUL || kind == FN_MAX || kind == FN_MIN) {
        if (a > b) { int t = a; a = b; b = t; }
    }
    for (int i = 0; i < ar->count; i++) {
        const TkmFNode *n = &ar->nodes[i];
        if (n->kind == kind && n->a == a && n->b == b && n->c == c) {
            if (kind != FN_CONST || (n->val == val && (memcmp(&n->val, &val, sizeof(double)) == 0))) {
                return i;
            }
        }
    }
    if (ar->count >= ar->cap) {
        int ncap = (ar->cap > 0) ? (ar->cap * 2) : 64;
        TkmFNode *nn = (TkmFNode*)realloc(ar->nodes, (size_t)ncap * sizeof(TkmFNode));
        if (!nn) { ar->oom = 1; return -1; }
        ar->nodes = nn;
        ar->cap   = ncap;
    }
    int id = ar->count++;
    ar->nodes[id].kind = kind;
    ar->nodes[id].a    = a;
    ar->nodes[id].b    = b;
    ar->nodes[id].c    = c;
    ar->nodes[id].val  = val;
    return id;
}

static int f_const(TkmFArena *ar, double v) {
    return f_intern(ar, FN_CONST, -1, -1, -1, v);
}

static double eval_sigmoid_f64(double u) {
    if (u >= 0.0) {
        double e = exp(-u);
        return 1.0 / (1.0 + e);
    } else {
        double e = exp(u);
        return e / (1.0 + e);
    }
}

static int f_mk(TkmFArena *ar, TkmFKind kind, int a, int b, int c);

static int f_mk_unary(TkmFArena *ar, TkmFKind kind, int a) {
    return f_mk(ar, kind, a, -1, -1);
}

static int f_mk_binary(TkmFArena *ar, TkmFKind kind, int a, int b) {
    return f_mk(ar, kind, a, b, -1);
}

/* Smart constructor with constant folding, algebraic simplification & strength reduction */
static int f_mk(TkmFArena *ar, TkmFKind kind, int a, int b, int c) {
    if (ar->oom) return -1;

    /* Constant folding */
    double va = 0.0, vb = 0.0, vc = 0.0;
    int ca = f_is_const(ar, a, &va);
    int cb = f_is_const(ar, b, &vb);
    int cc = f_is_const(ar, c, &vc);

    if (b < 0 && c < 0 && ca) {
        double r = 0.0;
        int ok = 1;
        switch (kind) {
            case FN_NEG:     r = -va; break;
            case FN_EXP:     r = exp(va); break;
            case FN_LOG:     ok = (va > 0.0); if (ok) r = log(va); break;
            case FN_LOG1P:   ok = (va > -1.0); if (ok) r = log1p(va); break;
            case FN_SQRT:    ok = (va >= 0.0); if (ok) r = sqrt(va); break;
            case FN_RSQRT:   ok = (va > 0.0); if (ok) r = 1.0 / sqrt(va); break;
            case FN_SIN:     r = sin(va); break;
            case FN_COS:     r = cos(va); break;
            case FN_TANH:    r = tanh(va); break;
            case FN_ERF:     r = erf(va); break;
            case FN_ATAN:    r = atan(va); break;
            case FN_ABS:     r = fabs(va); break;
            case FN_STEP:    r = (va > 0.0) ? 1.0 : 0.0; break;
            case FN_SIGMOID: r = eval_sigmoid_f64(va); break;
            default: ok = 0; break;
        }
        if (ok && isfinite(r)) return f_const(ar, r);
    }

    if (b >= 0 && c < 0 && ca && cb) {
        double r = 0.0;
        int ok = 1;
        switch (kind) {
            case FN_ADD: r = va + vb; break;
            case FN_SUB: r = va - vb; break;
            case FN_MUL: r = va * vb; break;
            case FN_DIV: ok = (vb != 0.0); if (ok) r = va / vb; break;
            case FN_POW: r = pow(va, vb); break;
            case FN_MAX: r = fmax(va, vb); break;
            case FN_MIN: r = fmin(va, vb); break;
            default: ok = 0; break;
        }
        if (ok && isfinite(r)) return f_const(ar, r);
    }

    if (kind == FN_WHERE && ca) {
        return (va > 0.0) ? b : c;
    }

    /* Algebraic simplifications & strength reduction */
    switch (kind) {
        case FN_NEG:
            if (a >= 0 && ar->nodes[a].kind == FN_NEG) return ar->nodes[a].a;
            break;
        case FN_ADD:
            if (f_is_const_eq(ar, a, 0.0)) return b;
            if (f_is_const_eq(ar, b, 0.0)) return a;
            if (b >= 0 && ar->nodes[b].kind == FN_NEG) return f_mk_binary(ar, FN_SUB, a, ar->nodes[b].a);
            break;
        case FN_SUB:
            if (f_is_const_eq(ar, b, 0.0)) return a;
            if (f_is_const_eq(ar, a, 0.0)) return f_mk_unary(ar, FN_NEG, b);
            if (a == b) return f_const(ar, 0.0);
            if (b >= 0 && ar->nodes[b].kind == FN_NEG) return f_mk_binary(ar, FN_ADD, a, ar->nodes[b].a);
            break;
        case FN_MUL:
            if (f_is_const_eq(ar, a, 0.0) || f_is_const_eq(ar, b, 0.0)) return f_const(ar, 0.0);
            if (f_is_const_eq(ar, a, 1.0)) return b;
            if (f_is_const_eq(ar, b, 1.0)) return a;
            if (f_is_const_eq(ar, a, -1.0)) return f_mk_unary(ar, FN_NEG, b);
            if (f_is_const_eq(ar, b, -1.0)) return f_mk_unary(ar, FN_NEG, a);
            /* Fold nested constant factors: c1 * (c2 * u) -> (c1*c2) * u */
            if (ca && b >= 0 && ar->nodes[b].kind == FN_MUL && f_is_const(ar, ar->nodes[b].a, &vb)) {
                double prod = va * vb;
                if (isfinite(prod)) {
                    return f_mk_binary(ar, FN_MUL, f_const(ar, prod), ar->nodes[b].b);
                }
            }
            if (cb && a >= 0 && ar->nodes[a].kind == FN_MUL && f_is_const(ar, ar->nodes[a].a, &va)) {
                double prod = va * vb;
                if (isfinite(prod)) {
                    return f_mk_binary(ar, FN_MUL, f_const(ar, prod), ar->nodes[a].b);
                }
            }
            break;
        case FN_DIV:
            if (f_is_const_eq(ar, a, 0.0)) return f_const(ar, 0.0);
            if (f_is_const_eq(ar, b, 1.0)) return a;
            if (f_is_const_eq(ar, b, -1.0)) return f_mk_unary(ar, FN_NEG, a);
            /* 1.0 / sqrt(u) -> rsqrt(u) */
            if (f_is_const_eq(ar, a, 1.0) && b >= 0 && ar->nodes[b].kind == FN_SQRT) {
                return f_mk_unary(ar, FN_RSQRT, ar->nodes[b].a);
            }
            /* u / sqrt(v) -> u * rsqrt(v) */
            if (b >= 0 && ar->nodes[b].kind == FN_SQRT) {
                return f_mk_binary(ar, FN_MUL, a, f_mk_unary(ar, FN_RSQRT, ar->nodes[b].a));
            }
            break;
        case FN_POW:
            if (cb) {
                if (vb == 0.0) return f_const(ar, 1.0);
                if (vb == 1.0) return a;
                if (vb == 2.0) return f_mk_binary(ar, FN_MUL, a, a);
                if (vb == 3.0) return f_mk_binary(ar, FN_MUL, f_mk_binary(ar, FN_MUL, a, a), a);
                if (vb == -1.0) return f_mk_binary(ar, FN_DIV, f_const(ar, 1.0), a);
                if (vb == -2.0) return f_mk_binary(ar, FN_DIV, f_const(ar, 1.0), f_mk_binary(ar, FN_MUL, a, a));
                if (vb == 0.5) return f_mk_unary(ar, FN_SQRT, a);
                if (vb == -0.5) return f_mk_unary(ar, FN_RSQRT, a);
            }
            break;
        case FN_WHERE:
            if (b == c) return b;
            break;
        default:
            break;
    }

    return f_intern(ar, kind, a, b, c, 0.0);
}

/* =========================================================================
   Recursive-Descent Parser -> TkmFArena
   ========================================================================= */
typedef struct {
    TkmFArena  *ar;
    const char *src;
    const char *p;
    int         depth;
    int         failed;
    char        err[160];
} FParser;

static void fp_err(FParser *fp, const char *msg) {
    if (!fp->failed) {
        fp->failed = 1;
        int pos = (int)(fp->p - fp->src);
        snprintf(fp->err, sizeof(fp->err), "%s (at col %d)", msg, pos);
    }
}

static void fp_skip_ws(FParser *fp) {
    while (isspace((unsigned char)*fp->p)) fp->p++;
}

static int fp_parse_sum(FParser *fp);

static int fp_parse_primary(FParser *fp) {
    fp_skip_ws(fp);
    if (fp->failed) return -1;

    if (*fp->p == '(') {
        if (fp->depth >= TKM_FORMULA_MAX_DEPTH) {
            fp_err(fp, "expression nesting too deep");
            return -1;
        }
        fp->p++;
        fp->depth++;
        int v = fp_parse_sum(fp);
        fp->depth--;
        if (fp->failed) return -1;
        fp_skip_ws(fp);
        if (*fp->p != ')') { fp_err(fp, "expected ')'"); return -1; }
        fp->p++;
        return v;
    }

    if (isdigit((unsigned char)*fp->p) || (*fp->p == '.' && isdigit((unsigned char)fp->p[1]))) {
        if (fp->p[0] == '0' && (fp->p[1] == 'x' || fp->p[1] == 'X')) {
            fp_err(fp, "hexadecimal literals are not supported");
            return -1;
        }
        char *end = NULL;
        double v = strtod(fp->p, &end);
        if (end == fp->p) { fp_err(fp, "invalid numeric literal"); return -1; }
        if (!isfinite(v)) { fp_err(fp, "numeric literal out of range"); return -1; }
        fp->p = end;
        if (*fp->p == 'f' || *fp->p == 'F') fp->p++;
        return f_const(fp->ar, v);
    }

    if (isalpha((unsigned char)*fp->p) || *fp->p == '_') {
        char name[32];
        const char *start = fp->p;
        while (isalnum((unsigned char)*fp->p) || *fp->p == '_') {
            fp->p++;
        }
        size_t len = (size_t)(fp->p - start);
        if (len >= sizeof(name)) {
            fp_err(fp, "identifier too long");
            return -1;
        }
        memcpy(name, start, len);
        name[len] = '\0';
        fp_skip_ws(fp);

        if (*fp->p != '(') {
            if (!strcmp(name, "x"))    return f_intern(fp->ar, FN_X,    -1, -1, -1, 0.0);
            if (!strcmp(name, "w"))    return f_intern(fp->ar, FN_W,    -1, -1, -1, 0.0);
            if (!strcmp(name, "fval")) return f_intern(fp->ar, FN_FVAL, -1, -1, -1, 0.0);
            if (!strcmp(name, "pi"))   return f_const(fp->ar, TKM_PI_F64);
            char m[96];
            snprintf(m, sizeof(m), "unknown identifier '%s'", name);
            fp_err(fp, m);
            return -1;
        }

        if (fp->depth >= TKM_FORMULA_MAX_DEPTH) {
            fp_err(fp, "expression nesting too deep");
            return -1;
        }
        fp->p++; /* '(' */
        fp->depth++;
        int args[3] = { -1, -1, -1 };
        int nargs = 0;
        fp_skip_ws(fp);
        if (*fp->p != ')') {
            while (nargs < 3) {
                args[nargs++] = fp_parse_sum(fp);
                if (fp->failed) { fp->depth--; return -1; }
                fp_skip_ws(fp);
                if (*fp->p == ',') { fp->p++; continue; }
                break;
            }
        }
        fp->depth--;
        fp_skip_ws(fp);
        if (*fp->p != ')') { fp_err(fp, "expected ')' after function arguments"); return -1; }
        fp->p++;

        if (nargs == 1) {
            if (!strcmp(name, "exp"))     return f_mk_unary(fp->ar, FN_EXP,     args[0]);
            if (!strcmp(name, "log") || !strcmp(name, "ln"))
                                          return f_mk_unary(fp->ar, FN_LOG,     args[0]);
            if (!strcmp(name, "log1p"))   return f_mk_unary(fp->ar, FN_LOG1P,   args[0]);
            if (!strcmp(name, "sqrt"))    return f_mk_unary(fp->ar, FN_SQRT,    args[0]);
            if (!strcmp(name, "rsqrt"))   return f_mk_unary(fp->ar, FN_RSQRT,   args[0]);
            if (!strcmp(name, "sin"))     return f_mk_unary(fp->ar, FN_SIN,     args[0]);
            if (!strcmp(name, "cos"))     return f_mk_unary(fp->ar, FN_COS,     args[0]);
            if (!strcmp(name, "tanh"))    return f_mk_unary(fp->ar, FN_TANH,    args[0]);
            if (!strcmp(name, "erf"))     return f_mk_unary(fp->ar, FN_ERF,     args[0]);
            if (!strcmp(name, "atan"))    return f_mk_unary(fp->ar, FN_ATAN,    args[0]);
            if (!strcmp(name, "abs"))     return f_mk_unary(fp->ar, FN_ABS,     args[0]);
            if (!strcmp(name, "step"))    return f_mk_unary(fp->ar, FN_STEP,    args[0]);
            if (!strcmp(name, "sigmoid")) return f_mk_unary(fp->ar, FN_SIGMOID, args[0]);
        } else if (nargs == 2) {
            if (!strcmp(name, "max"))     return f_mk_binary(fp->ar, FN_MAX,    args[0], args[1]);
            if (!strcmp(name, "min"))     return f_mk_binary(fp->ar, FN_MIN,    args[0], args[1]);
            if (!strcmp(name, "pow"))     return f_mk_binary(fp->ar, FN_POW,    args[0], args[1]);
        } else if (nargs == 3) {
            if (!strcmp(name, "where"))   return f_mk(fp->ar, FN_WHERE, args[0], args[1], args[2]);
        }
        char m[96];
        snprintf(m, sizeof(m), "unknown function '%s' with %d argument(s)", name, nargs);
        fp_err(fp, m);
        return -1;
    }

    fp_err(fp, "unexpected token in expression");
    return -1;
}

static int fp_parse_unary(FParser *fp) {
    fp_skip_ws(fp);
    if (fp->failed) return -1;
    if (*fp->p == '+' || *fp->p == '-') {
        if (fp->depth >= TKM_FORMULA_MAX_DEPTH) {
            fp_err(fp, "expression nesting too deep");
            return -1;
        }
        char op = *fp->p++;
        fp->depth++;
        int v = fp_parse_unary(fp);
        fp->depth--;
        if (fp->failed) return -1;
        return (op == '-') ? f_mk_unary(fp->ar, FN_NEG, v) : v;
    }
    return fp_parse_primary(fp);
}

static int fp_parse_product(FParser *fp) {
    int lhs = fp_parse_unary(fp);
    while (!fp->failed) {
        fp_skip_ws(fp);
        char op = *fp->p;
        if (op != '*' && op != '/') break;
        fp->p++;
        int rhs = fp_parse_unary(fp);
        if (fp->failed) return -1;
        lhs = f_mk_binary(fp->ar, (op == '*') ? FN_MUL : FN_DIV, lhs, rhs);
    }
    return lhs;
}

static int fp_parse_sum(FParser *fp) {
    int lhs = fp_parse_product(fp);
    while (!fp->failed) {
        fp_skip_ws(fp);
        char op = *fp->p;
        if (op != '+' && op != '-') break;
        fp->p++;
        int rhs = fp_parse_product(fp);
        if (fp->failed) return -1;
        lhs = f_mk_binary(fp->ar, (op == '+') ? FN_ADD : FN_SUB, lhs, rhs);
    }
    return lhs;
}

static int farena_parse(TkmFArena *ar, const char *expr, char *err_buf, size_t err_cap) {
    if (!expr || !expr[0]) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "empty expression");
        return -1;
    }
    FParser fp;
    fp.ar     = ar;
    fp.src    = expr;
    fp.p      = expr;
    fp.depth  = 0;
    fp.failed = 0;
    fp.err[0] = '\0';
    int root = fp_parse_sum(&fp);
    fp_skip_ws(&fp);
    if (!fp.failed && *fp.p != '\0') {
        fp_err(&fp, "unexpected trailing characters");
    }
    if (fp.failed || ar->oom || root < 0) {
        if (err_buf && err_cap > 0) {
            snprintf(err_buf, err_cap, "%s", ar->oom ? "out of memory" : fp.err);
        }
        return -1;
    }
    return root;
}

/* =========================================================================
   FP64 Evaluator on DAG
   ========================================================================= */
int tkm_formula_eval_f64(const char *expr, double x, double w, double fval, double *out_val) {
    if (!expr || !out_val) return 0;
    TkmFArena ar;
    farena_init(&ar);
    int root = farena_parse(&ar, expr, NULL, 0);
    if (root < 0) {
        farena_free(&ar);
        return 0;
    }
    double *vals = (double*)malloc((size_t)ar.count * sizeof(double));
    if (!vals) {
        farena_free(&ar);
        return 0;
    }
    for (int i = 0; i < ar.count; i++) {
        const TkmFNode *n = &ar.nodes[i];
        double a = (n->a >= 0) ? vals[n->a] : 0.0;
        double b = (n->b >= 0) ? vals[n->b] : 0.0;
        double c = (n->c >= 0) ? vals[n->c] : 0.0;
        double r = 0.0;
        switch (n->kind) {
            case FN_CONST:   r = n->val; break;
            case FN_X:       r = x; break;
            case FN_W:       r = w; break;
            case FN_FVAL:    r = fval; break;
            case FN_NEG:     r = -a; break;
            case FN_ADD:     r = a + b; break;
            case FN_SUB:     r = a - b; break;
            case FN_MUL:     r = a * b; break;
            case FN_DIV:     r = a / b; break;
            case FN_POW:     r = pow(a, b); break;
            case FN_MAX:     r = fmax(a, b); break;
            case FN_MIN:     r = fmin(a, b); break;
            case FN_EXP:     r = exp(a); break;
            case FN_LOG:     r = log(a); break;
            case FN_LOG1P:   r = log1p(a); break;
            case FN_SQRT:    r = sqrt(a); break;
            case FN_RSQRT:   r = 1.0 / sqrt(a); break;
            case FN_SIN:     r = sin(a); break;
            case FN_COS:     r = cos(a); break;
            case FN_TANH:    r = tanh(a); break;
            case FN_ERF:     r = erf(a); break;
            case FN_ATAN:    r = atan(a); break;
            case FN_ABS:     r = fabs(a); break;
            case FN_STEP:    r = (a > 0.0) ? 1.0 : 0.0; break;
            case FN_SIGMOID: r = eval_sigmoid_f64(a); break;
            case FN_WHERE:   r = (a > 0.0) ? b : c; break;
        }
        vals[i] = r;
    }
    double res = vals[root];
    free(vals);
    farena_free(&ar);
    *out_val = res;
    return 1;
}

int tkm_formula_validate(const char *expr, char *err_buf, size_t err_cap) {
    TkmFArena ar;
    farena_init(&ar);
    int root = farena_parse(&ar, expr, err_buf, err_cap);
    farena_free(&ar);
    return (root >= 0) ? 1 : 0;
}

/* =========================================================================
   Symbolic Auto-Differentiation (Memoized over DAG)
   ========================================================================= */
static int f_diff_rec(TkmFArena *ar, int id, TkmFKind var_kind, int *memo, int memo_cap, int depth) {
    if (id < 0 || ar->oom || depth > TKM_FORMULA_MAX_AST_DEPTH) return -1;
    if (id < memo_cap && memo[id] >= 0) return memo[id];

    /* Copy node fields by value because ar->nodes may realloc during f_mk! */
    TkmFNode n = ar->nodes[id];
    int res = -1;

    switch (n.kind) {
        case FN_CONST:
            res = f_const(ar, 0.0);
            break;
        case FN_X:
        case FN_W:
        case FN_FVAL:
            res = f_const(ar, (n.kind == var_kind) ? 1.0 : 0.0);
            break;
        case FN_NEG: {
            int da = f_diff_rec(ar, n.a, var_kind, memo, memo_cap, depth + 1);
            if (da < 0) return -1;
            res = f_mk_unary(ar, FN_NEG, da);
            break;
        }
        case FN_ADD: {
            int da = f_diff_rec(ar, n.a, var_kind, memo, memo_cap, depth + 1);
            int db = f_diff_rec(ar, n.b, var_kind, memo, memo_cap, depth + 1);
            if (da < 0 || db < 0) return -1;
            res = f_mk_binary(ar, FN_ADD, da, db);
            break;
        }
        case FN_SUB: {
            int da = f_diff_rec(ar, n.a, var_kind, memo, memo_cap, depth + 1);
            int db = f_diff_rec(ar, n.b, var_kind, memo, memo_cap, depth + 1);
            if (da < 0 || db < 0) return -1;
            res = f_mk_binary(ar, FN_SUB, da, db);
            break;
        }
        case FN_MUL: {
            int da = f_diff_rec(ar, n.a, var_kind, memo, memo_cap, depth + 1);
            int db = f_diff_rec(ar, n.b, var_kind, memo, memo_cap, depth + 1);
            if (da < 0 || db < 0) return -1;
            int t1 = f_mk_binary(ar, FN_MUL, da, n.b);
            int t2 = f_mk_binary(ar, FN_MUL, n.a, db);
            res = f_mk_binary(ar, FN_ADD, t1, t2);
            break;
        }
        case FN_DIV: {
            int da = f_diff_rec(ar, n.a, var_kind, memo, memo_cap, depth + 1);
            int db = f_diff_rec(ar, n.b, var_kind, memo, memo_cap, depth + 1);
            if (da < 0 || db < 0) return -1;
            if (f_is_const_eq(ar, db, 0.0)) {
                res = f_mk_binary(ar, FN_DIV, da, n.b);
            } else {
                int num = f_mk_binary(ar, FN_SUB,
                                      f_mk_binary(ar, FN_MUL, da, n.b),
                                      f_mk_binary(ar, FN_MUL, n.a, db));
                int den = f_mk_binary(ar, FN_MUL, n.b, n.b);
                res = f_mk_binary(ar, FN_DIV, num, den);
            }
            break;
        }
        case FN_POW: {
            int da = f_diff_rec(ar, n.a, var_kind, memo, memo_cap, depth + 1);
            int db = f_diff_rec(ar, n.b, var_kind, memo, memo_cap, depth + 1);
            if (da < 0 || db < 0) return -1;
            double vc = 0.0;
            if (f_is_const(ar, n.b, &vc)) {
                int c_node  = f_const(ar, vc);
                int cm1     = f_const(ar, vc - 1.0);
                int p       = f_mk_binary(ar, FN_POW, n.a, cm1);
                res = f_mk_binary(ar, FN_MUL, f_mk_binary(ar, FN_MUL, c_node, p), da);
            } else if (f_is_const_eq(ar, da, 0.0)) {
                int lga = f_mk_unary(ar, FN_LOG, n.a);
                res = f_mk_binary(ar, FN_MUL, f_mk_binary(ar, FN_MUL, id, lga), db);
            } else {
                int t1 = f_mk_binary(ar, FN_MUL, db, f_mk_unary(ar, FN_LOG, n.a));
                int t2 = f_mk_binary(ar, FN_DIV, f_mk_binary(ar, FN_MUL, n.b, da), n.a);
                res = f_mk_binary(ar, FN_MUL, id, f_mk_binary(ar, FN_ADD, t1, t2));
            }
            break;
        }
        case FN_EXP: {
            int da = f_diff_rec(ar, n.a, var_kind, memo, memo_cap, depth + 1);
            if (da < 0) return -1;
            res = f_mk_binary(ar, FN_MUL, id, da);
            break;
        }
        case FN_LOG: {
            int da = f_diff_rec(ar, n.a, var_kind, memo, memo_cap, depth + 1);
            if (da < 0) return -1;
            res = f_mk_binary(ar, FN_DIV, da, n.a);
            break;
        }
        case FN_LOG1P: {
            int da = f_diff_rec(ar, n.a, var_kind, memo, memo_cap, depth + 1);
            if (da < 0) return -1;
            res = f_mk_binary(ar, FN_DIV, da, f_mk_binary(ar, FN_ADD, f_const(ar, 1.0), n.a));
            break;
        }
        case FN_SQRT: {
            int da = f_diff_rec(ar, n.a, var_kind, memo, memo_cap, depth + 1);
            if (da < 0) return -1;
            int rs = f_mk_unary(ar, FN_RSQRT, n.a);
            res = f_mk_binary(ar, FN_MUL, f_mk_binary(ar, FN_MUL, f_const(ar, 0.5), rs), da);
            break;
        }
        case FN_RSQRT: {
            int da = f_diff_rec(ar, n.a, var_kind, memo, memo_cap, depth + 1);
            if (da < 0) return -1;
            int r3 = f_mk_binary(ar, FN_MUL, f_mk_binary(ar, FN_MUL, id, id), id);
            res = f_mk_binary(ar, FN_MUL, f_mk_binary(ar, FN_MUL, f_const(ar, -0.5), r3), da);
            break;
        }
        case FN_SIN: {
            int da = f_diff_rec(ar, n.a, var_kind, memo, memo_cap, depth + 1);
            if (da < 0) return -1;
            res = f_mk_binary(ar, FN_MUL, f_mk_unary(ar, FN_COS, n.a), da);
            break;
        }
        case FN_COS: {
            int da = f_diff_rec(ar, n.a, var_kind, memo, memo_cap, depth + 1);
            if (da < 0) return -1;
            res = f_mk_binary(ar, FN_MUL, f_mk_unary(ar, FN_NEG, f_mk_unary(ar, FN_SIN, n.a)), da);
            break;
        }
        case FN_TANH: {
            int da = f_diff_rec(ar, n.a, var_kind, memo, memo_cap, depth + 1);
            if (da < 0) return -1;
            int sq = f_mk_binary(ar, FN_MUL, id, id);
            int om = f_mk_binary(ar, FN_SUB, f_const(ar, 1.0), sq);
            res = f_mk_binary(ar, FN_MUL, om, da);
            break;
        }
        case FN_ERF: {
            int da = f_diff_rec(ar, n.a, var_kind, memo, memo_cap, depth + 1);
            if (da < 0) return -1;
            int sq = f_mk_binary(ar, FN_MUL, n.a, n.a);
            int ex = f_mk_unary(ar, FN_EXP, f_mk_unary(ar, FN_NEG, sq));
            res = f_mk_binary(ar, FN_MUL, f_mk_binary(ar, FN_MUL, f_const(ar, TKM_2_SQRTPI_F64), ex), da);
            break;
        }
        case FN_ATAN: {
            int da = f_diff_rec(ar, n.a, var_kind, memo, memo_cap, depth + 1);
            if (da < 0) return -1;
            int den = f_mk_binary(ar, FN_ADD, f_const(ar, 1.0), f_mk_binary(ar, FN_MUL, n.a, n.a));
            res = f_mk_binary(ar, FN_DIV, da, den);
            break;
        }
        case FN_ABS: {
            int da = f_diff_rec(ar, n.a, var_kind, memo, memo_cap, depth + 1);
            if (da < 0) return -1;
            int sgn = f_mk(ar, FN_WHERE, n.a, f_const(ar, 1.0), f_const(ar, -1.0));
            res = f_mk_binary(ar, FN_MUL, sgn, da);
            break;
        }
        case FN_STEP:
            res = f_const(ar, 0.0);
            break;
        case FN_SIGMOID: {
            int da = f_diff_rec(ar, n.a, var_kind, memo, memo_cap, depth + 1);
            if (da < 0) return -1;
            int om = f_mk_binary(ar, FN_SUB, f_const(ar, 1.0), id);
            res = f_mk_binary(ar, FN_MUL, f_mk_binary(ar, FN_MUL, id, om), da);
            break;
        }
        case FN_MAX: {
            int da = f_diff_rec(ar, n.a, var_kind, memo, memo_cap, depth + 1);
            int db = f_diff_rec(ar, n.b, var_kind, memo, memo_cap, depth + 1);
            if (da < 0 || db < 0) return -1;
            res = f_mk(ar, FN_WHERE, f_mk_binary(ar, FN_SUB, n.a, n.b), da, db);
            break;
        }
        case FN_MIN: {
            int da = f_diff_rec(ar, n.a, var_kind, memo, memo_cap, depth + 1);
            int db = f_diff_rec(ar, n.b, var_kind, memo, memo_cap, depth + 1);
            if (da < 0 || db < 0) return -1;
            res = f_mk(ar, FN_WHERE, f_mk_binary(ar, FN_SUB, n.b, n.a), da, db);
            break;
        }
        case FN_WHERE: {
            int db = f_diff_rec(ar, n.b, var_kind, memo, memo_cap, depth + 1);
            int dc = f_diff_rec(ar, n.c, var_kind, memo, memo_cap, depth + 1);
            if (db < 0 || dc < 0) return -1;
            res = f_mk(ar, FN_WHERE, n.a, db, dc);
            break;
        }
    }

    if (id < memo_cap) memo[id] = res;
    return res;
}

/* =========================================================================
   AST -> Canonical Formula String Serializer
   ========================================================================= */
static void f_print_const_formula(FStrBuf *sb, double v) {
    if (v == (double)(long long)v && fabs(v) < 1e12) {
        fsb_printf(sb, "%.1f", v);
    } else {
        fsb_printf(sb, "%.15g", v);
    }
}

static void f_serialize_rec(const TkmFArena *ar, int id, FStrBuf *sb, int depth) {
    if (sb->oom || id < 0 || id >= ar->count) return;
    if (depth > TKM_FORMULA_MAX_AST_DEPTH) { fsb_fail(sb); return; }
    const TkmFNode *n = &ar->nodes[id];
    switch (n->kind) {
        case FN_CONST: f_print_const_formula(sb, n->val); break;
        case FN_X:     fsb_printf(sb, "x"); break;
        case FN_W:     fsb_printf(sb, "w"); break;
        case FN_FVAL:  fsb_printf(sb, "fval"); break;
        case FN_NEG:   fsb_printf(sb, "(-"); f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_ADD:   fsb_printf(sb, "("); f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, " + "); f_serialize_rec(ar, n->b, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_SUB:   fsb_printf(sb, "("); f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, " - "); f_serialize_rec(ar, n->b, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_MUL:   fsb_printf(sb, "("); f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, " * "); f_serialize_rec(ar, n->b, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_DIV:   fsb_printf(sb, "("); f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, " / "); f_serialize_rec(ar, n->b, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_POW:   fsb_printf(sb, "pow("); f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ", "); f_serialize_rec(ar, n->b, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_MAX:   fsb_printf(sb, "max("); f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ", "); f_serialize_rec(ar, n->b, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_MIN:   fsb_printf(sb, "min("); f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ", "); f_serialize_rec(ar, n->b, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_EXP:     fsb_printf(sb, "exp(");     f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_LOG:     fsb_printf(sb, "log(");     f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_LOG1P:   fsb_printf(sb, "log1p(");   f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_SQRT:    fsb_printf(sb, "sqrt(");    f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_RSQRT:   fsb_printf(sb, "rsqrt(");   f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_SIN:     fsb_printf(sb, "sin(");     f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_COS:     fsb_printf(sb, "cos(");     f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_TANH:    fsb_printf(sb, "tanh(");    f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_ERF:     fsb_printf(sb, "erf(");     f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_ATAN:    fsb_printf(sb, "atan(");    f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_ABS:     fsb_printf(sb, "abs(");     f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_STEP:    fsb_printf(sb, "step(");    f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_SIGMOID: fsb_printf(sb, "sigmoid("); f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_WHERE:
            fsb_printf(sb, "where(");
            f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ", ");
            f_serialize_rec(ar, n->b, sb, depth + 1); fsb_printf(sb, ", ");
            f_serialize_rec(ar, n->c, sb, depth + 1);
            fsb_printf(sb, ")");
            break;
    }
}

char *tkm_formula_diff_string(const char *fwd_expr, const char *var_name,
                              char *err_buf, size_t err_cap) {
    if (!fwd_expr || !var_name) return NULL;
    TkmFKind vk = (!strcmp(var_name, "x")) ? FN_X :
                  (!strcmp(var_name, "w")) ? FN_W : FN_CONST;
    if (vk == FN_CONST) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "unsupported diff variable '%s'", var_name);
        return NULL;
    }
    TkmFArena ar;
    farena_init(&ar);
    int root = farena_parse(&ar, fwd_expr, err_buf, err_cap);
    if (root < 0) {
        farena_free(&ar);
        return NULL;
    }
    int memo_cap = ar.count;
    int *memo = (int*)malloc((size_t)memo_cap * sizeof(int));
    if (!memo) {
        farena_free(&ar);
        return NULL;
    }
    for (int i = 0; i < memo_cap; i++) memo[i] = -1;
    int droot = f_diff_rec(&ar, root, vk, memo, memo_cap, 0);
    free(memo);
    if (droot < 0 || ar.oom) {
        if (err_buf && err_cap > 0) {
            snprintf(err_buf, err_cap, "%s", ar.oom ? "out of memory" : "differentiation depth exceeded");
        }
        farena_free(&ar);
        return NULL;
    }
    FStrBuf sb;
    fsb_init(&sb);
    f_serialize_rec(&ar, droot, &sb, 0);
    farena_free(&ar);
    if (sb.oom || !sb.buf) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "serialization failed (out of memory or depth exceeded)");
        free(sb.buf);
        return NULL;
    }
    return sb.buf;
}

/* =========================================================================
   DAG CSE CUDA Code Generator
   ========================================================================= */
static int f_is_leaf(TkmFKind k) {
    return (k == FN_CONST || k == FN_X || k == FN_W || k == FN_FVAL);
}

static int f_is_expensive(TkmFKind k) {
    switch (k) {
        case FN_EXP: case FN_LOG: case FN_LOG1P: case FN_SQRT: case FN_RSQRT:
        case FN_SIN: case FN_COS: case FN_TANH:  case FN_ERF:  case FN_ATAN:
        case FN_POW: case FN_SIGMOID:
            return 1;
        default:
            return 0;
    }
}

static void f_mark_reach(const TkmFArena *ar, int id, int *ref_cnt, uint8_t *vis, int depth) {
    if (id < 0 || id >= ar->count || depth > TKM_FORMULA_MAX_AST_DEPTH) return;
    ref_cnt[id]++;
    if (vis[id]) return;
    vis[id] = 1;
    const TkmFNode *n = &ar->nodes[id];
    if (n->a >= 0) f_mark_reach(ar, n->a, ref_cnt, vis, depth + 1);
    if (n->b >= 0) f_mark_reach(ar, n->b, ref_cnt, vis, depth + 1);
    if (n->c >= 0) f_mark_reach(ar, n->c, ref_cnt, vis, depth + 1);
}

static void f_emit_cuda_const_safe(FStrBuf *sb, double v) {
    if (!isfinite(v)) {
        if (isnan(v)) fsb_printf(sb, "__int_as_float(0x7fc00000)");
        else          fsb_printf(sb, "%s__int_as_float(0x7f800000)", (v < 0.0) ? "-" : "");
        return;
    }
    char tmp[48];
    snprintf(tmp, sizeof(tmp), "%.9g", v);
    int has_dot_or_e = 0;
    for (const char *p = tmp; *p; p++) {
        if (*p == '.' || *p == 'e' || *p == 'E') { has_dot_or_e = 1; break; }
    }
    if (has_dot_or_e) fsb_printf(sb, "%sf", tmp);
    else              fsb_printf(sb, "%s.0f", tmp);
}

static void f_emit_cuda_node(const TkmFArena *ar, int id, const int *tmp_id,
                             const char *x_name, const char *w_name,
                             int allow_tmp_ref, FStrBuf *sb, int depth) {
    if (sb->oom || id < 0 || id >= ar->count) return;
    if (depth > TKM_FORMULA_MAX_AST_DEPTH) { fsb_fail(sb); return; }
    if (allow_tmp_ref && tmp_id[id] >= 0) {
        fsb_printf(sb, "_t%d", tmp_id[id]);
        return;
    }
    const TkmFNode *n = &ar->nodes[id];
    switch (n->kind) {
        case FN_CONST: f_emit_cuda_const_safe(sb, n->val); break;
        case FN_X:     fsb_printf(sb, "(%s)", x_name ? x_name : "0.0f"); break;
        case FN_W:     fsb_printf(sb, "(%s)", w_name ? w_name : "1.0f"); break;
        case FN_FVAL:  fsb_printf(sb, "fval"); break;
        case FN_NEG:
            fsb_printf(sb, "(-");
            f_emit_cuda_node(ar, n->a, tmp_id, x_name, w_name, 1, sb, depth + 1);
            fsb_printf(sb, ")");
            break;
        case FN_ADD:
            fsb_printf(sb, "(");
            f_emit_cuda_node(ar, n->a, tmp_id, x_name, w_name, 1, sb, depth + 1);
            fsb_printf(sb, " + ");
            f_emit_cuda_node(ar, n->b, tmp_id, x_name, w_name, 1, sb, depth + 1);
            fsb_printf(sb, ")");
            break;
        case FN_SUB:
            fsb_printf(sb, "(");
            f_emit_cuda_node(ar, n->a, tmp_id, x_name, w_name, 1, sb, depth + 1);
            fsb_printf(sb, " - ");
            f_emit_cuda_node(ar, n->b, tmp_id, x_name, w_name, 1, sb, depth + 1);
            fsb_printf(sb, ")");
            break;
        case FN_MUL:
            fsb_printf(sb, "(");
            f_emit_cuda_node(ar, n->a, tmp_id, x_name, w_name, 1, sb, depth + 1);
            fsb_printf(sb, " * ");
            f_emit_cuda_node(ar, n->b, tmp_id, x_name, w_name, 1, sb, depth + 1);
            fsb_printf(sb, ")");
            break;
        case FN_DIV:
            fsb_printf(sb, "(");
            f_emit_cuda_node(ar, n->a, tmp_id, x_name, w_name, 1, sb, depth + 1);
            fsb_printf(sb, " / ");
            f_emit_cuda_node(ar, n->b, tmp_id, x_name, w_name, 1, sb, depth + 1);
            fsb_printf(sb, ")");
            break;
        case FN_POW:
            fsb_printf(sb, "powf(");
            f_emit_cuda_node(ar, n->a, tmp_id, x_name, w_name, 1, sb, depth + 1);
            fsb_printf(sb, ", ");
            f_emit_cuda_node(ar, n->b, tmp_id, x_name, w_name, 1, sb, depth + 1);
            fsb_printf(sb, ")");
            break;
        case FN_MAX:
            fsb_printf(sb, "fmaxf(");
            f_emit_cuda_node(ar, n->a, tmp_id, x_name, w_name, 1, sb, depth + 1);
            fsb_printf(sb, ", ");
            f_emit_cuda_node(ar, n->b, tmp_id, x_name, w_name, 1, sb, depth + 1);
            fsb_printf(sb, ")");
            break;
        case FN_MIN:
            fsb_printf(sb, "fminf(");
            f_emit_cuda_node(ar, n->a, tmp_id, x_name, w_name, 1, sb, depth + 1);
            fsb_printf(sb, ", ");
            f_emit_cuda_node(ar, n->b, tmp_id, x_name, w_name, 1, sb, depth + 1);
            fsb_printf(sb, ")");
            break;
        case FN_EXP:
            fsb_printf(sb, "expf("); f_emit_cuda_node(ar, n->a, tmp_id, x_name, w_name, 1, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_LOG:
            fsb_printf(sb, "logf("); f_emit_cuda_node(ar, n->a, tmp_id, x_name, w_name, 1, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_LOG1P:
            fsb_printf(sb, "log1pf("); f_emit_cuda_node(ar, n->a, tmp_id, x_name, w_name, 1, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_SQRT:
            fsb_printf(sb, "sqrtf("); f_emit_cuda_node(ar, n->a, tmp_id, x_name, w_name, 1, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_RSQRT:
            fsb_printf(sb, "rsqrtf("); f_emit_cuda_node(ar, n->a, tmp_id, x_name, w_name, 1, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_SIN:
            fsb_printf(sb, "sinf("); f_emit_cuda_node(ar, n->a, tmp_id, x_name, w_name, 1, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_COS:
            fsb_printf(sb, "cosf("); f_emit_cuda_node(ar, n->a, tmp_id, x_name, w_name, 1, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_TANH:
            fsb_printf(sb, "tanhf("); f_emit_cuda_node(ar, n->a, tmp_id, x_name, w_name, 1, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_ERF:
            fsb_printf(sb, "erff("); f_emit_cuda_node(ar, n->a, tmp_id, x_name, w_name, 1, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_ATAN:
            fsb_printf(sb, "atanf("); f_emit_cuda_node(ar, n->a, tmp_id, x_name, w_name, 1, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_ABS:
            fsb_printf(sb, "fabsf("); f_emit_cuda_node(ar, n->a, tmp_id, x_name, w_name, 1, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_STEP:
            fsb_printf(sb, "((");
            f_emit_cuda_node(ar, n->a, tmp_id, x_name, w_name, 1, sb, depth + 1);
            fsb_printf(sb, " > 0.0f) ? 1.0f : 0.0f)");
            break;
        case FN_SIGMOID:
            fsb_printf(sb, "tkm_sigmoidf(");
            f_emit_cuda_node(ar, n->a, tmp_id, x_name, w_name, 1, sb, depth + 1);
            fsb_printf(sb, ")");
            break;
        case FN_WHERE:
            fsb_printf(sb, "((");
            f_emit_cuda_node(ar, n->a, tmp_id, x_name, w_name, 1, sb, depth + 1);
            fsb_printf(sb, " > 0.0f) ? ");
            f_emit_cuda_node(ar, n->b, tmp_id, x_name, w_name, 1, sb, depth + 1);
            fsb_printf(sb, " : ");
            f_emit_cuda_node(ar, n->c, tmp_id, x_name, w_name, 1, sb, depth + 1);
            fsb_printf(sb, ")");
            break;
    }
}

static int f_is_ident_char(unsigned char c) {
    return isalnum(c) || c == '_';
}

/* Whole-token check whether `haystack` references scalar variable/member `var`
 * (e.g. "grad" or "dy.x") without matching substrings like "grad2" or "dy.xy". */
static int f_str_refs_var(const char *haystack, const char *var) {
    if (!haystack || !var || !var[0]) return 0;
    size_t vlen = strlen(var);
    const char *p = haystack;
    while ((p = strstr(p, var)) != NULL) {
        int left_ok = (p == haystack) ||
                      (!f_is_ident_char((unsigned char)p[-1]) && p[-1] != '.');
        unsigned char rc = (unsigned char)p[vlen];
        int right_ok = (rc == '\0') || (!f_is_ident_char(rc) && rc != '.');
        if (left_ok && right_ok) return 1;
        p++;
    }
    return 0;
}

/* Append `src` to `sb`, replacing every whole-token occurrence of `var` with `repl`. */
static void fsb_append_replace_var(FStrBuf *sb, const char *src, const char *var, const char *repl) {
    if (!src) return;
    if (!var || !var[0] || !repl) {
        fsb_printf(sb, "%s", src);
        return;
    }
    size_t vlen = strlen(var);
    const char *p = src;
    while (*p) {
        const char *hit = strstr(p, var);
        if (!hit) {
            fsb_printf(sb, "%s", p);
            break;
        }
        int left_ok = (hit == src) ||
                      (!f_is_ident_char((unsigned char)hit[-1]) && hit[-1] != '.');
        unsigned char rc = (unsigned char)hit[vlen];
        int right_ok = (rc == '\0') || (!f_is_ident_char(rc) && rc != '.');
        if (left_ok && right_ok) {
            if (hit > p) fsb_printf(sb, "%.*s", (int)(hit - p), p);
            fsb_printf(sb, "%s", repl);
            p = hit + vlen;
        } else {
            fsb_printf(sb, "%.*s", (int)(hit - p) + 1, p);
            p = hit + 1;
        }
    }
}

/* Check whether expression `id` directly references leaf `target_kind` (FN_X or FN_W)
 * outside already-hoisted CSE temporaries (which are evaluated before output stores). */
static int f_expr_uses_unhoisted_leaf(const TkmFArena *ar, int id, const int *tmp_id,
                                      int target_kind, uint8_t *seen, int depth) {
    if (id < 0 || id >= ar->count || depth > TKM_FORMULA_MAX_AST_DEPTH || seen[id]) return 0;
    seen[id] = 1;
    if (tmp_id && tmp_id[id] >= 0) return 0;
    const TkmFNode *n = &ar->nodes[id];
    if (n->kind == target_kind) return 1;
    if (n->a >= 0 && f_expr_uses_unhoisted_leaf(ar, n->a, tmp_id, target_kind, seen, depth + 1)) return 1;
    if (n->b >= 0 && f_expr_uses_unhoisted_leaf(ar, n->b, tmp_id, target_kind, seen, depth + 1)) return 1;
    if (n->c >= 0 && f_expr_uses_unhoisted_leaf(ar, n->c, tmp_id, target_kind, seen, depth + 1)) return 1;
    return 0;
}

static int f_stmt_reads_var(const TkmFArena *ar, int root, const int *tmp_id,
                            const char *assign, const char *x_name, const char *w_name,
                            const char *var, uint8_t *seen) {
    if (!var || !var[0]) return 0;
    if (f_str_refs_var(assign, var)) return 1;
    if (root >= 0 && x_name && strcmp(var, x_name) == 0) {
        memset(seen, 0, (size_t)ar->count);
        if (f_expr_uses_unhoisted_leaf(ar, root, tmp_id, FN_X, seen, 0)) return 1;
    }
    if (root >= 0 && w_name && strcmp(var, w_name) == 0) {
        memset(seen, 0, (size_t)ar->count);
        if (f_expr_uses_unhoisted_leaf(ar, root, tmp_id, FN_W, seen, 0)) return 1;
    }
    return 0;
}

char *tkm_formula_emit_cuda_joint_cse(const char *expr1, const char *dst1, const char *assign1,
                                      const char *expr2, const char *dst2, const char *assign2,
                                      const char *x_name, const char *w_name,
                                      const char *indent) {
    TkmFArena ar;
    farena_init(&ar);
    int r1 = expr1 ? farena_parse(&ar, expr1, NULL, 0) : -1;
    int r2 = expr2 ? farena_parse(&ar, expr2, NULL, 0) : -1;
    if ((expr1 && r1 < 0) || (expr2 && r2 < 0) || (r1 < 0 && r2 < 0)) {
        farena_free(&ar);
        return NULL;
    }

    int *ref_cnt = (int*)calloc((size_t)ar.count, sizeof(int));
    uint8_t *vis = (uint8_t*)calloc((size_t)ar.count, sizeof(uint8_t));
    int *tmp_id  = (int*)malloc((size_t)ar.count * sizeof(int));
    if (!ref_cnt || !vis || !tmp_id) {
        free(ref_cnt); free(vis); free(tmp_id); farena_free(&ar);
        return NULL;
    }
    for (int i = 0; i < ar.count; i++) tmp_id[i] = -1;

    if (r1 >= 0) f_mark_reach(&ar, r1, ref_cnt, vis, 0);
    if (r2 >= 0) f_mark_reach(&ar, r2, ref_cnt, vis, 0);

    const char *ind = indent ? indent : "";
    FStrBuf sb;
    fsb_init(&sb);
    fsb_printf(&sb, "%s{\n", ind);

    int next_tmp = 0;
    for (int i = 0; i < ar.count; i++) {
        if (!vis[i]) continue;
        if (f_is_leaf(ar.nodes[i].kind)) continue;
        /* Hoist shared subexpressions (ref_cnt >= 2) or expensive transcendentals used >= 1
         * if they are not already the sole root expression */
        int is_root_only = ((i == r1 && r2 < 0 && ref_cnt[i] == 1) ||
                            (i == r2 && r1 < 0 && ref_cnt[i] == 1));
        if (ref_cnt[i] >= 2 || (f_is_expensive(ar.nodes[i].kind) && !is_root_only)) {
            int tid = next_tmp++;
            fsb_printf(&sb, "%s  const float _t%d = ", ind, tid);
            f_emit_cuda_node(&ar, i, tmp_id, x_name, w_name, 0, &sb, 0);
            fsb_printf(&sb, ";\n");
            tmp_id[i] = tid;
        }
    }

    int has1 = (r1 >= 0 && dst1 && assign1);
    int has2 = (r2 >= 0 && dst2 && assign2);

    /* Dependency-aware scheduling of the two output statements:
     * Prevent WAR (write-after-read) hazards where emitting stmt1 before stmt2
     * clobbers a variable (e.g. `grad` or `x`) still read by stmt2. */
    int emit_2_first = 0;
    int snapshot_dst1 = 0;
    if (has1 && has2 && strcmp(dst1, dst2) != 0) {
        int s2_reads_dst1 = f_stmt_reads_var(&ar, r2, tmp_id, assign2, x_name, w_name, dst1, vis);
        int s1_reads_dst2 = f_stmt_reads_var(&ar, r1, tmp_id, assign1, x_name, w_name, dst2, vis);
        if (s2_reads_dst1 && !s1_reads_dst2) {
            emit_2_first = 1;
        } else if (s1_reads_dst2 && s2_reads_dst1) {
            /* Mutual dependency: snapshot pre-update dst1 before stmt1 writes it */
            snapshot_dst1 = 1;
        }
    }

    if (emit_2_first) {
        fsb_printf(&sb, "%s  %s %s ", ind, dst2, assign2);
        f_emit_cuda_node(&ar, r2, tmp_id, x_name, w_name, 1, &sb, 0);
        fsb_printf(&sb, ";\n");
        fsb_printf(&sb, "%s  %s %s ", ind, dst1, assign1);
        f_emit_cuda_node(&ar, r1, tmp_id, x_name, w_name, 1, &sb, 0);
        fsb_printf(&sb, ";\n");
    } else if (snapshot_dst1) {
        const char *orig_tmp = "_orig_0";
        const char *x2 = (x_name && strcmp(dst1, x_name) == 0) ? orig_tmp : x_name;
        const char *w2 = (w_name && strcmp(dst1, w_name) == 0) ? orig_tmp : w_name;
        fsb_printf(&sb, "%s  const float %s = %s;\n", ind, orig_tmp, dst1);
        fsb_printf(&sb, "%s  %s %s ", ind, dst1, assign1);
        f_emit_cuda_node(&ar, r1, tmp_id, x_name, w_name, 1, &sb, 0);
        fsb_printf(&sb, ";\n");
        fsb_printf(&sb, "%s  %s ", ind, dst2);
        fsb_append_replace_var(&sb, assign2, dst1, orig_tmp);
        fsb_printf(&sb, " ");
        f_emit_cuda_node(&ar, r2, tmp_id, x2, w2, 1, &sb, 0);
        fsb_printf(&sb, ";\n");
    } else {
        if (has1) {
            fsb_printf(&sb, "%s  %s %s ", ind, dst1, assign1);
            f_emit_cuda_node(&ar, r1, tmp_id, x_name, w_name, 1, &sb, 0);
            fsb_printf(&sb, ";\n");
        }
        if (has2) {
            fsb_printf(&sb, "%s  %s %s ", ind, dst2, assign2);
            f_emit_cuda_node(&ar, r2, tmp_id, x_name, w_name, 1, &sb, 0);
            fsb_printf(&sb, ";\n");
        }
    }
    fsb_printf(&sb, "%s}", ind);

    free(ref_cnt);
    free(vis);
    free(tmp_id);
    farena_free(&ar);
    if (sb.oom || !sb.buf) {
        free(sb.buf);
        return NULL;
    }
    return sb.buf;
}

char *tkm_formula_emit_cuda_cse(const char *expr,
                                const char *dst, const char *assign,
                                const char *x_name, const char *w_name,
                                const char *indent) {
    return tkm_formula_emit_cuda_joint_cse(expr, dst, assign, NULL, NULL, NULL, x_name, w_name, indent);
}
