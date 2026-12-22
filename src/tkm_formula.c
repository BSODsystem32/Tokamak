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
    FN_VAR,       /* n->a = variable index in arena->var_names[0..num_vars-1] */
    FN_FVAL,
    FN_NEG,
    FN_NOT,
    FN_ADD,
    FN_SUB,
    FN_MUL,
    FN_DIV,
    FN_POW,
    FN_MOD,
    FN_MAX,
    FN_MIN,
    FN_LT,
    FN_LE,
    FN_GT,
    FN_GE,
    FN_EQ,
    FN_NE,
    FN_AND,
    FN_OR,
    FN_EXP,
    FN_LOG,
    FN_LOG1P,
    FN_SOFTPLUS,
    FN_SQRT,
    FN_RSQRT,
    FN_SIN,
    FN_COS,
    FN_TANH,
    FN_ERF,
    FN_ATAN,
    FN_ABS,
    FN_FLOOR,
    FN_TRUNC,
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
    TkmFNode   *nodes;
    int         count;
    int         cap;
    int         oom;
    const char *var_names[TKM_FORMULA_MAX_VARS];
    int         num_vars;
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
    ar->nodes    = NULL;
    ar->count    = 0;
    ar->cap      = 0;
    ar->oom      = 0;
    ar->num_vars = 0;
    for (int i = 0; i < TKM_FORMULA_MAX_VARS; i++) ar->var_names[i] = NULL;
}

static void farena_set_vars(TkmFArena *ar, const char *const *var_names, int num_vars) {
    ar->num_vars = 0;
    if (!var_names || num_vars <= 0) {
        ar->var_names[0] = "x";
        ar->var_names[1] = "w";
        ar->num_vars = 2;
        return;
    }
    if (num_vars > TKM_FORMULA_MAX_VARS) num_vars = TKM_FORMULA_MAX_VARS;
    for (int i = 0; i < num_vars; i++) {
        ar->var_names[i] = var_names[i];
    }
    ar->num_vars = num_vars;
}

static int farena_find_var(const TkmFArena *ar, const char *name) {
    if (!name) return -1;
    for (int i = 0; i < ar->num_vars; i++) {
        if (ar->var_names[i] && strcmp(ar->var_names[i], name) == 0) return i;
    }
    return -1;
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

static double eval_softplus_f64(double u) {
    return log1p(exp(-fabs(u))) + fmax(u, 0.0);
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
            case FN_NEG:      r = -va; break;
            case FN_NOT:      r = (va > 0.0) ? 0.0 : 1.0; break;
            case FN_EXP:      r = exp(va); break;
            case FN_LOG:      ok = (va > 0.0); if (ok) r = log(va); break;
            case FN_LOG1P:    ok = (va > -1.0); if (ok) r = log1p(va); break;
            case FN_SOFTPLUS: r = eval_softplus_f64(va); break;
            case FN_SQRT:     ok = (va >= 0.0); if (ok) r = sqrt(va); break;
            case FN_RSQRT:    ok = (va > 0.0); if (ok) r = 1.0 / sqrt(va); break;
            case FN_SIN:      r = sin(va); break;
            case FN_COS:      r = cos(va); break;
            case FN_TANH:     r = tanh(va); break;
            case FN_ERF:      r = erf(va); break;
            case FN_ATAN:     r = atan(va); break;
            case FN_ABS:      r = fabs(va); break;
            case FN_FLOOR:    r = floor(va); break;
            case FN_TRUNC:    r = trunc(va); break;
            case FN_STEP:     r = (va > 0.0) ? 1.0 : 0.0; break;
            case FN_SIGMOID:  r = eval_sigmoid_f64(va); break;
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
            case FN_MOD: ok = (vb != 0.0); if (ok) r = fmod(va, vb); break;
            case FN_MAX: r = fmax(va, vb); break;
            case FN_MIN: r = fmin(va, vb); break;
            case FN_LT:  r = (va <  vb) ? 1.0 : 0.0; break;
            case FN_LE:  r = (va <= vb) ? 1.0 : 0.0; break;
            case FN_GT:  r = (va >  vb) ? 1.0 : 0.0; break;
            case FN_GE:  r = (va >= vb) ? 1.0 : 0.0; break;
            case FN_EQ:  r = (va == vb) ? 1.0 : 0.0; break;
            case FN_NE:  r = (va != vb) ? 1.0 : 0.0; break;
            case FN_AND: r = ((va > 0.0) && (vb > 0.0)) ? 1.0 : 0.0; break;
            case FN_OR:  r = ((va > 0.0) || (vb > 0.0)) ? 1.0 : 0.0; break;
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

static int fp_parse_or(FParser *fp);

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
        int v = fp_parse_or(fp);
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
            int vi = farena_find_var(fp->ar, name);
            if (vi >= 0) return f_intern(fp->ar, FN_VAR, vi, -1, -1, 0.0);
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
                args[nargs++] = fp_parse_or(fp);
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
            if (!strcmp(name, "exp"))      return f_mk_unary(fp->ar, FN_EXP,      args[0]);
            if (!strcmp(name, "log") || !strcmp(name, "ln"))
                                           return f_mk_unary(fp->ar, FN_LOG,      args[0]);
            if (!strcmp(name, "log1p"))    return f_mk_unary(fp->ar, FN_LOG1P,    args[0]);
            if (!strcmp(name, "softplus")) return f_mk_unary(fp->ar, FN_SOFTPLUS, args[0]);
            if (!strcmp(name, "sqrt"))     return f_mk_unary(fp->ar, FN_SQRT,     args[0]);
            if (!strcmp(name, "rsqrt"))    return f_mk_unary(fp->ar, FN_RSQRT,    args[0]);
            if (!strcmp(name, "sin"))      return f_mk_unary(fp->ar, FN_SIN,      args[0]);
            if (!strcmp(name, "cos"))      return f_mk_unary(fp->ar, FN_COS,      args[0]);
            if (!strcmp(name, "tanh"))     return f_mk_unary(fp->ar, FN_TANH,     args[0]);
            if (!strcmp(name, "erf"))      return f_mk_unary(fp->ar, FN_ERF,      args[0]);
            if (!strcmp(name, "atan"))     return f_mk_unary(fp->ar, FN_ATAN,     args[0]);
            if (!strcmp(name, "abs"))      return f_mk_unary(fp->ar, FN_ABS,      args[0]);
            if (!strcmp(name, "floor"))    return f_mk_unary(fp->ar, FN_FLOOR,    args[0]);
            if (!strcmp(name, "trunc"))    return f_mk_unary(fp->ar, FN_TRUNC,    args[0]);
            if (!strcmp(name, "step"))     return f_mk_unary(fp->ar, FN_STEP,     args[0]);
            if (!strcmp(name, "sigmoid"))  return f_mk_unary(fp->ar, FN_SIGMOID,  args[0]);
            if (!strcmp(name, "silu")) {
                int sig = f_mk_unary(fp->ar, FN_SIGMOID, args[0]);
                return f_mk_binary(fp->ar, FN_MUL, args[0], sig);
            }
            if (!strcmp(name, "relu")) {
                return f_mk_binary(fp->ar, FN_MAX, args[0], f_const(fp->ar, 0.0));
            }
            if (!strcmp(name, "gelu")) {
                int u = args[0];
                int u3 = f_mk_binary(fp->ar, FN_MUL, f_mk_binary(fp->ar, FN_MUL, u, u), u);
                int inner = f_mk_binary(fp->ar, FN_MUL, f_const(fp->ar, 0.7978845608028654),
                                        f_mk_binary(fp->ar, FN_ADD, u, f_mk_binary(fp->ar, FN_MUL, f_const(fp->ar, 0.044715), u3)));
                int half_u = f_mk_binary(fp->ar, FN_MUL, f_const(fp->ar, 0.5), u);
                return f_mk_binary(fp->ar, FN_MUL, half_u, f_mk_binary(fp->ar, FN_ADD, f_const(fp->ar, 1.0), f_mk_unary(fp->ar, FN_TANH, inner)));
            }
        } else if (nargs == 2) {
            if (!strcmp(name, "max"))     return f_mk_binary(fp->ar, FN_MAX,    args[0], args[1]);
            if (!strcmp(name, "min"))     return f_mk_binary(fp->ar, FN_MIN,    args[0], args[1]);
            if (!strcmp(name, "pow"))     return f_mk_binary(fp->ar, FN_POW,    args[0], args[1]);
            if (!strcmp(name, "mod"))     return f_mk_binary(fp->ar, FN_MOD,    args[0], args[1]);
        } else if (nargs == 3) {
            if (!strcmp(name, "where"))   return f_mk(fp->ar, FN_WHERE, args[0], args[1], args[2]);
            if (!strcmp(name, "clamp"))   return f_mk_binary(fp->ar, FN_MIN, f_mk_binary(fp->ar, FN_MAX, args[0], args[1]), args[2]);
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
    if (*fp->p == '+' || *fp->p == '-' || (*fp->p == '!' && fp->p[1] != '=')) {
        if (fp->depth >= TKM_FORMULA_MAX_DEPTH) {
            fp_err(fp, "expression nesting too deep");
            return -1;
        }
        char op = *fp->p++;
        fp->depth++;
        int v = fp_parse_unary(fp);
        fp->depth--;
        if (fp->failed) return -1;
        if (op == '-') return f_mk_unary(fp->ar, FN_NEG, v);
        if (op == '!') return f_mk_unary(fp->ar, FN_NOT, v);
        return v;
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

static int fp_parse_cmp(FParser *fp) {
    int lhs = fp_parse_sum(fp);
    while (!fp->failed) {
        fp_skip_ws(fp);
        TkmFKind kind = FN_CONST;
        if (fp->p[0] == '<' && fp->p[1] == '=') { kind = FN_LE; fp->p += 2; }
        else if (fp->p[0] == '>' && fp->p[1] == '=') { kind = FN_GE; fp->p += 2; }
        else if (fp->p[0] == '=' && fp->p[1] == '=') { kind = FN_EQ; fp->p += 2; }
        else if (fp->p[0] == '!' && fp->p[1] == '=') { kind = FN_NE; fp->p += 2; }
        else if (fp->p[0] == '<') { kind = FN_LT; fp->p += 1; }
        else if (fp->p[0] == '>') { kind = FN_GT; fp->p += 1; }
        else break;
        int rhs = fp_parse_sum(fp);
        if (fp->failed) return -1;
        lhs = f_mk_binary(fp->ar, kind, lhs, rhs);
    }
    return lhs;
}

static int fp_parse_and(FParser *fp) {
    int lhs = fp_parse_cmp(fp);
    while (!fp->failed) {
        fp_skip_ws(fp);
        if (fp->p[0] == '&' && fp->p[1] == '&') {
            fp->p += 2;
            int rhs = fp_parse_cmp(fp);
            if (fp->failed) return -1;
            lhs = f_mk_binary(fp->ar, FN_AND, lhs, rhs);
        } else break;
    }
    return lhs;
}

static int fp_parse_or(FParser *fp) {
    int lhs = fp_parse_and(fp);
    while (!fp->failed) {
        fp_skip_ws(fp);
        if (fp->p[0] == '|' && fp->p[1] == '|') {
            fp->p += 2;
            int rhs = fp_parse_and(fp);
            if (fp->failed) return -1;
            lhs = f_mk_binary(fp->ar, FN_OR, lhs, rhs);
        } else break;
    }
    return lhs;
}

static int farena_parse(TkmFArena *ar, const char *expr, char *err_buf, size_t err_cap) {
    if (!expr || !expr[0]) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "empty expression");
        return -1;
    }
    if (ar->num_vars == 0) farena_set_vars(ar, NULL, 0);
    FParser fp;
    fp.ar     = ar;
    fp.src    = expr;
    fp.p      = expr;
    fp.depth  = 0;
    fp.failed = 0;
    fp.err[0] = '\0';
    int root = fp_parse_or(&fp);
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
int tkm_formula_eval_vars_f64(const char *expr,
                              const char *const *var_names,
                              const double *var_vals,
                              int num_vars,
                              double fval,
                              double *out_val) {
    if (!expr || !out_val) return 0;
    TkmFArena ar;
    farena_init(&ar);
    farena_set_vars(&ar, var_names, num_vars);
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
        double a = (n->kind != FN_VAR && n->a >= 0) ? vals[n->a] : 0.0;
        double b = (n->b >= 0) ? vals[n->b] : 0.0;
        double c = (n->c >= 0) ? vals[n->c] : 0.0;
        double r = 0.0;
        switch (n->kind) {
            case FN_CONST:    r = n->val; break;
            case FN_VAR:      r = (var_vals && n->a >= 0 && n->a < ar.num_vars) ? var_vals[n->a] : 0.0; break;
            case FN_FVAL:     r = fval; break;
            case FN_NEG:      r = -a; break;
            case FN_NOT:      r = (a > 0.0) ? 0.0 : 1.0; break;
            case FN_ADD:      r = a + b; break;
            case FN_SUB:      r = a - b; break;
            case FN_MUL:      r = a * b; break;
            case FN_DIV:      r = a / b; break;
            case FN_POW:      r = pow(a, b); break;
            case FN_MOD:      r = fmod(a, b); break;
            case FN_MAX:      r = fmax(a, b); break;
            case FN_MIN:      r = fmin(a, b); break;
            case FN_LT:       r = (a <  b) ? 1.0 : 0.0; break;
            case FN_LE:       r = (a <= b) ? 1.0 : 0.0; break;
            case FN_GT:       r = (a >  b) ? 1.0 : 0.0; break;
            case FN_GE:       r = (a >= b) ? 1.0 : 0.0; break;
            case FN_EQ:       r = (a == b) ? 1.0 : 0.0; break;
            case FN_NE:       r = (a != b) ? 1.0 : 0.0; break;
            case FN_AND:      r = ((a > 0.0) && (b > 0.0)) ? 1.0 : 0.0; break;
            case FN_OR:       r = ((a > 0.0) || (b > 0.0)) ? 1.0 : 0.0; break;
            case FN_EXP:      r = exp(a); break;
            case FN_LOG:      r = log(a); break;
            case FN_LOG1P:    r = log1p(a); break;
            case FN_SOFTPLUS: r = eval_softplus_f64(a); break;
            case FN_SQRT:     r = sqrt(a); break;
            case FN_RSQRT:    r = 1.0 / sqrt(a); break;
            case FN_SIN:      r = sin(a); break;
            case FN_COS:      r = cos(a); break;
            case FN_TANH:     r = tanh(a); break;
            case FN_ERF:      r = erf(a); break;
            case FN_ATAN:     r = atan(a); break;
            case FN_ABS:      r = fabs(a); break;
            case FN_FLOOR:    r = floor(a); break;
            case FN_TRUNC:    r = trunc(a); break;
            case FN_STEP:     r = (a > 0.0) ? 1.0 : 0.0; break;
            case FN_SIGMOID:  r = eval_sigmoid_f64(a); break;
            case FN_WHERE:    r = (a > 0.0) ? b : c; break;
        }
        vals[i] = r;
    }
    double res = vals[root];
    free(vals);
    farena_free(&ar);
    *out_val = res;
    return 1;
}

int tkm_formula_eval_f64(const char *expr, double x, double w, double fval, double *out_val) {
    static const char *const k_vars[2] = { "x", "w" };
    double vals[2] = { x, w };
    return tkm_formula_eval_vars_f64(expr, k_vars, vals, 2, fval, out_val);
}

int tkm_formula_validate_vars(const char *expr,
                              const char *const *var_names,
                              int num_vars,
                              char *err_buf, size_t err_cap) {
    TkmFArena ar;
    farena_init(&ar);
    farena_set_vars(&ar, var_names, num_vars);
    int root = farena_parse(&ar, expr, err_buf, err_cap);
    farena_free(&ar);
    return (root >= 0) ? 1 : 0;
}

int tkm_formula_validate(const char *expr, char *err_buf, size_t err_cap) {
    return tkm_formula_validate_vars(expr, NULL, 0, err_buf, err_cap);
}

/* =========================================================================
   Symbolic Auto-Differentiation (Memoized over DAG)
   ========================================================================= */
static int f_diff_rec(TkmFArena *ar, int id, int var_kind, int *memo, int memo_cap, int depth) {
    if (id < 0 || ar->oom || depth > TKM_FORMULA_MAX_AST_DEPTH) return -1;
    if (id < memo_cap && memo[id] >= 0) return memo[id];

    /* Copy node fields by value because ar->nodes may realloc during f_mk! */
    TkmFNode n = ar->nodes[id];
    int res = -1;

    switch (n.kind) {
        case FN_CONST:
        case FN_FVAL:
        case FN_NOT:
        case FN_LT: case FN_LE: case FN_GT: case FN_GE:
        case FN_EQ: case FN_NE: case FN_AND: case FN_OR:
        case FN_FLOOR:
        case FN_TRUNC:
        case FN_STEP:
            res = f_const(ar, 0.0);
            break;
        case FN_VAR:
            res = f_const(ar, (n.a == var_kind) ? 1.0 : 0.0);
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
        case FN_MOD: {
            int da = f_diff_rec(ar, n.a, var_kind, memo, memo_cap, depth + 1);
            int db = f_diff_rec(ar, n.b, var_kind, memo, memo_cap, depth + 1);
            if (da < 0 || db < 0) return -1;
            int q = f_mk_unary(ar, FN_TRUNC, f_mk_binary(ar, FN_DIV, n.a, n.b));
            res = f_mk_binary(ar, FN_SUB, da, f_mk_binary(ar, FN_MUL, q, db));
            break;
        }
        case FN_SOFTPLUS: {
            int da = f_diff_rec(ar, n.a, var_kind, memo, memo_cap, depth + 1);
            if (da < 0) return -1;
            res = f_mk_binary(ar, FN_MUL, f_mk_unary(ar, FN_SIGMOID, n.a), da);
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
        case FN_VAR:   fsb_printf(sb, "%s", (n->a >= 0 && n->a < ar->num_vars && ar->var_names[n->a]) ? ar->var_names[n->a] : "x"); break;
        case FN_FVAL:  fsb_printf(sb, "fval"); break;
        case FN_NEG:   fsb_printf(sb, "(-"); f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_NOT:   fsb_printf(sb, "(!"); f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_ADD:   fsb_printf(sb, "("); f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, " + "); f_serialize_rec(ar, n->b, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_SUB:   fsb_printf(sb, "("); f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, " - "); f_serialize_rec(ar, n->b, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_MUL:   fsb_printf(sb, "("); f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, " * "); f_serialize_rec(ar, n->b, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_DIV:   fsb_printf(sb, "("); f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, " / "); f_serialize_rec(ar, n->b, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_POW:   fsb_printf(sb, "pow("); f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ", "); f_serialize_rec(ar, n->b, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_MOD:   fsb_printf(sb, "mod("); f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ", "); f_serialize_rec(ar, n->b, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_MAX:   fsb_printf(sb, "max("); f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ", "); f_serialize_rec(ar, n->b, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_MIN:   fsb_printf(sb, "min("); f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ", "); f_serialize_rec(ar, n->b, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_LT:    fsb_printf(sb, "("); f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, " < ");  f_serialize_rec(ar, n->b, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_LE:    fsb_printf(sb, "("); f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, " <= "); f_serialize_rec(ar, n->b, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_GT:    fsb_printf(sb, "("); f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, " > ");  f_serialize_rec(ar, n->b, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_GE:    fsb_printf(sb, "("); f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, " >= "); f_serialize_rec(ar, n->b, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_EQ:    fsb_printf(sb, "("); f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, " == "); f_serialize_rec(ar, n->b, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_NE:    fsb_printf(sb, "("); f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, " != "); f_serialize_rec(ar, n->b, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_AND:   fsb_printf(sb, "("); f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, " && "); f_serialize_rec(ar, n->b, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_OR:    fsb_printf(sb, "("); f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, " || "); f_serialize_rec(ar, n->b, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_EXP:      fsb_printf(sb, "exp(");      f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_LOG:      fsb_printf(sb, "log(");      f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_LOG1P:    fsb_printf(sb, "log1p(");    f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_SOFTPLUS: fsb_printf(sb, "softplus("); f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_SQRT:     fsb_printf(sb, "sqrt(");     f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_RSQRT:    fsb_printf(sb, "rsqrt(");    f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_SIN:      fsb_printf(sb, "sin(");      f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_COS:      fsb_printf(sb, "cos(");      f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_TANH:     fsb_printf(sb, "tanh(");     f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_ERF:      fsb_printf(sb, "erf(");      f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_ATAN:     fsb_printf(sb, "atan(");     f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_ABS:      fsb_printf(sb, "abs(");      f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_FLOOR:    fsb_printf(sb, "floor(");    f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_TRUNC:    fsb_printf(sb, "trunc(");    f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_STEP:     fsb_printf(sb, "step(");     f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_SIGMOID:  fsb_printf(sb, "sigmoid(");  f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_WHERE:
            fsb_printf(sb, "where(");
            f_serialize_rec(ar, n->a, sb, depth + 1); fsb_printf(sb, ", ");
            f_serialize_rec(ar, n->b, sb, depth + 1); fsb_printf(sb, ", ");
            f_serialize_rec(ar, n->c, sb, depth + 1);
            fsb_printf(sb, ")");
            break;
    }
}

char *tkm_formula_diff_vars_string(const char *fwd_expr,
                                   const char *const *var_names,
                                   int num_vars,
                                   const char *wrt_var,
                                   char *err_buf, size_t err_cap) {
    if (!fwd_expr || !wrt_var) return NULL;
    TkmFArena ar;
    farena_init(&ar);
    farena_set_vars(&ar, var_names, num_vars);
    int vidx = farena_find_var(&ar, wrt_var);
    if (vidx < 0) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "unsupported diff variable '%s'", wrt_var);
        farena_free(&ar);
        return NULL;
    }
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
    int droot = f_diff_rec(&ar, root, vidx, memo, memo_cap, 0);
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

char *tkm_formula_diff_string(const char *fwd_expr, const char *var_name,
                              char *err_buf, size_t err_cap) {
    return tkm_formula_diff_vars_string(fwd_expr, NULL, 0, var_name, err_buf, err_cap);
}

/* =========================================================================
   DAG CSE CUDA Code Generator
   ========================================================================= */
static int f_is_leaf(TkmFKind k) {
    return (k == FN_CONST || k == FN_VAR || k == FN_FVAL);
}

static int f_is_expensive(TkmFKind k) {
    switch (k) {
        case FN_EXP: case FN_LOG: case FN_LOG1P: case FN_SOFTPLUS:
        case FN_SQRT: case FN_RSQRT: case FN_SIN: case FN_COS:
        case FN_TANH: case FN_ERF: case FN_ATAN: case FN_POW: case FN_SIGMOID:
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
    if (n->kind == FN_VAR) return;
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
                             const char *const *cuda_names,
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
        case FN_VAR: {
            const char *cn = (cuda_names && n->a >= 0 && n->a < ar->num_vars && cuda_names[n->a])
                ? cuda_names[n->a]
                : ((n->a >= 0 && n->a < ar->num_vars && ar->var_names[n->a]) ? ar->var_names[n->a] : "0.0f");
            fsb_printf(sb, "(%s)", cn);
            break;
        }
        case FN_FVAL:  fsb_printf(sb, "fval"); break;
        case FN_NEG:
            fsb_printf(sb, "(-");
            f_emit_cuda_node(ar, n->a, tmp_id, cuda_names, 1, sb, depth + 1);
            fsb_printf(sb, ")");
            break;
        case FN_NOT:
            fsb_printf(sb, "((");
            f_emit_cuda_node(ar, n->a, tmp_id, cuda_names, 1, sb, depth + 1);
            fsb_printf(sb, " > 0.0f) ? 0.0f : 1.0f)");
            break;
        case FN_ADD:
            fsb_printf(sb, "(");
            f_emit_cuda_node(ar, n->a, tmp_id, cuda_names, 1, sb, depth + 1);
            fsb_printf(sb, " + ");
            f_emit_cuda_node(ar, n->b, tmp_id, cuda_names, 1, sb, depth + 1);
            fsb_printf(sb, ")");
            break;
        case FN_SUB:
            fsb_printf(sb, "(");
            f_emit_cuda_node(ar, n->a, tmp_id, cuda_names, 1, sb, depth + 1);
            fsb_printf(sb, " - ");
            f_emit_cuda_node(ar, n->b, tmp_id, cuda_names, 1, sb, depth + 1);
            fsb_printf(sb, ")");
            break;
        case FN_MUL:
            fsb_printf(sb, "(");
            f_emit_cuda_node(ar, n->a, tmp_id, cuda_names, 1, sb, depth + 1);
            fsb_printf(sb, " * ");
            f_emit_cuda_node(ar, n->b, tmp_id, cuda_names, 1, sb, depth + 1);
            fsb_printf(sb, ")");
            break;
        case FN_DIV:
            fsb_printf(sb, "(");
            f_emit_cuda_node(ar, n->a, tmp_id, cuda_names, 1, sb, depth + 1);
            fsb_printf(sb, " / ");
            f_emit_cuda_node(ar, n->b, tmp_id, cuda_names, 1, sb, depth + 1);
            fsb_printf(sb, ")");
            break;
        case FN_POW:
            fsb_printf(sb, "powf(");
            f_emit_cuda_node(ar, n->a, tmp_id, cuda_names, 1, sb, depth + 1);
            fsb_printf(sb, ", ");
            f_emit_cuda_node(ar, n->b, tmp_id, cuda_names, 1, sb, depth + 1);
            fsb_printf(sb, ")");
            break;
        case FN_MOD:
            fsb_printf(sb, "fmodf(");
            f_emit_cuda_node(ar, n->a, tmp_id, cuda_names, 1, sb, depth + 1);
            fsb_printf(sb, ", ");
            f_emit_cuda_node(ar, n->b, tmp_id, cuda_names, 1, sb, depth + 1);
            fsb_printf(sb, ")");
            break;
        case FN_MAX:
            fsb_printf(sb, "fmaxf(");
            f_emit_cuda_node(ar, n->a, tmp_id, cuda_names, 1, sb, depth + 1);
            fsb_printf(sb, ", ");
            f_emit_cuda_node(ar, n->b, tmp_id, cuda_names, 1, sb, depth + 1);
            fsb_printf(sb, ")");
            break;
        case FN_MIN:
            fsb_printf(sb, "fminf(");
            f_emit_cuda_node(ar, n->a, tmp_id, cuda_names, 1, sb, depth + 1);
            fsb_printf(sb, ", ");
            f_emit_cuda_node(ar, n->b, tmp_id, cuda_names, 1, sb, depth + 1);
            fsb_printf(sb, ")");
            break;
        case FN_LT:
        case FN_LE:
        case FN_GT:
        case FN_GE:
        case FN_EQ:
        case FN_NE: {
            const char *op = (n->kind == FN_LT) ? "<" : (n->kind == FN_LE) ? "<=" :
                             (n->kind == FN_GT) ? ">" : (n->kind == FN_GE) ? ">=" :
                             (n->kind == FN_EQ) ? "==" : "!=";
            fsb_printf(sb, "((");
            f_emit_cuda_node(ar, n->a, tmp_id, cuda_names, 1, sb, depth + 1);
            fsb_printf(sb, " %s ", op);
            f_emit_cuda_node(ar, n->b, tmp_id, cuda_names, 1, sb, depth + 1);
            fsb_printf(sb, ") ? 1.0f : 0.0f)");
            break;
        }
        case FN_AND:
            fsb_printf(sb, "(((");
            f_emit_cuda_node(ar, n->a, tmp_id, cuda_names, 1, sb, depth + 1);
            fsb_printf(sb, " > 0.0f) && (");
            f_emit_cuda_node(ar, n->b, tmp_id, cuda_names, 1, sb, depth + 1);
            fsb_printf(sb, " > 0.0f)) ? 1.0f : 0.0f)");
            break;
        case FN_OR:
            fsb_printf(sb, "(((");
            f_emit_cuda_node(ar, n->a, tmp_id, cuda_names, 1, sb, depth + 1);
            fsb_printf(sb, " > 0.0f) || (");
            f_emit_cuda_node(ar, n->b, tmp_id, cuda_names, 1, sb, depth + 1);
            fsb_printf(sb, " > 0.0f)) ? 1.0f : 0.0f)");
            break;
        case FN_EXP:
            fsb_printf(sb, "expf("); f_emit_cuda_node(ar, n->a, tmp_id, cuda_names, 1, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_LOG:
            fsb_printf(sb, "logf("); f_emit_cuda_node(ar, n->a, tmp_id, cuda_names, 1, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_LOG1P:
            fsb_printf(sb, "log1pf("); f_emit_cuda_node(ar, n->a, tmp_id, cuda_names, 1, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_SOFTPLUS:
            fsb_printf(sb, "tkm_softplusf("); f_emit_cuda_node(ar, n->a, tmp_id, cuda_names, 1, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_SQRT:
            fsb_printf(sb, "sqrtf("); f_emit_cuda_node(ar, n->a, tmp_id, cuda_names, 1, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_RSQRT:
            fsb_printf(sb, "rsqrtf("); f_emit_cuda_node(ar, n->a, tmp_id, cuda_names, 1, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_SIN:
            fsb_printf(sb, "sinf("); f_emit_cuda_node(ar, n->a, tmp_id, cuda_names, 1, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_COS:
            fsb_printf(sb, "cosf("); f_emit_cuda_node(ar, n->a, tmp_id, cuda_names, 1, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_TANH:
            fsb_printf(sb, "tanhf("); f_emit_cuda_node(ar, n->a, tmp_id, cuda_names, 1, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_ERF:
            fsb_printf(sb, "erff("); f_emit_cuda_node(ar, n->a, tmp_id, cuda_names, 1, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_ATAN:
            fsb_printf(sb, "atanf("); f_emit_cuda_node(ar, n->a, tmp_id, cuda_names, 1, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_ABS:
            fsb_printf(sb, "fabsf("); f_emit_cuda_node(ar, n->a, tmp_id, cuda_names, 1, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_FLOOR:
            fsb_printf(sb, "floorf("); f_emit_cuda_node(ar, n->a, tmp_id, cuda_names, 1, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_TRUNC:
            fsb_printf(sb, "truncf("); f_emit_cuda_node(ar, n->a, tmp_id, cuda_names, 1, sb, depth + 1); fsb_printf(sb, ")"); break;
        case FN_STEP:
            fsb_printf(sb, "((");
            f_emit_cuda_node(ar, n->a, tmp_id, cuda_names, 1, sb, depth + 1);
            fsb_printf(sb, " > 0.0f) ? 1.0f : 0.0f)");
            break;
        case FN_SIGMOID:
            fsb_printf(sb, "tkm_sigmoidf(");
            f_emit_cuda_node(ar, n->a, tmp_id, cuda_names, 1, sb, depth + 1);
            fsb_printf(sb, ")");
            break;
        case FN_WHERE:
            fsb_printf(sb, "((");
            f_emit_cuda_node(ar, n->a, tmp_id, cuda_names, 1, sb, depth + 1);
            fsb_printf(sb, " > 0.0f) ? ");
            f_emit_cuda_node(ar, n->b, tmp_id, cuda_names, 1, sb, depth + 1);
            fsb_printf(sb, " : ");
            f_emit_cuda_node(ar, n->c, tmp_id, cuda_names, 1, sb, depth + 1);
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

/* Check whether expression `id` directly references leaf FN_VAR(target_var_idx)
 * outside already-hoisted CSE temporaries (which are evaluated before output stores). */
static int f_expr_uses_unhoisted_var(const TkmFArena *ar, int id, const int *tmp_id,
                                     int target_var_idx, uint8_t *seen, int depth) {
    if (id < 0 || id >= ar->count || depth > TKM_FORMULA_MAX_AST_DEPTH || seen[id]) return 0;
    seen[id] = 1;
    if (tmp_id && tmp_id[id] >= 0) return 0;
    const TkmFNode *n = &ar->nodes[id];
    if (n->kind == FN_VAR) return (n->a == target_var_idx) ? 1 : 0;
    if (n->a >= 0 && f_expr_uses_unhoisted_var(ar, n->a, tmp_id, target_var_idx, seen, depth + 1)) return 1;
    if (n->b >= 0 && f_expr_uses_unhoisted_var(ar, n->b, tmp_id, target_var_idx, seen, depth + 1)) return 1;
    if (n->c >= 0 && f_expr_uses_unhoisted_var(ar, n->c, tmp_id, target_var_idx, seen, depth + 1)) return 1;
    return 0;
}

static int f_stmt_reads_var_multi(const TkmFArena *ar, int root, const int *tmp_id,
                                  const char *assign, const char *const *cuda_names,
                                  const char *var, uint8_t *seen) {
    if (!var || !var[0]) return 0;
    if (f_str_refs_var(assign, var)) return 1;
    if (root >= 0 && cuda_names) {
        for (int vi = 0; vi < ar->num_vars; vi++) {
            if (cuda_names[vi] && strcmp(var, cuda_names[vi]) == 0) {
                memset(seen, 0, (size_t)ar->count);
                if (f_expr_uses_unhoisted_var(ar, root, tmp_id, vi, seen, 0)) return 1;
            }
        }
    }
    return 0;
}

char *tkm_formula_emit_cuda_vars_cse(const char *const *exprs,
                                     const char *const *dsts,
                                     const char *const *assigns,
                                     int num_exprs,
                                     const char *const *var_names,
                                     const char *const *cuda_names,
                                     int num_vars,
                                     const char *indent) {
    if (!exprs || !dsts || !assigns || num_exprs <= 0 || num_exprs > TKM_FORMULA_MAX_STMTS) return NULL;
    TkmFArena ar;
    farena_init(&ar);
    farena_set_vars(&ar, var_names, num_vars);

    int roots[TKM_FORMULA_MAX_STMTS];
    int active_stmts[TKM_FORMULA_MAX_STMTS];
    int n_active = 0;
    for (int s = 0; s < num_exprs; s++) {
        roots[s] = -1;
        if (!exprs[s]) continue;
        roots[s] = farena_parse(&ar, exprs[s], NULL, 0);
        if (roots[s] < 0) {
            farena_free(&ar);
            return NULL;
        }
        if (dsts[s] && assigns[s]) active_stmts[n_active++] = s;
    }
    if (n_active == 0) {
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

    for (int k = 0; k < n_active; k++) {
        f_mark_reach(&ar, roots[active_stmts[k]], ref_cnt, vis, 0);
    }

    const char *eff_cuda[TKM_FORMULA_MAX_VARS];
    for (int vi = 0; vi < ar.num_vars; vi++) {
        eff_cuda[vi] = (cuda_names && cuda_names[vi]) ? cuda_names[vi] : ar.var_names[vi];
    }

    const char *ind = indent ? indent : "";
    FStrBuf sb;
    fsb_init(&sb);
    fsb_printf(&sb, "%s{\n", ind);

    int next_tmp = 0;
    for (int i = 0; i < ar.count; i++) {
        if (!vis[i]) continue;
        if (f_is_leaf(ar.nodes[i].kind)) continue;
        int is_root_only = (n_active == 1 && i == roots[active_stmts[0]] && ref_cnt[i] == 1);
        if (ref_cnt[i] >= 2 || (f_is_expensive(ar.nodes[i].kind) && !is_root_only)) {
            int tid = next_tmp++;
            fsb_printf(&sb, "%s  const float _t%d = ", ind, tid);
            f_emit_cuda_node(&ar, i, tmp_id, eff_cuda, 0, &sb, 0);
            fsb_printf(&sb, ";\n");
            tmp_id[i] = tid;
        }
    }

    /* Multi-statement WAR-safe dependency scheduling (Kahn topological sort + cycle snapshot).
     * Edge u -> v means statement u reads dst[v] (dst[u] != dst[v]), so u must emit before v. */
    uint8_t dep[TKM_FORMULA_MAX_STMTS][TKM_FORMULA_MAX_STMTS];
    memset(dep, 0, sizeof(dep));
    for (int a = 0; a < n_active; a++) {
        int sa = active_stmts[a];
        for (int b = 0; b < n_active; b++) {
            if (a == b) continue;
            int sb_idx = active_stmts[b];
            if (strcmp(dsts[sa], dsts[sb_idx]) == 0) continue;
            if (f_stmt_reads_var_multi(&ar, roots[sa], tmp_id, assigns[sa], eff_cuda, dsts[sb_idx], vis)) {
                dep[a][b] = 1;
            }
        }
    }

    uint8_t emitted[TKM_FORMULA_MAX_STMTS];
    memset(emitted, 0, sizeof(emitted));
    char snap_names[TKM_FORMULA_MAX_STMTS][24];
    const char *snap_for_dst[TKM_FORMULA_MAX_STMTS];
    int n_snaps = 0;
    for (int i = 0; i < TKM_FORMULA_MAX_STMTS; i++) snap_for_dst[i] = NULL;

    int done_cnt = 0;
    while (done_cnt < n_active) {
        int pick = -1;
        for (int b = 0; b < n_active; b++) {
            if (emitted[b]) continue;
            int blocked = 0;
            for (int a = 0; a < n_active; a++) {
                if (!emitted[a] && dep[a][b]) { blocked = 1; break; }
            }
            if (!blocked) { pick = b; break; }
        }
        if (pick < 0) {
            /* Mutual cycle: snapshot pre-write dst of the first unemitted statement */
            for (int b = 0; b < n_active; b++) {
                if (!emitted[b]) { pick = b; break; }
            }
            int sp = active_stmts[pick];
            snprintf(snap_names[n_snaps], sizeof(snap_names[n_snaps]), "_orig_%d", n_snaps);
            fsb_printf(&sb, "%s  const float %s = %s;\n", ind, snap_names[n_snaps], dsts[sp]);
            snap_for_dst[pick] = snap_names[n_snaps];
            n_snaps++;
            for (int a = 0; a < n_active; a++) dep[a][pick] = 0;
        }

        int sp = active_stmts[pick];
        /* Build per-statement cuda_names & assign string honoring any prior snapshots */
        const char *stmt_cuda[TKM_FORMULA_MAX_VARS];
        for (int vi = 0; vi < ar.num_vars; vi++) {
            stmt_cuda[vi] = eff_cuda[vi];
            for (int k = 0; k < n_active; k++) {
                if (snap_for_dst[k] && emitted[k] && stmt_cuda[vi] &&
                    strcmp(stmt_cuda[vi], dsts[active_stmts[k]]) == 0) {
                    stmt_cuda[vi] = snap_for_dst[k];
                }
            }
        }
        fsb_printf(&sb, "%s  %s ", ind, dsts[sp]);
        /* Apply snapshot substitutions on assigns[sp] sequentially */
        FStrBuf asb;
        fsb_init(&asb);
        fsb_printf(&asb, "%s", assigns[sp]);
        for (int k = 0; k < n_active && !asb.oom; k++) {
            if (snap_for_dst[k] && emitted[k]) {
                FStrBuf next_asb;
                fsb_init(&next_asb);
                fsb_append_replace_var(&next_asb, asb.buf, dsts[active_stmts[k]], snap_for_dst[k]);
                free(asb.buf);
                asb = next_asb;
            }
        }
        if (asb.oom || !asb.buf) {
            free(asb.buf);
            fsb_fail(&sb);
            break;
        }
        fsb_printf(&sb, "%s ", asb.buf);
        free(asb.buf);
        f_emit_cuda_node(&ar, roots[sp], tmp_id, stmt_cuda, 1, &sb, 0);
        fsb_printf(&sb, ";\n");
        emitted[pick] = 1;
        done_cnt++;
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

char *tkm_formula_emit_cuda_joint_cse(const char *expr1, const char *dst1, const char *assign1,
                                      const char *expr2, const char *dst2, const char *assign2,
                                      const char *x_name, const char *w_name,
                                      const char *indent) {
    const char *exprs[2] = { expr1, expr2 };
    const char *dsts[2]  = { dst1, dst2 };
    const char *asgns[2] = { assign1, assign2 };
    const char *vnames[2] = { "x", "w" };
    const char *cnames[2] = { x_name ? x_name : "0.0f", w_name ? w_name : "1.0f" };
    return tkm_formula_emit_cuda_vars_cse(exprs, dsts, asgns, 2, vnames, cnames, 2, indent);
}

char *tkm_formula_emit_cuda_cse(const char *expr,
                                const char *dst, const char *assign,
                                const char *x_name, const char *w_name,
                                const char *indent) {
    return tkm_formula_emit_cuda_joint_cse(expr, dst, assign, NULL, NULL, NULL, x_name, w_name, indent);
}
