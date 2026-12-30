// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// tests/tkm_cpu_ref.c -- Textbook Pure-C FP64 (double) Reference Engine & 4th-Order FD Self-Check

#include "tkm_audit.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <ctype.h>
#include <stdio.h>
#include "tkm_coord_ref.h"

static double sigmoid_f64(double x) {
    if (x >= 0.0) {
        return 1.0 / (1.0 + exp(-x));
    } else {
        double e = exp(x);
        return e / (1.0 + e);
    }
}

static double softplus_f64(double x) {
    if (x > 30.0) return x;
    if (x < -30.0) return exp(x);
    return log1p(exp(x));
}

/* --- Generic FP64 Math Expression Evaluator for OP_USER_FLUID --- */
typedef struct {
    const char *p;
    double      x;
    double      w;
    double      fval;
    int         failed;
} Expr64Parser;

static void expr64_skip_ws(Expr64Parser *ps) {
    while (isspace((unsigned char)*ps->p)) ps->p++;
}

static double expr64_sum(Expr64Parser *ps);

static double expr64_primary(Expr64Parser *ps) {
    expr64_skip_ws(ps);
    if (*ps->p == '(') {
        ps->p++;
        double v = expr64_sum(ps);
        expr64_skip_ws(ps);
        if (*ps->p != ')') ps->failed = 1;
        else ps->p++;
        return v;
    }
    if (isdigit((unsigned char)*ps->p) || *ps->p == '.') {
        char *end = NULL;
        double v = strtod(ps->p, &end);
        if (end == ps->p) ps->failed = 1;
        else {
            ps->p = end;
            if (*ps->p == 'f' || *ps->p == 'F') ps->p++;
        }
        return v;
    }
    if (isalpha((unsigned char)*ps->p) || *ps->p == '_') {
        char name[32];
        int len = 0;
        while ((isalnum((unsigned char)*ps->p) || *ps->p == '_') && len < 31)
            name[len++] = *ps->p++;
        name[len] = '\0';
        expr64_skip_ws(ps);
        if (*ps->p != '(') {
            if (!strcmp(name, "x")) return ps->x;
            if (!strcmp(name, "w")) return ps->w;
            if (!strcmp(name, "fval")) return ps->fval;
            if (!strcmp(name, "pi")) return 3.1415926535897932384626433832795;
            ps->failed = 1;
            return 0.0;
        }
        ps->p++;
        double a = expr64_sum(ps);
        expr64_skip_ws(ps);
        int has_b = (*ps->p == ',');
        double b = 0.0;
        if (has_b) {
            ps->p++;
            b = expr64_sum(ps);
        }
        expr64_skip_ws(ps);
        if (*ps->p != ')') ps->failed = 1;
        else ps->p++;

        if (!strcmp(name, "exp") && !has_b) return exp(a);
        if ((!strcmp(name, "log") || !strcmp(name, "ln")) && !has_b) return log(a);
        if (!strcmp(name, "log1p") && !has_b) return log1p(a);
        if (!strcmp(name, "sqrt") && !has_b) return sqrt(a);
        if (!strcmp(name, "sin") && !has_b) return sin(a);
        if (!strcmp(name, "cos") && !has_b) return cos(a);
        if (!strcmp(name, "tanh") && !has_b) return tanh(a);
        if (!strcmp(name, "erf") && !has_b) return erf(a);
        if (!strcmp(name, "atan") && !has_b) return atan(a);
        if (!strcmp(name, "abs") && !has_b) return fabs(a);
        if (!strcmp(name, "max") && has_b) return fmax(a, b);
        if (!strcmp(name, "min") && has_b) return fmin(a, b);
        if (!strcmp(name, "pow") && has_b) return pow(a, b);
        ps->failed = 1;
        return 0.0;
    }
    ps->failed = 1;
    return 0.0;
}

static double expr64_unary(Expr64Parser *ps) {
    expr64_skip_ws(ps);
    if (*ps->p == '+') { ps->p++; return expr64_unary(ps); }
    if (*ps->p == '-') { ps->p++; return -expr64_unary(ps); }
    return expr64_primary(ps);
}

static double expr64_prod(Expr64Parser *ps) {
    double v = expr64_unary(ps);
    while (!ps->failed) {
        expr64_skip_ws(ps);
        char op = *ps->p;
        if (op != '*' && op != '/') break;
        ps->p++;
        double r = expr64_unary(ps);
        v = (op == '*') ? (v * r) : (v / r);
    }
    return v;
}

static double expr64_sum(Expr64Parser *ps) {
    double v = expr64_prod(ps);
    while (!ps->failed) {
        expr64_skip_ws(ps);
        char op = *ps->p;
        if (op != '+' && op != '-') break;
        ps->p++;
        double r = expr64_prod(ps);
        v = (op == '+') ? (v + r) : (v - r);
    }
    return v;
}

static int eval_expr_f64_w(const char *expr, double x, double w, double fval, double *out) {
    if (!expr || !out) return 0;
    Expr64Parser ps = { expr, x, w, fval, 0 };
    double v = expr64_sum(&ps);
    expr64_skip_ws(&ps);
    if (ps.failed || *ps.p) return 0;
    *out = v;
    return 1;
}

double tkm_cpu_scalar_op_fwd(const TkmNode *n, double x, double w, double b, double beta) {
    (void)beta;
    double fval = (double)n->fval;
    switch (n->op) {
        case OP_BIAS:        return x + b;
        case OP_SILU:        return x * sigmoid_f64(x);
        case OP_RELU:        return x > 0.0 ? x : 0.0;
        case OP_RELU2:       { double r = x > 0.0 ? x : 0.0; return r * r; }
        case OP_LEAKY_RELU:  return x > 0.0 ? x : (x * fval);
        case OP_ELU:         return x > 0.0 ? x : (fval * expm1(x));
        case OP_GELU:        {
            const double c0 = 0.79788456080286535588; /* sqrt(2/pi) */
            double k = c0 * (x + 0.044715 * x * x * x);
            return 0.5 * x * (1.0 + tanh(k));
        }
        case OP_MISH:        return x * tanh(softplus_f64(x));
        case OP_HARDSWISH:   return x * fmin(fmax(x + 3.0, 0.0), 6.0) / 6.0;
        case OP_HARDSIGMOID: return fmin(fmax((x + 3.0) / 6.0, 0.0), 1.0);
        case OP_TANH:        return tanh(x);
        case OP_SIGMOID:     return sigmoid_f64(x);
        case OP_SWISH_BETA:  return x * sigmoid_f64(fval * x);
        case OP_SIN:         return sin(fval * x);
        case OP_COSGATE:     return x * cos(x);
        case OP_SOFTCAP:     return fval * tanh(x / fval);
        case OP_CLAMP:       return fmin(fmax(x, -fval), fval);
        case OP_SCALE:       return x * fval;
        case OP_LAYERSCALE:  return x * w;
        case OP_DYT:         return tanh(fval * x) * w;
        case OP_PRELU:       return x > 0.0 ? x : (x * w * fval);
        case OP_XATLU:       { double s = sigmoid_f64(x); return x * (w * s + (1.0 - w)); }
        case OP_USER_FLUID:  {
            const TkmOpSpec *spec = tkm_find_spec_by_node(n);
            if (spec && !strcmp(spec->dsl_name, "Softplus")) return softplus_f64(x);
            double v = x;
            if (spec && spec->fwd_expr) eval_expr_f64_w(spec->fwd_expr, x, w, fval, &v);
            return v;
        }
        default:             return x;
    }
}

void tkm_cpu_scalar_op_bwd(const TkmNode *n, double pre, double dy, double w,
                           double *out_dx, double *out_dw, double *out_db, double *out_dbeta) {
    double fval = (double)n->fval;
    double dx = dy, dw = 0.0, db = 0.0, dbeta = 0.0;

    switch (n->op) {
        case OP_BIAS:
            dx = dy; db = dy;
            break;
        case OP_SILU: {
            double s = sigmoid_f64(pre);
            dx = dy * s * (1.0 + pre * (1.0 - s));
            break;
        }
        case OP_RELU:
            dx = dy * (pre > 0.0 ? 1.0 : 0.0);
            break;
        case OP_RELU2:
            dx = dy * (pre > 0.0 ? 2.0 * pre : 0.0);
            break;
        case OP_LEAKY_RELU:
            dx = dy * (pre > 0.0 ? 1.0 : fval);
            break;
        case OP_ELU:
            dx = dy * (pre > 0.0 ? 1.0 : (fval * exp(pre)));
            break;
        case OP_GELU: {
            const double c0 = 0.79788456080286535588;
            double k = c0 * (pre + 0.044715 * pre * pre * pre);
            double t = tanh(k);
            dx = dy * (0.5 * (1.0 + t) + 0.5 * pre * (1.0 - t * t) * c0 * (1.0 + 0.134145 * pre * pre));
            break;
        }
        case OP_MISH: {
            double t = tanh(softplus_f64(pre));
            double s = sigmoid_f64(pre);
            dx = dy * (t + pre * (1.0 - t * t) * s);
            break;
        }
        case OP_HARDSWISH:
            dx = dy * ((pre <= -3.0) ? 0.0 : ((pre >= 3.0) ? 1.0 : ((2.0 * pre + 3.0) / 6.0)));
            break;
        case OP_HARDSIGMOID:
            dx = dy * ((pre > -3.0 && pre < 3.0) ? (1.0 / 6.0) : 0.0);
            break;
        case OP_TANH: {
            double t = tanh(pre);
            dx = dy * (1.0 - t * t);
            break;
        }
        case OP_SIGMOID: {
            double s = sigmoid_f64(pre);
            dx = dy * s * (1.0 - s);
            break;
        }
        case OP_SWISH_BETA: {
            double s = sigmoid_f64(fval * pre);
            dx = dy * s * (1.0 + fval * pre * (1.0 - s));
            break;
        }
        case OP_SIN:
            dx = dy * fval * cos(fval * pre);
            break;
        case OP_COSGATE:
            dx = dy * (cos(pre) - pre * sin(pre));
            break;
        case OP_SOFTCAP: {
            double t = tanh(pre / fval);
            dx = dy * (1.0 - t * t);
            break;
        }
        case OP_CLAMP:
            dx = dy * ((pre > -fval && pre < fval) ? 1.0 : 0.0);
            break;
        case OP_SCALE:
            dx = dy * fval;
            break;
        case OP_LAYERSCALE:
            dw = dy * pre;
            dx = dy * w;
            break;
        case OP_DYT: {
            double t = tanh(fval * pre);
            dw = dy * t;
            dx = dy * w * fval * (1.0 - t * t);
            break;
        }
        case OP_PRELU:
            if (pre <= 0.0) dw = dy * pre * fval;
            dx = dy * (pre > 0.0 ? 1.0 : (w * fval));
            break;
        case OP_XATLU: {
            double s = sigmoid_f64(pre);
            dw = dy * pre * (s - 1.0);
            dx = dy * ((1.0 - w) + w * s * (1.0 + pre * (1.0 - s)));
            break;
        }
        case OP_USER_FLUID: {
            const TkmOpSpec *spec = tkm_find_spec_by_node(n);
            if (spec && !strcmp(spec->dsl_name, "Softplus")) {
                dx = dy * sigmoid_f64(pre);
            } else {
                double d = 1.0;
                if (spec && spec->bwd_expr) eval_expr_f64_w(spec->bwd_expr, pre, w, fval, &d);
                dx = dy * d;
                if (spec && (spec->res_flags & RES_PARAM_WEIGHT) && spec->bwd_w_expr) {
                    double d_w = 0.0;
                    eval_expr_f64_w(spec->bwd_w_expr, pre, w, fval, &d_w);
                    dw = dy * d_w;
                }
            }
            break;
        }
        default:
            break;
    }

    if (out_dx)    *out_dx    = dx;
    if (out_dw)    *out_dw    = dw;
    if (out_db)    *out_db    = db;
    if (out_dbeta) *out_dbeta = dbeta;
}

void tkm_cpu_rope_pair(const TkmNode *n, int pos, int lane, int head_dim,
                       double x0, double x1, int inverse, double *y0, double *y1) {
    int hd = head_dim > 0 ? head_dim : 64;
    int eff_hd = n->rope_2d ? ((hd / 2 > 0) ? (hd / 2) : 1) : hd;
    int qtr = (hd / 4 > 0) ? (hd / 4) : 1;
    int eff_lane = n->rope_2d ? ((lane < qtr) ? lane : (lane - qtr)) : lane;
    double theta = n->rope_theta > 0.0f ? (double)n->rope_theta : 10000.0;
    /* Standard RoPE exponent: theta^(-2 * lane / head_dim) (or 2D half-head_dim) */
    double inv_freq = exp(-log(theta) * (2.0 * (double)eff_lane) / (double)eff_hd);
    if (n->rope_scale > 1.0f) {
        double orig_ctx = (double)n->rope_original_context_length;
        double low_f    = (double)n->rope_low_freq_factor;
        double high_f   = (double)n->rope_high_freq_factor;
        double scale    = (double)n->rope_scale;
        double wavelen      = 6.28318530717958647692 / inv_freq;
        double low_wavelen  = orig_ctx / low_f;
        double high_wavelen = orig_ctx / high_f;
        if (wavelen > low_wavelen) {
            inv_freq /= scale;
        } else if (wavelen >= high_wavelen) {
            double smooth = (orig_ctx / wavelen - low_f) / (high_f - low_f);
            inv_freq *= 1.0 - smooth * (1.0 - 1.0 / scale);
        }
    }
    double freq = (double)pos * inv_freq;
    double sf = sin(freq), cf = cos(freq);
    if (inverse) {
        *y0 =  x0 * cf + x1 * sf;
        *y1 = -x0 * sf + x1 * cf;
    } else {
        *y0 =  x0 * cf - x1 * sf;
        *y1 =  x0 * sf + x1 * cf;
    }
}

static void ensure_node_shapes_for_ref(TkmGraph *g) {
    for (int i = 0; i < g->num_nodes; i++) {
        TkmNode *n = &g->nodes[i];
        if (n->C == 0 && n->in0 >= 0) {
            int p_id = n->in0;
            n->H = g->nodes[p_id].H;
            n->W = g->nodes[p_id].W;
            n->C = (g->nodes[p_id].c_out > 0) ? g->nodes[p_id].c_out : g->nodes[p_id].C;
        }
    }
}

void tkm_cpu_ref_init(TkmCpuRef *ref, const TkmGraph *g) {
    memset(ref, 0, sizeof(*ref));
    ref->graph = (TkmGraph*)calloc(1, sizeof(TkmGraph));
    tkm_graph_clone(ref->graph, g);
    size_t n_alloc = (size_t)(ref->graph->num_nodes > 0 ? ref->graph->num_nodes : 1);
    ref->params = (TkmCpuNodeParams*)calloc(n_alloc, sizeof(TkmCpuNodeParams));
    ref->acts   = (double**)calloc(n_alloc, sizeof(double*));
    ref->grads  = (double**)calloc(n_alloc, sizeof(double*));
    ensure_node_shapes_for_ref(ref->graph);

    int B = ref->graph->batch_size;
    for (int i = 0; i < ref->graph->num_nodes; i++) {
        const TkmNode *n = &ref->graph->nodes[i];
        TkmCpuNodeParams *p = &ref->params[i];
        int rows = B * n->H * n->W;
        int C = n->C;
        if (rows <= 0 || C <= 0) continue;

        size_t elems = (size_t)rows * (size_t)C;
        ref->acts[i]  = (double*)calloc(elems, sizeof(double));
        ref->grads[i] = (double*)calloc(elems, sizeof(double));

        if (n->op == OP_FC || n->op == OP_FC_TWIN_FUSED || n->op == OP_FC_QKV_FUSED) {
            int in_c = ref->graph->nodes[n->in0].C;
            p->in_dim = in_c;
            p->out_dim = C;
            if (n->op != OP_FC || n->tie_nid < 0) {
                p->W  = (double*)calloc((size_t)in_c * C, sizeof(double));
                p->dW = (double*)calloc((size_t)in_c * C, sizeof(double));
            }
            if (n->lora_r > 0) {
                p->lora_r     = n->lora_r;
                p->lora_alpha = (n->lora_alpha > 0.0f) ? (double)n->lora_alpha : 32.0;
                if (n->op == OP_FC_TWIN_FUSED) {
                    p->lora_slices = 2;
                    p->lora_slice_n[0] = C / 2;
                    p->lora_slice_n[1] = C - (C / 2);
                } else if (n->op == OP_FC_QKV_FUSED) {
                    p->lora_slices = 3;
                    p->lora_slice_n[0] = n->q_c;
                    p->lora_slice_n[1] = n->k_c;
                    p->lora_slice_n[2] = n->v_c;
                } else {
                    p->lora_slices = 1;
                    p->lora_slice_n[0] = C;
                }
                for (int s = 0; s < p->lora_slices; s++) {
                    int Ns = p->lora_slice_n[s];
                    p->lora_slice_k[s] = in_c;
                    p->lora_A[s]  = (double*)calloc((size_t)in_c * p->lora_r, sizeof(double));
                    p->lora_B[s]  = (double*)calloc((size_t)p->lora_r * Ns, sizeof(double));
                    p->lora_dA[s] = (double*)calloc((size_t)in_c * p->lora_r, sizeof(double));
                    p->lora_dB[s] = (double*)calloc((size_t)p->lora_r * Ns, sizeof(double));
                }
            }
        } else if (n->op == OP_EMBEDDING) {
            p->in_dim = n->vocab_size;
            p->out_dim = C;
            p->W  = (double*)calloc((size_t)n->vocab_size * C, sizeof(double));
            p->dW = (double*)calloc((size_t)n->vocab_size * C, sizeof(double));
        } else if (n->op == OP_POS_EMBED_2D) {
            int G = n->k > 0 ? n->k : 1;
            p->in_dim = (n->pos2d_mode == 2) ? G : (G * G);
            p->out_dim = C;
            p->W  = (double*)calloc((size_t)p->in_dim * C, sizeof(double));
            p->dW = (double*)calloc((size_t)p->in_dim * C, sizeof(double));
        } else if (n->op == OP_CONV) {
            int in_c = ref->graph->nodes[n->in0].C;
            int kh = n->k > 0 ? n->k : 3;
            p->in_dim = kh * kh * in_c;
            p->out_dim = C;
            p->W  = (double*)calloc((size_t)p->in_dim * C, sizeof(double));
            p->dW = (double*)calloc((size_t)p->in_dim * C, sizeof(double));
        } else if (n->op == OP_CONV1D) {
            int in_c = ref->graph->nodes[n->in0].C;
            int kw = n->k > 0 ? n->k : 3;
            int groups = n->conv_groups > 0 ? n->conv_groups : 1;
            p->in_dim = kw * (in_c / groups);
            p->out_dim = C;
            p->W  = (double*)calloc((size_t)p->in_dim * C, sizeof(double));
            p->dW = (double*)calloc((size_t)p->in_dim * C, sizeof(double));
        } else if (n->op == OP_CROSS_ATTN) {
            int C_ctx = n->ctx_dim > 0 ? n->ctx_dim : C;
            int hd = n->head_dim > 0 ? n->head_dim : 64;
            int qh = n->q_heads;
            int kvh = n->kv_heads > 0 ? n->kv_heads : qh;
            int Q_dim = qh * hd, KV_dim = kvh * hd;
            p->in_dim  = 2;
            p->out_dim = C * Q_dim + C_ctx * KV_dim;
            p->W  = (double*)calloc((size_t)p->in_dim * p->out_dim, sizeof(double));
            p->dW = (double*)calloc((size_t)p->in_dim * p->out_dim, sizeof(double));
            if (!n->no_bias) {
                p->bias_elems = Q_dim + 2 * KV_dim + C;
                p->bias  = (double*)calloc((size_t)p->bias_elems, sizeof(double));
                p->dbias = (double*)calloc((size_t)p->bias_elems, sizeof(double));
            }
        } else if (n->op == OP_GATED_DELTANET) {
            int H_g = n->q_heads, D_g = n->head_dim, inner = H_g * D_g;
            p->in_dim  = C;
            p->out_dim = 2 * H_g + 4 * inner;
            p->W  = (double*)calloc((size_t)p->in_dim * p->out_dim, sizeof(double));
            p->dW = (double*)calloc((size_t)p->in_dim * p->out_dim, sizeof(double));
            p->bias_elems = 2 * H_g;
            p->bias  = (double*)calloc((size_t)p->bias_elems, sizeof(double));
            p->dbias = (double*)calloc((size_t)p->bias_elems, sizeof(double));
            for (int h = 0; h < H_g; h++) {
                p->bias[h]       = -1.0;
                p->bias[H_g + h] =  2.0;
            }
            if (n->lora_r > 0) {
                p->lora_r     = n->lora_r;
                p->lora_alpha = (n->lora_alpha > 0.0f) ? (double)n->lora_alpha : (double)n->lora_r;
                p->lora_slices     = 2;
                p->lora_slice_k[0] = C;     p->lora_slice_n[0] = 3 * inner;
                p->lora_slice_k[1] = inner; p->lora_slice_n[1] = C;
                for (int s = 0; s < 2; s++) {
                    int Ks = p->lora_slice_k[s], Ns = p->lora_slice_n[s];
                    p->lora_A[s]  = (double*)calloc((size_t)Ks * p->lora_r, sizeof(double));
                    p->lora_B[s]  = (double*)calloc((size_t)p->lora_r * Ns, sizeof(double));
                    p->lora_dA[s] = (double*)calloc((size_t)Ks * p->lora_r, sizeof(double));
                    p->lora_dB[s] = (double*)calloc((size_t)p->lora_r * Ns, sizeof(double));
                }
            }
        } else if (n->op == OP_MOE_FFN) {
            int in_c = ref->graph->nodes[n->in0].C;
            int S = n->moe_shared_interm;
            int has_sg = (S > 0 && n->moe_shared_gate) ? 1 : 0;
            p->in_dim  = in_c;
            p->out_dim = n->moe_experts * (1 + 3 * n->moe_interm) + ((S > 0) ? (3 * S + has_sg) : 0);
            p->W  = (double*)calloc((size_t)p->in_dim * (size_t)p->out_dim, sizeof(double));
            p->dW = (double*)calloc((size_t)p->in_dim * (size_t)p->out_dim, sizeof(double));
            if (n->lora_r > 0) {
                p->lora_r     = n->lora_r;
                p->lora_alpha = (n->lora_alpha > 0.0f) ? (double)n->lora_alpha : (double)n->lora_r;
                p->lora_slices     = 2;
                p->lora_slice_k[0] = in_c;                        p->lora_slice_n[0] = n->moe_experts * 2 * n->moe_interm;
                p->lora_slice_k[1] = n->moe_experts * n->moe_interm; p->lora_slice_n[1] = in_c;
                for (int s = 0; s < 2; s++) {
                    int Ks = p->lora_slice_k[s], Ns = p->lora_slice_n[s];
                    p->lora_A[s]  = (double*)calloc((size_t)Ks * p->lora_r, sizeof(double));
                    p->lora_B[s]  = (double*)calloc((size_t)p->lora_r * Ns, sizeof(double));
                    p->lora_dA[s] = (double*)calloc((size_t)Ks * p->lora_r, sizeof(double));
                    p->lora_dB[s] = (double*)calloc((size_t)p->lora_r * Ns, sizeof(double));
                }
            }
        }

        const TkmOpSpec *spec = tkm_find_spec_for_node(g, n);
        if (!spec) continue;
        uint32_t f = spec->res_flags;
        if ((f & RES_PARAM_BIAS) || (n->op == OP_FC && n->cublaslt_epilogue != TKM_EPILOGUE_NONE)) {
            p->bias  = (double*)calloc((size_t)C, sizeof(double));
            p->dbias = (double*)calloc((size_t)C, sizeof(double));
        }
        if (f & RES_PARAM_WEIGHT) {
            p->w_vec  = (double*)calloc((size_t)C, sizeof(double));
            p->dw_vec = (double*)calloc((size_t)C, sizeof(double));
            double init_w = 1.0;
            if (n->op == OP_LAYERSCALE || n->op == OP_XATLU ||
                (n->op == OP_USER_FLUID && n->fval != 0.0f)) init_w = (double)n->fval;
            for (int c = 0; c < C; c++) p->w_vec[c] = init_w;
        }
        if (f & RES_PARAM_BETA) {
            p->beta  = (double*)calloc((size_t)C, sizeof(double));
            p->dbeta = (double*)calloc((size_t)C, sizeof(double));
        }
        if (f & RES_SAVE_MASK) {
            p->drop_mask = (uint16_t*)calloc((size_t)rows * (size_t)((C + 1) / 2), sizeof(uint16_t));
        }
    }
}

void tkm_cpu_ref_free(TkmCpuRef *ref) {
    if (!ref) return;
    if (ref->params && ref->acts && ref->grads && ref->graph) {
        for (int i = 0; i < ref->graph->num_nodes; i++) {
            free(ref->acts[i]);
            free(ref->grads[i]);
            free(ref->params[i].W);
            free(ref->params[i].dW);
            free(ref->params[i].bias);
            free(ref->params[i].dbias);
            free(ref->params[i].w_vec);
            free(ref->params[i].dw_vec);
            free(ref->params[i].beta);
            free(ref->params[i].dbeta);
            free(ref->params[i].drop_mask);
            for (int s = 0; s < 3; s++) {
                free(ref->params[i].lora_A[s]);
                free(ref->params[i].lora_B[s]);
                free(ref->params[i].lora_dA[s]);
                free(ref->params[i].lora_dB[s]);
            }
        }
    }
    free(ref->mrope_pos);
    free(ref->cross_ctx);
    free(ref->cross_dctx);
    free(ref->timesteps);
    free(ref->cond_vec);
    free(ref->cond_dvec);
    free(ref->mse_target);
    if (ref->graph) tkm_graph_free(ref->graph);
    free(ref->graph);
    free(ref->params);
    free(ref->acts);
    free(ref->grads);
    memset(ref, 0, sizeof(*ref));
}

void tkm_cpu_ref_set_mrope_positions(TkmCpuRef *ref, const int32_t *t_h_w_coords, int seq_len) {
    if (!ref || !ref->graph) return;
    free(ref->mrope_pos);
    ref->mrope_pos = NULL;
    ref->mrope_stride = 0;
    ref->mrope_len = 0;
    if (!t_h_w_coords || seq_len <= 0) return;
    int B = ref->graph->batch_size > 0 ? ref->graph->batch_size : 1;
    size_t elems = (size_t)B * (size_t)seq_len * 3u;
    ref->mrope_pos = (int32_t*)malloc(elems * sizeof(int32_t));
    if (ref->mrope_pos) {
        memcpy(ref->mrope_pos, t_h_w_coords, elems * sizeof(int32_t));
        ref->mrope_stride = seq_len;
        ref->mrope_len = seq_len;
    }
}

void tkm_cpu_ref_set_cross_context(TkmCpuRef *ref, const double *ctx, int seq_len, int ctx_dim) {
    if (!ref || !ref->graph) return;
    free(ref->cross_ctx);
    free(ref->cross_dctx);
    ref->cross_ctx  = NULL;
    ref->cross_dctx = NULL;
    ref->cross_ctx_len = 0;
    ref->cross_ctx_dim = 0;
    if (!ctx || seq_len <= 0 || ctx_dim <= 0) return;
    int B = ref->graph->batch_size > 0 ? ref->graph->batch_size : 1;
    size_t elems = (size_t)B * (size_t)seq_len * (size_t)ctx_dim;
    ref->cross_ctx  = (double*)malloc(elems * sizeof(double));
    ref->cross_dctx = (double*)calloc(elems, sizeof(double));
    if (ref->cross_ctx) {
        memcpy(ref->cross_ctx, ctx, elems * sizeof(double));
        ref->cross_ctx_len = seq_len;
        ref->cross_ctx_dim = ctx_dim;
    }
}

void tkm_cpu_ref_set_timesteps(TkmCpuRef *ref, const double *ts, int count) {
    if (!ref || !ref->graph) return;
    free(ref->timesteps);
    ref->timesteps = NULL;
    if (!ts || count <= 0) return;
    int B = ref->graph->batch_size > 0 ? ref->graph->batch_size : 1;
    ref->timesteps = (double*)malloc((size_t)B * sizeof(double));
    if (ref->timesteps) {
        for (int b = 0; b < B; b++) ref->timesteps[b] = ts[(b < count) ? b : (count - 1)];
    }
}

void tkm_cpu_ref_set_cond_vector(TkmCpuRef *ref, const double *cond, int cond_dim) {
    if (!ref || !ref->graph) return;
    free(ref->cond_vec);
    free(ref->cond_dvec);
    ref->cond_vec  = NULL;
    ref->cond_dvec = NULL;
    ref->cond_dim  = 0;
    if (!cond || cond_dim <= 0) return;
    int B = ref->graph->batch_size > 0 ? ref->graph->batch_size : 1;
    size_t elems = (size_t)B * (size_t)cond_dim;
    ref->cond_vec  = (double*)malloc(elems * sizeof(double));
    ref->cond_dvec = (double*)calloc(elems, sizeof(double));
    if (ref->cond_vec) {
        memcpy(ref->cond_vec, cond, elems * sizeof(double));
        ref->cond_dim = cond_dim;
    }
}

void tkm_cpu_ref_set_mse_target(TkmCpuRef *ref, const double *target, size_t elems) {
    if (!ref) return;
    free(ref->mse_target);
    ref->mse_target = NULL;
    ref->mse_target_elems = 0;
    if (!target || elems == 0) return;
    ref->mse_target = (double*)malloc(elems * sizeof(double));
    if (ref->mse_target) {
        memcpy(ref->mse_target, target, elems * sizeof(double));
        ref->mse_target_elems = elems;
    }
}

static int cpu_resolve_rope_pos(const TkmCpuRef *ref, const TkmNode *n, int row, int seq_len, int lane) {
    if (n->rope_2d) {
        int rH = (n->H > 0) ? n->H : 1;
        int rW = (n->W > 0) ? n->W : 1;
        int hd = (n->head_dim > 0) ? n->head_dim : (n->C <= 128 ? n->C : 64);
        int qtr = (hd / 4 > 0) ? (hd / 4) : 1;
        int s_local = row % (rH * rW);
        int py = s_local / rW, px = s_local % rW;
        return (lane < qtr) ? py : px;
    }
    int rseq = (seq_len > 0) ? seq_len : 1;
    int s_local = row % rseq;
    int b_idx = row / rseq;
    int pos = s_local;
    if (n->mrope_sections[0] > 0 && ref->mrope_pos && ref->mrope_len > 0) {
        int t0 = n->mrope_sections[0];
        int t1 = t0 + n->mrope_sections[1];
        if (s_local < ref->mrope_len) {
            const int32_t *thw = &ref->mrope_pos[((size_t)b_idx * (size_t)ref->mrope_stride + (size_t)s_local) * 3u];
            pos = (lane < t0) ? (int)thw[0] : ((lane < t1) ? (int)thw[1] : (int)thw[2]);
        } else {
            const int32_t *last = &ref->mrope_pos[((size_t)b_idx * (size_t)ref->mrope_stride + (size_t)(ref->mrope_len - 1)) * 3u];
            int mx = (last[0] > last[1]) ? (int)last[0] : (int)last[1];
            if ((int)last[2] > mx) mx = (int)last[2];
            pos = mx + (s_local - ref->mrope_len + 1);
        }
    }
    return pos;
}

void tkm_cpu_ref_zero_grads(TkmCpuRef *ref) {
    int B = ref->graph->batch_size;
    if (ref->cross_dctx && ref->cross_ctx_len > 0 && ref->cross_ctx_dim > 0) {
        memset(ref->cross_dctx, 0, (size_t)B * (size_t)ref->cross_ctx_len * (size_t)ref->cross_ctx_dim * sizeof(double));
    }
    if (ref->cond_dvec && ref->cond_dim > 0) {
        memset(ref->cond_dvec, 0, (size_t)B * (size_t)ref->cond_dim * sizeof(double));
    }
    for (int i = 0; i < ref->graph->num_nodes; i++) {
        const TkmNode *n = &ref->graph->nodes[i];
        TkmCpuNodeParams *p = &ref->params[i];
        int rows = B * n->H * n->W;
        int C = n->C;
        int bn = p->bias_elems > 0 ? p->bias_elems : C;
        if (rows > 0 && C > 0 && ref->grads[i]) {
            memset(ref->grads[i], 0, (size_t)rows * C * sizeof(double));
        }
        if (p->dW)    memset(p->dW,    0, (size_t)p->in_dim * p->out_dim * sizeof(double));
        if (p->dbias) memset(p->dbias, 0, (size_t)bn * sizeof(double));
        if (p->dw_vec)memset(p->dw_vec,0, (size_t)C * sizeof(double));
        if (p->dbeta) memset(p->dbeta, 0, (size_t)C * sizeof(double));
        for (int s = 0; s < p->lora_slices; s++) {
            int Ks = p->lora_slice_k[s] > 0 ? p->lora_slice_k[s] : p->in_dim;
            if (p->lora_dA[s]) memset(p->lora_dA[s], 0, (size_t)Ks * p->lora_r * sizeof(double));
            if (p->lora_dB[s]) memset(p->lora_dB[s], 0, (size_t)p->lora_r * p->lora_slice_n[s] * sizeof(double));
        }
    }
}

int tkm_cpu_ref_sync_params_from_gpu(TkmCpuRef *ref, TkmRuntime *rt, int quantize_w_fp16) {
    if (!ref || !ref->graph || !ref->params || !rt) return 0;
    const TkmGraph *g = tkm_runtime_get_graph(rt);
    if (!g || g->num_nodes != ref->graph->num_nodes) return 0;
    for (int i = 0; i < g->num_nodes; i++) {
        if (!tkm_audit_node_resource_active(g, i)) continue;
        if (!tkm_audit_pull_node_params(rt, i, &ref->params[i], quantize_w_fp16))
            return 0;
    }
    return 1;
}

/* Helper: Forward of a single fluid/norm node on a [rows, C] buffer */
static void cpu_exec_fluid_or_norm_fwd(const TkmCpuRef *ref, int nid, const double *in_buf, double *out_buf, int is_eval) {
    const TkmNode *n = &ref->graph->nodes[nid];
    const TkmCpuNodeParams *p = &ref->params[nid];
    int B = ref->graph->batch_size;
    int rows = B * n->H * n->W;
    int C = n->C;
    int seq_len = n->H * n->W > 0 ? n->H * n->W : 1;

    if (n->op == OP_LN || n->op == OP_BN) {
        double eps = (double)n->fval;
        for (int r = 0; r < rows; r++) {
            const double *xr = in_buf + (size_t)r * C;
            double *yr = out_buf + (size_t)r * C;
            double mean = 0.0;
            for (int c = 0; c < C; c++) mean += xr[c];
            mean /= (double)C;
            double var = 0.0;
            for (int c = 0; c < C; c++) {
                double d = xr[c] - mean;
                var += d * d;
            }
            var /= (double)C;
            double istd = 1.0 / sqrt(var + eps);
            for (int c = 0; c < C; c++) {
                double xh = (xr[c] - mean) * istd;
                double gm = p->w_vec ? p->w_vec[c] : 1.0;
                double bt = p->beta  ? p->beta[c]  : 0.0;
                yr[c] = gm * xh + bt;
            }
        }
        return;
    }

    if (n->op == OP_RMSNORM || n->op == OP_L2NORM) {
        double eps = (double)n->fval;
        for (int r = 0; r < rows; r++) {
            const double *xr = in_buf + (size_t)r * C;
            double *yr = out_buf + (size_t)r * C;
            double sq = 0.0;
            for (int c = 0; c < C; c++) sq += xr[c] * xr[c];
            double istd = 1.0 / sqrt(sq / (double)C + eps);
            for (int c = 0; c < C; c++) {
                double xh = xr[c] * istd;
                double gm = (n->op == OP_RMSNORM && p->w_vec) ? p->w_vec[c] : 1.0;
                yr[c] = xh * gm;
            }
        }
        return;
    }

    if (n->op == OP_QKNORM && n->q_c > 0) {
        /* Fused 3-Way QKV-Prep: Bias + Optional Per-Head QK RMSNorm + Optional Per-Head QK RoPE */
        int qk_c = n->q_c + n->k_c;
        int hd = n->head_dim > 0 ? n->head_dim : 64;
        for (int r = 0; r < rows; r++) {
            int pos = r % seq_len;
            const double *xr = in_buf + (size_t)r * C;
            double *yr = out_buf + (size_t)r * C;
            for (int c = 0; c < C; c++) {
                yr[c] = xr[c] + (p->bias ? p->bias[c] : 0.0);
            }
            if (n->has_qknorm) {
                int num_heads = qk_c / hd;
                double eps = (n->fval > 0.0f) ? (double)n->fval : 1e-5;
                for (int h = 0; h < num_heads; h++) {
                    double sq = 0.0;
                    for (int d = 0; d < hd; d++) {
                        double v = yr[h * hd + d];
                        sq += v * v;
                    }
                    double istd = 1.0 / sqrt(sq / (double)hd + eps);
                    for (int d = 0; d < hd; d++) {
                        int c = h * hd + d;
                        double gm = p->w_vec ? p->w_vec[c] : 1.0;
                        yr[c] = yr[c] * istd * gm;
                    }
                }
            }
            if (n->has_rope) {
                int num_heads = qk_c / hd;
                for (int h = 0; h < num_heads; h++) {
                    for (int lane = 0; lane < hd / 2; lane++) {
                        int c0 = h * hd + 2 * lane;
                        int mpos = cpu_resolve_rope_pos(ref, n, r, seq_len, lane);
                        double u0, u1;
                        tkm_cpu_rope_pair(n, mpos, lane, hd, yr[c0], yr[c0 + 1], 0, &u0, &u1);
                        yr[c0]     = u0;
                        yr[c0 + 1] = u1;
                    }
                }
            }
        }
        return;
    }

    if (n->op == OP_QKNORM) {
        /* Standalone per-head QK RMSNorm */
        int hd = n->head_dim > 0 ? n->head_dim : 64;
        double eps = (double)n->fval;
        int num_heads = C / hd;
        for (int r = 0; r < rows; r++) {
            const double *xr = in_buf + (size_t)r * C;
            double *yr = out_buf + (size_t)r * C;
            for (int h = 0; h < num_heads; h++) {
                double sq = 0.0;
                for (int d = 0; d < hd; d++) {
                    double v = xr[h * hd + d];
                    sq += v * v;
                }
                double istd = 1.0 / sqrt(sq / (double)hd + eps);
                for (int d = 0; d < hd; d++) {
                    int c = h * hd + d;
                    double gm = p->w_vec ? p->w_vec[c] : 1.0;
                    yr[c] = xr[c] * istd * gm;
                }
            }
        }
        return;
    }

    if (n->op == OP_ROPE) {
        int hd = n->head_dim > 0 ? n->head_dim : (C <= 128 ? C : 64);
        int num_heads = C / hd;
        for (int r = 0; r < rows; r++) {
            const double *xr = in_buf + (size_t)r * C;
            double *yr = out_buf + (size_t)r * C;
            for (int h = 0; h < num_heads; h++) {
                for (int lane = 0; lane < hd / 2; lane++) {
                    int c0 = h * hd + 2 * lane;
                    int mpos = cpu_resolve_rope_pos(ref, n, r, seq_len, lane);
                    tkm_cpu_rope_pair(n, mpos, lane, hd, xr[c0], xr[c0 + 1], 0, &yr[c0], &yr[c0 + 1]);
                }
            }
        }
        return;
    }

    if (n->op == OP_DROP) {
        if (is_eval || n->fval <= 0.0f) {
            memcpy(out_buf, in_buf, (size_t)rows * C * sizeof(double));
            return;
        }
        double ikp = 1.0 / (1.0 - (double)n->fval);
        int C2 = C / 2;
        for (int r = 0; r < rows; r++) {
            for (int t = 0; t < C2; t++) {
                size_t idx2 = (size_t)r * C2 + t;
                uint16_t m = (p->has_gpu_mask && p->drop_mask) ? p->drop_mask[idx2] : 0x0101u;
                int k0 = (m & 0xFF) != 0;
                int k1 = (m >> 8) != 0;
                out_buf[(size_t)r * C + 2 * t + 0] = k0 ? in_buf[(size_t)r * C + 2 * t + 0] * ikp : 0.0;
                out_buf[(size_t)r * C + 2 * t + 1] = k1 ? in_buf[(size_t)r * C + 2 * t + 1] * ikp : 0.0;
            }
        }
        return;
    }

    if (n->op == OP_ADD) {
        const double *br = ref->acts[n->in1];
        const TkmNode *bn = &ref->graph->nodes[n->in1];
        if (bn->H == 1 && bn->W == 1 && (n->H * n->W) > 1) {
            int S = n->H * n->W;
            for (int b = 0; b < B; b++) {
                for (int s = 0; s < S; s++) {
                    for (int c = 0; c < C; c++) {
                        size_t idx = ((size_t)b * S + s) * C + c;
                        out_buf[idx] = in_buf[idx] + br[(size_t)b * C + c];
                    }
                }
            }
        } else {
            size_t tot = (size_t)rows * C;
            for (size_t i = 0; i < tot; i++) out_buf[i] = in_buf[i] + br[i];
        }
        return;
    }

    if (n->op == OP_MUL && n->in1 >= 0) {
        const double *br = ref->acts[n->in1];
        const TkmNode *bn = &ref->graph->nodes[n->in1];
        if (bn->H == 1 && bn->W == 1 && (n->H * n->W) > 1) {
            int S = n->H * n->W;
            for (int b = 0; b < B; b++) {
                for (int s = 0; s < S; s++) {
                    for (int c = 0; c < C; c++) {
                        size_t idx = ((size_t)b * S + s) * C + c;
                        out_buf[idx] = in_buf[idx] * br[(size_t)b * C + c];
                    }
                }
            }
        } else {
            size_t tot = (size_t)rows * C;
            for (size_t i = 0; i < tot; i++) out_buf[i] = in_buf[i] * br[i];
        }
        return;
    }

    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < C; c++) {
            double w = p->w_vec ? p->w_vec[c] : 1.0;
            double b = p->bias  ? p->bias[c]  : 0.0;
            double bt = p->beta ? p->beta[c]  : 0.0;
            out_buf[(size_t)r * C + c] = tkm_cpu_scalar_op_fwd(n, in_buf[(size_t)r * C + c], w, b, bt);
        }
    }
}

/* Helper: Backward of a single fluid/norm node on [rows, C], accumulating into din_buf and node param grads */
static void cpu_exec_fluid_or_norm_bwd(TkmCpuRef *ref, int nid,
                                       const double *pre_buf, const double *dout_buf, double *din_buf) {
    const TkmNode *n = &ref->graph->nodes[nid];
    TkmCpuNodeParams *p = &ref->params[nid];
    int B = ref->graph->batch_size;
    int rows = B * n->H * n->W;
    int C = n->C;
    int seq_len = n->H * n->W > 0 ? n->H * n->W : 1;

    if (n->op == OP_LN || n->op == OP_BN) {
        double eps = (double)n->fval;
        for (int r = 0; r < rows; r++) {
            const double *xr = pre_buf  + (size_t)r * C;
            const double *dy = dout_buf + (size_t)r * C;
            double       *dx = din_buf  + (size_t)r * C;
            double mean = 0.0;
            for (int c = 0; c < C; c++) mean += xr[c];
            mean /= (double)C;
            double var = 0.0;
            for (int c = 0; c < C; c++) {
                double d = xr[c] - mean;
                var += d * d;
            }
            var /= (double)C;
            double istd = 1.0 / sqrt(var + eps);

            double m1 = 0.0, m2 = 0.0;
            for (int c = 0; c < C; c++) {
                double xh = (xr[c] - mean) * istd;
                double gm = p->w_vec ? p->w_vec[c] : 1.0;
                if (p->dw_vec) p->dw_vec[c] += dy[c] * xh;
                if (p->dbeta)  p->dbeta[c]  += dy[c];
                double dxh = dy[c] * gm;
                m1 += dxh;
                m2 += dxh * xh;
            }
            m1 /= (double)C;
            m2 /= (double)C;
            for (int c = 0; c < C; c++) {
                double xh = (xr[c] - mean) * istd;
                double gm = p->w_vec ? p->w_vec[c] : 1.0;
                double dxh = dy[c] * gm;
                dx[c] += istd * (dxh - m1 - xh * m2);
            }
        }
        return;
    }

    if (n->op == OP_RMSNORM || n->op == OP_L2NORM) {
        double eps = (double)n->fval;
        for (int r = 0; r < rows; r++) {
            const double *xr = pre_buf  + (size_t)r * C;
            const double *dy = dout_buf + (size_t)r * C;
            double       *dx = din_buf  + (size_t)r * C;
            double sq = 0.0;
            for (int c = 0; c < C; c++) sq += xr[c] * xr[c];
            double istd = 1.0 / sqrt(sq / (double)C + eps);
            double m2 = 0.0;
            for (int c = 0; c < C; c++) {
                double xh = xr[c] * istd;
                double gm = (n->op == OP_RMSNORM && p->w_vec) ? p->w_vec[c] : 1.0;
                if (n->op == OP_RMSNORM && p->dw_vec) p->dw_vec[c] += dy[c] * xh;
                double dxh = dy[c] * gm;
                m2 += dxh * xh;
            }
            m2 /= (double)C;
            for (int c = 0; c < C; c++) {
                double xh = xr[c] * istd;
                double gm = (n->op == OP_RMSNORM && p->w_vec) ? p->w_vec[c] : 1.0;
                double dxh = dy[c] * gm;
                dx[c] += istd * (dxh - xh * m2);
            }
        }
        return;
    }

    if (n->op == OP_QKNORM && n->q_c > 0) {
        int qk_c = n->q_c + n->k_c;
        int hd = n->head_dim > 0 ? n->head_dim : 64;
        double *tmp_dy = (double*)malloc((size_t)C * sizeof(double));
        double *tmp_x  = (double*)malloc((size_t)C * sizeof(double));
        for (int r = 0; r < rows; r++) {
            int pos = r % seq_len;
            const double *xr = pre_buf  + (size_t)r * C;
            const double *dy = dout_buf + (size_t)r * C;
            double       *dx = din_buf  + (size_t)r * C;
            for (int c = 0; c < C; c++) {
                tmp_dy[c] = dy[c];
                tmp_x[c]  = xr[c] + (p->bias ? p->bias[c] : 0.0);
            }
            if (n->has_rope) {
                int num_heads = qk_c / hd;
                for (int h = 0; h < num_heads; h++) {
                    for (int lane = 0; lane < hd / 2; lane++) {
                        int c0 = h * hd + 2 * lane;
                        int mpos = cpu_resolve_rope_pos(ref, n, r, seq_len, lane);
                        double u0, u1;
                        tkm_cpu_rope_pair(n, mpos, lane, hd, tmp_dy[c0], tmp_dy[c0 + 1], 1, &u0, &u1);
                        tmp_dy[c0]     = u0;
                        tmp_dy[c0 + 1] = u1;
                    }
                }
            }
            if (n->has_qknorm) {
                int num_heads = qk_c / hd;
                double eps = (n->fval > 0.0f) ? (double)n->fval : 1e-5;
                for (int h = 0; h < num_heads; h++) {
                    double sq = 0.0;
                    for (int d = 0; d < hd; d++) {
                        double v = tmp_x[h * hd + d];
                        sq += v * v;
                    }
                    double istd = 1.0 / sqrt(sq / (double)hd + eps);
                    double m2 = 0.0;
                    for (int d = 0; d < hd; d++) {
                        int c = h * hd + d;
                        double xh = tmp_x[c] * istd;
                        double gm = p->w_vec ? p->w_vec[c] : 1.0;
                        if (p->dw_vec) p->dw_vec[c] += tmp_dy[c] * xh;
                        m2 += (tmp_dy[c] * gm) * xh;
                    }
                    m2 /= (double)hd;
                    for (int d = 0; d < hd; d++) {
                        int c = h * hd + d;
                        double xh = tmp_x[c] * istd;
                        double gm = p->w_vec ? p->w_vec[c] : 1.0;
                        double dxh = tmp_dy[c] * gm;
                        tmp_dy[c] = istd * (dxh - xh * m2);
                    }
                }
            }
            for (int c = 0; c < C; c++) {
                if (p->dbias) p->dbias[c] += tmp_dy[c];
                dx[c] += tmp_dy[c];
            }
        }
        free(tmp_dy);
        free(tmp_x);
        return;
    }

    if (n->op == OP_QKNORM) {
        int hd = n->head_dim > 0 ? n->head_dim : 64;
        double eps = (double)n->fval;
        int num_heads = C / hd;
        for (int r = 0; r < rows; r++) {
            const double *xr = pre_buf  + (size_t)r * C;
            const double *dy = dout_buf + (size_t)r * C;
            double       *dx = din_buf  + (size_t)r * C;
            for (int h = 0; h < num_heads; h++) {
                double sq = 0.0;
                for (int d = 0; d < hd; d++) {
                    double v = xr[h * hd + d];
                    sq += v * v;
                }
                double istd = 1.0 / sqrt(sq / (double)hd + eps);
                double m2 = 0.0;
                for (int d = 0; d < hd; d++) {
                    int c = h * hd + d;
                    double xh = xr[c] * istd;
                    double gm = p->w_vec ? p->w_vec[c] : 1.0;
                    if (p->dw_vec) p->dw_vec[c] += dy[c] * xh;
                    m2 += (dy[c] * gm) * xh;
                }
                m2 /= (double)hd;
                for (int d = 0; d < hd; d++) {
                    int c = h * hd + d;
                    double xh = xr[c] * istd;
                    double gm = p->w_vec ? p->w_vec[c] : 1.0;
                    double dxh = dy[c] * gm;
                    dx[c] += istd * (dxh - xh * m2);
                }
            }
        }
        return;
    }

    if (n->op == OP_ROPE) {
        int hd = n->head_dim > 0 ? n->head_dim : (C <= 128 ? C : 64);
        int num_heads = C / hd;
        for (int r = 0; r < rows; r++) {
            const double *dy = dout_buf + (size_t)r * C;
            double       *dx = din_buf  + (size_t)r * C;
            for (int h = 0; h < num_heads; h++) {
                for (int lane = 0; lane < hd / 2; lane++) {
                    int c0 = h * hd + 2 * lane;
                    int mpos = cpu_resolve_rope_pos(ref, n, r, seq_len, lane);
                    double g0, g1;
                    tkm_cpu_rope_pair(n, mpos, lane, hd, dy[c0], dy[c0 + 1], 1, &g0, &g1);
                    dx[c0]     += g0;
                    dx[c0 + 1] += g1;
                }
            }
        }
        return;
    }

    if (n->op == OP_DROP) {
        if (n->fval <= 0.0f) {
            size_t tot = (size_t)rows * C;
            for (size_t i = 0; i < tot; i++) din_buf[i] += dout_buf[i];
            return;
        }
        double ikp = 1.0 / (1.0 - (double)n->fval);
        int C2 = C / 2;
        for (int r = 0; r < rows; r++) {
            for (int t = 0; t < C2; t++) {
                size_t idx2 = (size_t)r * C2 + t;
                uint16_t m = (p->has_gpu_mask && p->drop_mask) ? p->drop_mask[idx2] : 0x0101u;
                int k0 = (m & 0xFF) != 0;
                int k1 = (m >> 8) != 0;
                din_buf[(size_t)r * C + 2 * t + 0] += k0 ? dout_buf[(size_t)r * C + 2 * t + 0] * ikp : 0.0;
                din_buf[(size_t)r * C + 2 * t + 1] += k1 ? dout_buf[(size_t)r * C + 2 * t + 1] * ikp : 0.0;
            }
        }
        return;
    }

    if (n->op == OP_ADD) {
        double *dbr = ref->grads[n->in1];
        const TkmNode *bn = &ref->graph->nodes[n->in1];
        if (bn->H == 1 && bn->W == 1 && (n->H * n->W) > 1) {
            int S = n->H * n->W;
            for (int b = 0; b < B; b++) {
                for (int s = 0; s < S; s++) {
                    for (int c = 0; c < C; c++) {
                        size_t idx = ((size_t)b * S + s) * C + c;
                        din_buf[idx]           += dout_buf[idx];
                        dbr[(size_t)b * C + c] += dout_buf[idx];
                    }
                }
            }
        } else {
            size_t tot = (size_t)rows * C;
            for (size_t i = 0; i < tot; i++) {
                din_buf[i] += dout_buf[i];
                dbr[i]     += dout_buf[i];
            }
        }
        return;
    }

    if (n->op == OP_MUL && n->in1 >= 0) {
        const double *br = ref->acts[n->in1];
        double *dbr = ref->grads[n->in1];
        const TkmNode *bn = &ref->graph->nodes[n->in1];
        if (bn->H == 1 && bn->W == 1 && (n->H * n->W) > 1) {
            int S = n->H * n->W;
            for (int b = 0; b < B; b++) {
                for (int s = 0; s < S; s++) {
                    for (int c = 0; c < C; c++) {
                        size_t idx = ((size_t)b * S + s) * C + c;
                        din_buf[idx]           += dout_buf[idx] * br[(size_t)b * C + c];
                        dbr[(size_t)b * C + c] += dout_buf[idx] * pre_buf[idx];
                    }
                }
            }
        } else {
            size_t tot = (size_t)rows * C;
            for (size_t i = 0; i < tot; i++) {
                din_buf[i] += dout_buf[i] * br[i];
                dbr[i]     += dout_buf[i] * pre_buf[i];
            }
        }
        return;
    }

    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < C; c++) {
            double w = p->w_vec ? p->w_vec[c] : 1.0;
            double dx = 0.0, dw = 0.0, db = 0.0, dbeta = 0.0;
            tkm_cpu_scalar_op_bwd(n, pre_buf[(size_t)r * C + c], dout_buf[(size_t)r * C + c], w,
                                  &dx, &dw, &db, &dbeta);
            din_buf[(size_t)r * C + c] += dx;
            if (p->dw_vec) p->dw_vec[c] += dw;
            if (p->dbias)  p->dbias[c]  += db;
            if (p->dbeta)  p->dbeta[c]  += dbeta;
        }
    }
}

double tkm_cpu_ref_forward_i32(TkmCpuRef *ref, const double *input, const int32_t *labels, int is_eval) {
    const TkmGraph *g = ref->graph;
    int B = g->batch_size;
    size_t in_elems = (size_t)B * g->nodes[0].H * g->nodes[0].W * g->nodes[0].C;
    memcpy(ref->acts[0], input, in_elems * sizeof(double));

    double total_loss = 0.0;

    for (int i = 1; i < g->num_nodes; i++) {
        const TkmNode *n = &g->nodes[i];
        if (n->dead && n->plasma_grp < 0) {
            continue;
        }
        const TkmCpuNodeParams *p = &ref->params[i];
        const double *in0 = (n->in0 >= 0) ? ref->acts[n->in0] : NULL;
        double *out = ref->acts[i];
        int rows = B * n->H * n->W;
        int C = n->C;

        if (n->cat == CAT_COORD) {
            coord_forward(ref, n, is_eval);
            continue;
        }

        switch (n->op) {
            case OP_EMBEDDING: {
                int V = n->vocab_size;
                for (int r = 0; r < rows; r++) {
                    int tok = (int)llround(in0[r]);
                    if (tok < 0) tok = 0;
                    if (tok >= V) tok = V - 1;
                    memcpy(out + (size_t)r * C, p->W + (size_t)tok * C, (size_t)C * sizeof(double));
                }
                break;
            }
            case OP_MOE_FFN: {
                int E = n->moe_experts, K_top = n->moe_top_k, D = n->moe_interm;
                int S = n->moe_shared_interm;
                int has_sg = (S > 0 && n->moe_shared_gate) ? 1 : 0;
                const double *W_router = p->W;
                const double *W_gu     = W_router + (size_t)C * (size_t)E;
                const double *W_down   = W_gu + (size_t)E * (size_t)C * (size_t)(2 * D);
                const double *W_sh_gu  = W_down + (size_t)E * (size_t)D * (size_t)C;
                const double *W_sh_dn  = W_sh_gu + ((S > 0) ? ((size_t)C * (size_t)(2 * S)) : 0);
                const double *W_sh_gt  = W_sh_dn + ((S > 0) ? ((size_t)S * (size_t)C) : 0);
                double  *probs   = (double*)malloc((size_t)E * sizeof(double));
                int32_t *tk_idx  = (int32_t*)malloc((size_t)K_top * sizeof(int32_t));
                double  *tk_w    = (double*)malloc((size_t)K_top * sizeof(double));
                double  *h_buf   = (double*)malloc((size_t)(K_top > 0 ? K_top : 1) * (size_t)D * sizeof(double));
                double  *xa0     = (p->lora_r > 0) ? (double*)malloc((size_t)p->lora_r * sizeof(double)) : NULL;
                double  *ha1     = (p->lora_r > 0) ? (double*)malloc((size_t)p->lora_r * sizeof(double)) : NULL;
                double  *sh_h    = (S > 0) ? (double*)malloc((size_t)S * sizeof(double)) : NULL;
                double lscale    = (p->lora_r > 0) ? (p->lora_alpha / (double)p->lora_r) : 0.0;
                for (int r = 0; r < rows; r++) {
                    const double *xr = in0 + (size_t)r * (size_t)C;
                    double *yr = out + (size_t)r * (size_t)C;
                    double mx = -1e300;
                    for (int e = 0; e < E; e++) {
                        double acc = 0.0;
                        for (int k = 0; k < C; k++) acc += xr[k] * W_router[(size_t)k * (size_t)E + (size_t)e];
                        probs[e] = acc;
                        if (acc > mx) mx = acc;
                    }
                    double lsum = 0.0;
                    for (int e = 0; e < E; e++) { probs[e] = exp(probs[e] - mx); lsum += probs[e]; }
                    for (int e = 0; e < E; e++) probs[e] = (lsum > 0.0) ? (probs[e] / lsum) : 0.0;
                    double sum_w = 0.0;
                    for (int m = 0; m < K_top; m++) {
                        double bm = -1.0;
                        int be = E;
                        for (int e = 0; e < E; e++) {
                            if (probs[e] > bm || (probs[e] == bm && e < be)) { bm = probs[e]; be = e; }
                        }
                        probs[be] = -2.0;
                        tk_idx[m] = be;
                        tk_w[m]   = bm;
                        sum_w    += bm;
                    }
                    if (n->moe_norm_topk && sum_w > 0.0) {
                        for (int m = 0; m < K_top; m++) tk_w[m] /= sum_w;
                    }
                    if (p->lora_r > 0 && p->lora_slices >= 2) {
                        for (int j = 0; j < p->lora_r; j++) {
                            double acc = 0.0;
                            for (int k = 0; k < C; k++) acc += xr[k] * p->lora_A[0][(size_t)k * (size_t)p->lora_r + (size_t)j];
                            xa0[j] = acc;
                            ha1[j] = 0.0;
                        }
                    }
                    for (int c = 0; c < C; c++) yr[c] = 0.0;
                    for (int m = 0; m < K_top; m++) {
                        int e = tk_idx[m];
                        double wm = tk_w[m];
                        const double *we = W_gu + (size_t)e * (size_t)(2 * C * D);
                        const double *wd = W_down + (size_t)e * (size_t)(D * C);
                        double *hm = h_buf + (size_t)m * (size_t)D;
                        for (int d = 0; d < D; d++) {
                            double u = 0.0, v = 0.0;
                            for (int k = 0; k < C; k++) {
                                u += xr[k] * we[(size_t)k * (size_t)(2 * D) + (size_t)d];
                                v += xr[k] * we[(size_t)k * (size_t)(2 * D) + (size_t)(D + d)];
                            }
                            if (p->lora_r > 0 && p->lora_slices >= 2) {
                                int N0 = E * 2 * D;
                                int col_u = e * 2 * D + d;
                                int col_v = col_u + D;
                                double du = 0.0, dv = 0.0;
                                for (int j = 0; j < p->lora_r; j++) {
                                    du += xa0[j] * p->lora_B[0][(size_t)j * (size_t)N0 + (size_t)col_u];
                                    dv += xa0[j] * p->lora_B[0][(size_t)j * (size_t)N0 + (size_t)col_v];
                                }
                                u += lscale * du;
                                v += lscale * dv;
                            }
                            double sig = 1.0 / (1.0 + exp(-u));
                            hm[d] = (u * sig) * v;
                        }
                        for (int c = 0; c < C; c++) {
                            double ye = 0.0;
                            for (int d = 0; d < D; d++) ye += hm[d] * wd[(size_t)d * (size_t)C + (size_t)c];
                            yr[c] += wm * ye;
                        }
                        if (p->lora_r > 0 && p->lora_slices >= 2) {
                            const double *a1e = p->lora_A[1] + (size_t)(e * D) * (size_t)p->lora_r;
                            for (int j = 0; j < p->lora_r; j++) {
                                double acc = 0.0;
                                for (int d = 0; d < D; d++) acc += hm[d] * a1e[(size_t)d * (size_t)p->lora_r + (size_t)j];
                                ha1[j] += wm * acc;
                            }
                        }
                    }
                    if (p->lora_r > 0 && p->lora_slices >= 2) {
                        for (int j = 0; j < p->lora_r; j++) {
                            double s_ha = lscale * ha1[j];
                            const double *b1j = p->lora_B[1] + (size_t)j * (size_t)C;
                            for (int c = 0; c < C; c++) yr[c] += s_ha * b1j[c];
                        }
                    }
                    if (S > 0) {
                        for (int d = 0; d < S; d++) {
                            double u = 0.0, v = 0.0;
                            for (int k = 0; k < C; k++) {
                                u += xr[k] * W_sh_gu[(size_t)k * (size_t)(2 * S) + (size_t)d];
                                v += xr[k] * W_sh_gu[(size_t)k * (size_t)(2 * S) + (size_t)(S + d)];
                            }
                            double sig = 1.0 / (1.0 + exp(-u));
                            sh_h[d] = (u * sig) * v;
                        }
                        double gprob = 1.0;
                        if (has_sg) {
                            double gdot = 0.0;
                            for (int k = 0; k < C; k++) gdot += xr[k] * W_sh_gt[k];
                            gprob = 1.0 / (1.0 + exp(-gdot));
                        }
                        for (int c = 0; c < C; c++) {
                            double ys = 0.0;
                            for (int d = 0; d < S; d++) ys += sh_h[d] * W_sh_dn[(size_t)d * (size_t)C + (size_t)c];
                            yr[c] += gprob * ys;
                        }
                    }
                }
                free(probs); free(tk_idx); free(tk_w); free(h_buf);
                free(xa0); free(ha1); free(sh_h);
                break;
            }
            case OP_FC:
            case OP_FC_TWIN_FUSED:
            case OP_FC_QKV_FUSED: {
                int K = p->in_dim, N_out = p->out_dim;
                if (n->op == OP_FC && n->tie_nid >= 0) {
                    const double *E = ref->params[n->tie_nid].W;
                    for (int r = 0; r < rows; r++) {
                        const double *xr = in0 + (size_t)r * K;
                        double *yr = out + (size_t)r * N_out;
                        for (int o = 0; o < N_out; o++) {
                            const double *eo = E + (size_t)o * K;
                            double acc = 0.0;
                            for (int k = 0; k < K; k++) acc += xr[k] * eo[k];
                            yr[o] = acc;
                        }
                    }
                } else {
                    for (int r = 0; r < rows; r++) {
                        const double *xr = in0 + (size_t)r * K;
                        double *yr = out + (size_t)r * N_out;
                        for (int o = 0; o < N_out; o++) yr[o] = 0.0;
                        for (int k = 0; k < K; k++) {
                            double xk = xr[k];
                            const double *wk = p->W + (size_t)k * N_out;
                            for (int o = 0; o < N_out; o++) yr[o] += xk * wk[o];
                        }
                    }
                }
                if (p->lora_r > 0 && p->lora_slices > 0) {
                    int rank = p->lora_r;
                    double lscale = p->lora_alpha / (double)rank;
                    int col_off = 0;
                    double *xa = (double*)malloc((size_t)rank * sizeof(double));
                    for (int s = 0; s < p->lora_slices; s++) {
                        int Ns = p->lora_slice_n[s];
                        const double *A = p->lora_A[s];
                        const double *B_m = p->lora_B[s];
                        for (int r = 0; r < rows; r++) {
                            const double *xr = in0 + (size_t)r * K;
                            double *yr = out + (size_t)r * N_out + col_off;
                            for (int j = 0; j < rank; j++) xa[j] = 0.0;
                            for (int k = 0; k < K; k++) {
                                double xk = xr[k];
                                const double *ak = A + (size_t)k * rank;
                                for (int j = 0; j < rank; j++) xa[j] += xk * ak[j];
                            }
                            for (int j = 0; j < rank; j++) {
                                double s_xaj = lscale * xa[j];
                                const double *bj = B_m + (size_t)j * Ns;
                                for (int o = 0; o < Ns; o++) yr[o] += s_xaj * bj[o];
                            }
                        }
                        col_off += Ns;
                    }
                    free(xa);
                }
                if (n->op == OP_FC && n->cublaslt_epilogue != TKM_EPILOGUE_NONE) {
                    if (p->bias) {
                        for (int r = 0; r < rows; r++) {
                            double *yr = out + (size_t)r * N_out;
                            for (int o = 0; o < N_out; o++) yr[o] += p->bias[o];
                        }
                    }
                    if (n->cublaslt_epilogue == TKM_EPILOGUE_RELU_BIAS) {
                        size_t tot = (size_t)rows * (size_t)N_out;
                        for (size_t idx = 0; idx < tot; idx++) if (out[idx] < 0.0) out[idx] = 0.0;
                    } else if (n->cublaslt_epilogue == TKM_EPILOGUE_GELU_BIAS) {
                        size_t tot = (size_t)rows * (size_t)N_out;
                        for (size_t idx = 0; idx < tot; idx++) {
                            double z = out[idx];
                            out[idx] = 0.5 * z * (1.0 + tanh(0.7978845608028654 * (z + 0.044715 * z * z * z)));
                        }
                    }
                }
                break;
            }
            case OP_CONV: {
                const TkmNode *in_node = &g->nodes[n->in0];
                int H_in = in_node->H, W_in = in_node->W, C_in = in_node->C;
                int H_out = n->H, W_out = n->W, C_out = n->C;
                int kh = n->k > 0 ? n->k : 3;
                int st = n->s > 0 ? n->s : 1;
                int pad = n->p;
                for (int b = 0; b < B; b++) {
                    for (int oy = 0; oy < H_out; oy++) {
                        for (int ox = 0; ox < W_out; ox++) {
                            double *yr = out + (((size_t)b * H_out + oy) * W_out + ox) * C_out;
                            for (int co = 0; co < C_out; co++) yr[co] = 0.0;
                            for (int ky = 0; ky < kh; ky++) {
                                int iy = oy * st - pad + ky;
                                if (iy < 0 || iy >= H_in) continue;
                                for (int kx = 0; kx < kh; kx++) {
                                    int ix = ox * st - pad + kx;
                                    if (ix < 0 || ix >= W_in) continue;
                                    int tap = ky * kh + kx;
                                    const double *xs = in0 + (((size_t)b * H_in + iy) * W_in + ix) * C_in;
                                    for (int ci = 0; ci < C_in; ci++) {
                                        double xv = xs[ci];
                                        const double *wrow = p->W + (size_t)(tap * C_in + ci) * C_out;
                                        for (int co = 0; co < C_out; co++) yr[co] += xv * wrow[co];
                                    }
                                }
                            }
                        }
                    }
                }
                break;
            }
            case OP_MIXPOOL:
            case OP_AVGPOOL: {
                const TkmNode *in_node = &g->nodes[n->in0];
                int H_in = in_node->H, W_in = in_node->W;
                int H_out = n->H, W_out = n->W;
                int kw = n->k > 0 ? n->k : 2;
                double ratio = (n->op == OP_AVGPOOL) ? 0.0 : (double)n->fval;
                double aw = (1.0 - ratio) / (double)(kw * kw);
                for (int b = 0; b < B; b++) {
                    for (int oy = 0; oy < H_out; oy++) {
                        for (int ox = 0; ox < W_out; ox++) {
                            for (int c = 0; c < C; c++) {
                                double mx = -1e300, sum = 0.0;
                                for (int ky = 0; ky < kw; ky++) {
                                    for (int kx = 0; kx < kw; kx++) {
                                        int iy = oy * kw + ky, ix = ox * kw + kx;
                                        double v = in0[(((size_t)b * H_in + iy) * W_in + ix) * C + c];
                                        if (ky == 0 && kx == 0) mx = v;
                                        else if (v > mx) mx = v;
                                        sum += v;
                                    }
                                }
                                out[(((size_t)b * H_out + oy) * W_out + ox) * C + c] = ratio * mx + aw * sum;
                            }
                        }
                    }
                }
                break;
            }
            case OP_CONV1D: {
                const TkmNode *in_node = &g->nodes[n->in0];
                int W_in = in_node->W, C_in = in_node->C;
                int W_out = n->W, C_out = n->C;
                int kw = n->k > 0 ? n->k : 3;
                int st = n->s > 0 ? n->s : 1;
                int groups = n->conv_groups > 0 ? n->conv_groups : 1;
                int pad_l = n->causal ? (kw - 1) : n->p;
                int Cin_g = C_in / groups, Cout_g = C_out / groups;
                for (int b = 0; b < B; b++) {
                    for (int ox = 0; ox < W_out; ox++) {
                        double *yr = out + ((size_t)b * W_out + ox) * C_out;
                        for (int co = 0; co < C_out; co++) {
                            int grp = co / Cout_g;
                            double acc = 0.0;
                            for (int kx = 0; kx < kw; kx++) {
                                int ix = ox * st - pad_l + kx;
                                if (ix < 0 || ix >= W_in) continue;
                                const double *xs = in0 + ((size_t)b * W_in + ix) * C_in + grp * Cin_g;
                                const double *wk = p->W + (size_t)(kx * Cin_g) * C_out + co;
                                for (int ci = 0; ci < Cin_g; ci++) {
                                    acc += xs[ci] * wk[(size_t)ci * C_out];
                                }
                            }
                            yr[co] = acc;
                        }
                    }
                }
                break;
            }
            case OP_CROSS_ATTN: {
                int C_ctx = n->ctx_dim > 0 ? n->ctx_dim : C;
                int hd = n->head_dim > 0 ? n->head_dim : 64;
                int qh = n->q_heads, kvh = n->kv_heads > 0 ? n->kv_heads : qh;
                int Q_dim = qh * hd, KV_dim = kvh * hd;
                int q_len = n->H * n->W;
                int has_ext = (ref->cross_ctx != NULL && ref->cross_ctx_len > 0 && ref->cross_ctx_dim == C_ctx);
                int kv_len = has_ext ? ref->cross_ctx_len : q_len;
                const double *ctx_src = has_ext ? ref->cross_ctx : in0;
                const double *W_q = p->W;
                const double *W_k = W_q + (size_t)C * (size_t)Q_dim;
                const double *W_v = W_k + (size_t)C_ctx * (size_t)KV_dim;
                const double *W_o = W_v + (size_t)C_ctx * (size_t)KV_dim;
                const double *b_q = p->bias;
                const double *b_k = p->bias ? (b_q + Q_dim) : NULL;
                const double *b_v = p->bias ? (b_k + KV_dim) : NULL;
                const double *b_o = p->bias ? (b_v + KV_dim) : NULL;

                double *Q = (double*)malloc((size_t)B * q_len * Q_dim * sizeof(double));
                double *K = (double*)malloc((size_t)B * kv_len * KV_dim * sizeof(double));
                double *V = (double*)malloc((size_t)B * kv_len * KV_dim * sizeof(double));
                double *O = (double*)malloc((size_t)B * q_len * Q_dim * sizeof(double));
                double *probs = (double*)malloc((size_t)kv_len * sizeof(double));
                double scale = 1.0 / sqrt((double)hd);
                int q_per_kv = qh / kvh;

                for (int r = 0; r < B * q_len; r++) {
                    const double *xr = in0 + (size_t)r * C;
                    double *qr = Q + (size_t)r * Q_dim;
                    for (int o = 0; o < Q_dim; o++) {
                        double acc = b_q ? b_q[o] : 0.0;
                        for (int k = 0; k < C; k++) acc += xr[k] * W_q[(size_t)k * Q_dim + o];
                        qr[o] = acc;
                    }
                }
                for (int r = 0; r < B * kv_len; r++) {
                    const double *cr = ctx_src + (size_t)r * C_ctx;
                    double *kr = K + (size_t)r * KV_dim;
                    double *vr = V + (size_t)r * KV_dim;
                    for (int o = 0; o < KV_dim; o++) {
                        double ak = b_k ? b_k[o] : 0.0;
                        double av = b_v ? b_v[o] : 0.0;
                        for (int k = 0; k < C_ctx; k++) {
                            ak += cr[k] * W_k[(size_t)k * KV_dim + o];
                            av += cr[k] * W_v[(size_t)k * KV_dim + o];
                        }
                        kr[o] = ak;
                        vr[o] = av;
                    }
                }
                for (int b = 0; b < B; b++) {
                    for (int qi = 0; qi < q_len; qi++) {
                        for (int h = 0; h < qh; h++) {
                            int kh = h / q_per_kv;
                            const double *qh_vec = Q + ((size_t)b * q_len + qi) * Q_dim + (size_t)h * hd;
                            double *oh_vec = O + ((size_t)b * q_len + qi) * Q_dim + (size_t)h * hd;
                            double mx = -1e300;
                            for (int kj = 0; kj < kv_len; kj++) {
                                const double *kh_vec = K + ((size_t)b * kv_len + kj) * KV_dim + (size_t)kh * hd;
                                double dot = 0.0;
                                for (int d = 0; d < hd; d++) dot += qh_vec[d] * kh_vec[d];
                                probs[kj] = dot * scale;
                                if (probs[kj] > mx) mx = probs[kj];
                            }
                            double lsum = 0.0;
                            for (int kj = 0; kj < kv_len; kj++) { probs[kj] = exp(probs[kj] - mx); lsum += probs[kj]; }
                            for (int kj = 0; kj < kv_len; kj++) probs[kj] = (lsum > 0.0) ? (probs[kj] / lsum) : 0.0;
                            for (int d = 0; d < hd; d++) oh_vec[d] = 0.0;
                            for (int kj = 0; kj < kv_len; kj++) {
                                const double *vh_vec = V + ((size_t)b * kv_len + kj) * KV_dim + (size_t)kh * hd;
                                double pj = probs[kj];
                                for (int d = 0; d < hd; d++) oh_vec[d] += pj * vh_vec[d];
                            }
                        }
                    }
                }
                for (int r = 0; r < B * q_len; r++) {
                    const double *orow = O + (size_t)r * Q_dim;
                    double *yr = out + (size_t)r * C;
                    for (int c = 0; c < C; c++) {
                        double acc = b_o ? b_o[c] : 0.0;
                        for (int k = 0; k < Q_dim; k++) acc += orow[k] * W_o[(size_t)k * C + c];
                        yr[c] = acc;
                    }
                }
                free(Q); free(K); free(V); free(O); free(probs);
                break;
            }
            case OP_GATED_DELTANET: {
                int H_g = n->q_heads, D_g = n->head_dim, inner = H_g * D_g;
                int T = n->H * n->W;
                const double *W_ba  = p->W;
                const double *W_qkv = W_ba + (size_t)C * (size_t)(2 * H_g);
                const double *W_out = W_qkv + (size_t)C * (size_t)(3 * inner);
                double *BA  = (double*)malloc((size_t)rows * (2 * H_g) * sizeof(double));
                double *QKV = (double*)malloc((size_t)rows * (3 * inner) * sizeof(double));
                double *O   = (double*)malloc((size_t)rows * inner * sizeof(double));
                double *S_mat = (double*)malloc((size_t)D_g * D_g * sizeof(double));
                double *sq  = (double*)malloc((size_t)D_g * sizeof(double));
                double *sk  = (double*)malloc((size_t)D_g * sizeof(double));
                double lscale = (p->lora_r > 0) ? (p->lora_alpha / (double)p->lora_r) : 0.0;
                double *xa = (p->lora_r > 0) ? (double*)malloc((size_t)p->lora_r * sizeof(double)) : NULL;

                for (int r = 0; r < rows; r++) {
                    const double *xr = in0 + (size_t)r * C;
                    double *bar  = BA  + (size_t)r * (2 * H_g);
                    double *qkvr = QKV + (size_t)r * (3 * inner);
                    for (int o = 0; o < 2 * H_g; o++) {
                        double acc = 0.0;
                        for (int k = 0; k < C; k++) acc += xr[k] * W_ba[(size_t)k * (2 * H_g) + o];
                        bar[o] = acc;
                    }
                    for (int o = 0; o < 3 * inner; o++) {
                        double acc = 0.0;
                        for (int k = 0; k < C; k++) acc += xr[k] * W_qkv[(size_t)k * (3 * inner) + o];
                        qkvr[o] = acc;
                    }
                    if (p->lora_r > 0 && p->lora_slices >= 2) {
                        for (int j = 0; j < p->lora_r; j++) {
                            double acc = 0.0;
                            for (int k = 0; k < C; k++) acc += xr[k] * p->lora_A[0][(size_t)k * p->lora_r + j];
                            xa[j] = acc;
                        }
                        for (int j = 0; j < p->lora_r; j++) {
                            double s_xaj = lscale * xa[j];
                            const double *b0j = p->lora_B[0] + (size_t)j * (3 * inner);
                            for (int o = 0; o < 3 * inner; o++) qkvr[o] += s_xaj * b0j[o];
                        }
                    }
                }
                double inv_sqrt_d = 1.0 / sqrt((double)D_g);
                for (int b = 0; b < B; b++) {
                    for (int h = 0; h < H_g; h++) {
                        memset(S_mat, 0, (size_t)D_g * D_g * sizeof(double));
                        double bias_b = p->bias ? p->bias[h]       : -1.0;
                        double bias_a = p->bias ? p->bias[H_g + h] :  2.0;
                        for (int t = 0; t < T; t++) {
                            size_t r = (size_t)b * T + t;
                            const double *qkvr = QKV + r * (3 * inner);
                            const double *qv = qkvr + (size_t)h * D_g;
                            const double *kv = qkvr + (size_t)inner + (size_t)h * D_g;
                            const double *vv = qkvr + (size_t)(2 * inner) + (size_t)h * D_g;
                            double q_sq = 0.0, k_sq = 0.0;
                            for (int i = 0; i < D_g; i++) { q_sq += qv[i] * qv[i]; k_sq += kv[i] * kv[i]; }
                            double rq = 1.0 / sqrt(q_sq + 1e-6);
                            double rk = 1.0 / sqrt(k_sq + 1e-6);
                            for (int i = 0; i < D_g; i++) {
                                sq[i] = qv[i] * rq * inv_sqrt_d;
                                sk[i] = kv[i] * rk;
                            }
                            double raw_b = BA[r * (2 * H_g) + h] + bias_b;
                            double raw_a = BA[r * (2 * H_g) + H_g + h] + bias_a;
                            double beta  = 1.0 / (1.0 + exp(-raw_b));
                            double gamma = 1.0 / (1.0 + exp(-raw_a));
                            double *oh = O + r * inner + (size_t)h * D_g;
                            for (int j = 0; j < D_g; j++) {
                                double u = 0.0;
                                for (int i = 0; i < D_g; i++) u += S_mat[(size_t)i * D_g + j] * sk[i];
                                u *= gamma;
                                double delta = beta * (vv[j] - u);
                                double oval = 0.0;
                                for (int i = 0; i < D_g; i++) {
                                    double ns = gamma * S_mat[(size_t)i * D_g + j] + sk[i] * delta;
                                    S_mat[(size_t)i * D_g + j] = ns;
                                    oval += ns * sq[i];
                                }
                                oh[j] = oval;
                            }
                        }
                    }
                }
                for (int r = 0; r < rows; r++) {
                    const double *orow = O + (size_t)r * inner;
                    double *yr = out + (size_t)r * C;
                    for (int c = 0; c < C; c++) {
                        double acc = 0.0;
                        for (int k = 0; k < inner; k++) acc += orow[k] * W_out[(size_t)k * C + c];
                        yr[c] = acc;
                    }
                    if (p->lora_r > 0 && p->lora_slices >= 2) {
                        for (int j = 0; j < p->lora_r; j++) {
                            double acc = 0.0;
                            for (int k = 0; k < inner; k++) acc += orow[k] * p->lora_A[1][(size_t)k * p->lora_r + j];
                            xa[j] = acc;
                        }
                        for (int j = 0; j < p->lora_r; j++) {
                            double s_xaj = lscale * xa[j];
                            const double *b1j = p->lora_B[1] + (size_t)j * C;
                            for (int c = 0; c < C; c++) yr[c] += s_xaj * b1j[c];
                        }
                    }
                }
                free(BA); free(QKV); free(O); free(S_mat); free(sq); free(sk); free(xa);
                break;
            }
            case OP_FLATTEN: {
                memcpy(out, in0, (size_t)rows * C * sizeof(double));
                break;
            }
            case OP_POS_EMBED_2D: {
                int H = n->H, W = n->W, G = n->k > 0 ? n->k : 1, mode = n->pos2d_mode;
                if (mode == 2) {
                    int S_len = H * W;
                    for (int b = 0; b < B; b++) {
                        for (int s = 0; s < S_len; s++) {
                            size_t r = (size_t)b * S_len + s;
                            int pos = (s < G) ? s : (G - 1);
                            const double *xr = in0 + r * C;
                            const double *pw = p->W + (size_t)pos * C;
                            double *yr = out + r * C;
                            for (int c = 0; c < C; c++) yr[c] = xr[c] + pw[c];
                        }
                    }
                    break;
                }
                for (int b = 0; b < B; b++) {
                    for (int py = 0; py < H; py++) {
                        for (int px = 0; px < W; px++) {
                            size_t r = ((size_t)b * H + py) * W + px;
                            const double *xr = in0 + r * C;
                            double *yr = out + r * C;
                            if (H == G && W == G) {
                                const double *pw = p->W + (size_t)(py * G + px) * C;
                                for (int c = 0; c < C; c++) yr[c] = xr[c] + pw[c];
                            } else if (mode == 1) {
                                float fh = fminf((float)py / (float)H, 1.0f - 1e-6f) * (float)G;
                                float fw = fminf((float)px / (float)W, 1.0f - 1e-6f) * (float)G;
                                int gh = (int)floorf(fh); if (gh < 0) gh = 0; if (gh >= G) gh = G - 1;
                                int gw = (int)floorf(fw); if (gw < 0) gw = 0; if (gw >= G) gw = G - 1;
                                const double *pw = p->W + (size_t)(gh * G + gw) * C;
                                for (int c = 0; c < C; c++) yr[c] = xr[c] + pw[c];
                            } else {
                                float fy = (H > 1 && G > 1) ? ((float)py * (float)(G - 1) / (float)(H - 1)) : 0.0f;
                                float fx = (W > 1 && G > 1) ? ((float)px * (float)(G - 1) / (float)(W - 1)) : 0.0f;
                                int y0 = (int)floorf(fy); if (y0 < 0) y0 = 0; if (y0 >= G) y0 = G - 1;
                                int x0 = (int)floorf(fx); if (x0 < 0) x0 = 0; if (x0 >= G) x0 = G - 1;
                                int y1 = (y0 + 1 < G) ? (y0 + 1) : y0;
                                int x1 = (x0 + 1 < G) ? (x0 + 1) : x0;
                                double wy = (double)(fy - (float)y0), wx = (double)(fx - (float)x0);
                                double w00 = (1.0 - wy) * (1.0 - wx), w01 = (1.0 - wy) * wx;
                                double w10 = wy * (1.0 - wx),         w11 = wy * wx;
                                const double *p00 = p->W + (size_t)(y0 * G + x0) * C;
                                const double *p01 = p->W + (size_t)(y0 * G + x1) * C;
                                const double *p10 = p->W + (size_t)(y1 * G + x0) * C;
                                const double *p11 = p->W + (size_t)(y1 * G + x1) * C;
                                for (int c = 0; c < C; c++) {
                                    yr[c] = xr[c] + w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
                                }
                            }
                        }
                    }
                }
                break;
            }
            case OP_PIXEL_SHUFFLE: {
                const TkmNode *in_node = &g->nodes[n->in0];
                int H_in = in_node->H, W_in = in_node->W, C_in = in_node->C;
                int H_out = n->H, W_out = n->W, C_out = n->C;
                int r = n->k > 0 ? n->k : 1;
                for (int b = 0; b < B; b++) {
                    for (int oh = 0; oh < H_out; oh++) {
                        for (int ow = 0; ow < W_out; ow++) {
                            for (int oc = 0; oc < C_out; oc++) {
                                int tap = oc / C_in, ic = oc % C_in;
                                int kh = tap / r, kw = tap % r;
                                int ih = oh * r + kh, iw = ow * r + kw;
                                size_t in_idx  = (((size_t)b * H_in  + ih) * W_in  + iw) * C_in  + ic;
                                size_t out_idx = (((size_t)b * H_out + oh) * W_out + ow) * C_out + oc;
                                out[out_idx] = in0[in_idx];
                            }
                        }
                    }
                }
                break;
            }
            case OP_TIME_EMBED: {
                if (n->is_ext_cond) {
                    for (int b = 0; b < B; b++) {
                        for (int c = 0; c < C; c++) {
                            out[(size_t)b * C + c] = (ref->cond_vec && c < ref->cond_dim)
                                ? ref->cond_vec[(size_t)b * ref->cond_dim + c] : 0.0;
                        }
                    }
                } else {
                    int half_d = C / 2;
                    double max_p = (n->fval > 0.0f) ? (double)n->fval : 10000.0;
                    for (int b = 0; b < B; b++) {
                        double t = ref->timesteps ? ref->timesteps[b] : (double)((b + 1) * 100);
                        for (int k = 0; k < half_d; k++) {
                            double freq = exp(-log(fmax(max_p, 1.0)) * (double)k / (double)half_d);
                            double arg  = t * freq;
                            if (n->time_flip_sin_to_cos) {
                                out[(size_t)b * C + k]          = cos(arg);
                                out[(size_t)b * C + half_d + k] = sin(arg);
                            } else {
                                out[(size_t)b * C + k]          = sin(arg);
                                out[(size_t)b * C + half_d + k] = cos(arg);
                            }
                        }
                    }
                }
                break;
            }
            case OP_GROUPNORM: {
                int G = (n->norm_groups > 0) ? n->norm_groups : 32;
                int S = n->H * n->W;
                int K = C / G;
                int M = S * K;
                double eps = (n->fval > 0.0f) ? (double)n->fval : 1e-5;
                for (int b = 0; b < B; b++) {
                    for (int grp = 0; grp < G; grp++) {
                        int c_base = grp * K;
                        double sum_x = 0.0;
                        for (int s = 0; s < S; s++) {
                            for (int k = 0; k < K; k++) {
                                sum_x += in0[((size_t)b * S + s) * C + c_base + k];
                            }
                        }
                        double mean = sum_x / (double)M;
                        double sum_sq = 0.0;
                        for (int s = 0; s < S; s++) {
                            for (int k = 0; k < K; k++) {
                                double d = in0[((size_t)b * S + s) * C + c_base + k] - mean;
                                sum_sq += d * d;
                            }
                        }
                        double rstd = 1.0 / sqrt(sum_sq / (double)M + eps);
                        for (int s = 0; s < S; s++) {
                            for (int k = 0; k < K; k++) {
                                int c = c_base + k;
                                size_t off = ((size_t)b * S + s) * C + c;
                                double xh = (in0[off] - mean) * rstd;
                                double gm = p->w_vec ? p->w_vec[c] : 1.0;
                                double bt = p->beta  ? p->beta[c]  : 0.0;
                                out[off] = gm * xh + bt;
                            }
                        }
                    }
                }
                break;
            }
            case OP_ADALN: {
                const double *mod = ref->acts[n->in1];
                int S = n->H * n->W;
                double eps = (n->fval > 0.0f) ? (double)n->fval : 1e-6;
                for (int r = 0; r < rows; r++) {
                    int b = r / S;
                    const double *xr   = in0 + (size_t)r * C;
                    const double *modb = mod + (size_t)b * (2 * C);
                    double *yr         = out + (size_t)r * C;
                    double mean = 0.0;
                    if (!n->adaln_rms) {
                        for (int c = 0; c < C; c++) mean += xr[c];
                        mean /= (double)C;
                    }
                    double sq = 0.0;
                    for (int c = 0; c < C; c++) {
                        double d = xr[c] - mean;
                        sq += d * d;
                    }
                    double rstd = 1.0 / sqrt(sq / (double)C + eps);
                    for (int c = 0; c < C; c++) {
                        double xh    = (xr[c] - mean) * rstd;
                        double shift = modb[c];
                        double scale = modb[C + c];
                        yr[c] = (1.0 + scale) * xh + shift;
                    }
                }
                break;
            }
            case OP_PIXEL_UNSHUFFLE: {
                const TkmNode *in_node = &g->nodes[n->in0];
                int H_in = in_node->H, W_in = in_node->W, C_in = in_node->C;
                int H_out = n->H, W_out = n->W, C_out = n->C;
                int r = n->k > 0 ? n->k : 1;
                for (int b = 0; b < B; b++) {
                    for (int oh = 0; oh < H_out; oh++) {
                        for (int ow = 0; ow < W_out; ow++) {
                            for (int oc = 0; oc < C_out; oc++) {
                                int ih = oh / r, kh = oh % r;
                                int iw = ow / r, kw = ow % r;
                                int ic = (kh * r + kw) * C_out + oc;
                                size_t in_idx  = (((size_t)b * H_in  + ih) * W_in  + iw) * C_in  + ic;
                                size_t out_idx = (((size_t)b * H_out + oh) * W_out + ow) * C_out + oc;
                                out[out_idx] = in0[in_idx];
                            }
                        }
                    }
                }
                break;
            }
            case OP_UPSAMPLE2D: {
                const TkmNode *in_node = &g->nodes[n->in0];
                int H_in = in_node->H, W_in = in_node->W;
                int H_out = n->H, W_out = n->W;
                int r = n->k > 0 ? n->k : 2;
                for (int b = 0; b < B; b++) {
                    for (int oh = 0; oh < H_out; oh++) {
                        for (int ow = 0; ow < W_out; ow++) {
                            if (n->upsample_mode == 1) {
                                double fy = fmin(fmax(((double)oh + 0.5) / (double)r - 0.5, 0.0), (double)(H_in - 1));
                                double fx = fmin(fmax(((double)ow + 0.5) / (double)r - 0.5, 0.0), (double)(W_in - 1));
                                int y0 = (int)floor(fy), y1 = (y0 + 1 < H_in) ? (y0 + 1) : (H_in - 1);
                                int x0 = (int)floor(fx), x1 = (x0 + 1 < W_in) ? (x0 + 1) : (W_in - 1);
                                double ay = fy - (double)y0, ax = fx - (double)x0;
                                for (int c = 0; c < C; c++) {
                                    double v00 = in0[(((size_t)b * H_in + y0) * W_in + x0) * C + c];
                                    double v01 = in0[(((size_t)b * H_in + y0) * W_in + x1) * C + c];
                                    double v10 = in0[(((size_t)b * H_in + y1) * W_in + x0) * C + c];
                                    double v11 = in0[(((size_t)b * H_in + y1) * W_in + x1) * C + c];
                                    double top = v00 + ax * (v01 - v00);
                                    double bot = v10 + ax * (v11 - v10);
                                    out[(((size_t)b * H_out + oh) * W_out + ow) * C + c] = top + ay * (bot - top);
                                }
                            } else {
                                int ih = oh / r, iw = ow / r;
                                for (int c = 0; c < C; c++) {
                                    out[(((size_t)b * H_out + oh) * W_out + ow) * C + c] =
                                        in0[(((size_t)b * H_in + ih) * W_in + iw) * C + c];
                                }
                            }
                        }
                    }
                }
                break;
            }
            case OP_CONCAT: {
                const TkmNode *n0 = &g->nodes[n->in0], *n1 = &g->nodes[n->in1];
                const double *in1 = ref->acts[n->in1];
                for (int r = 0; r < rows; r++) {
                    memcpy(out + (size_t)r * C,         in0 + (size_t)r * n0->C, (size_t)n0->C * sizeof(double));
                    memcpy(out + (size_t)r * C + n0->C, in1 + (size_t)r * n1->C, (size_t)n1->C * sizeof(double));
                }
                break;
            }
            case OP_MUL: {
                if (n->in1 < 0 && g->nodes[n->in0].op == OP_FC_TWIN_FUSED) {
                    /* Twin-Branch Fused Epilogue */
                    size_t elems = (size_t)rows * C;
                    double *vl = (double*)malloc(elems * sizeof(double));
                    double *vr = (double*)malloc(elems * sizeof(double));
                    double *tmp = (double*)malloc(elems * sizeof(double));
                    for (int r = 0; r < rows; r++) {
                        memcpy(vl + (size_t)r * C, in0 + (size_t)r * (2 * C),           C * sizeof(double));
                        memcpy(vr + (size_t)r * C, in0 + (size_t)r * (2 * C) + C,       C * sizeof(double));
                    }
                    for (int m = 0; m < n->left_len; m++) {
                        int lnid = n->left_nodes[m];
                        memcpy(ref->acts[lnid], vl, elems * sizeof(double)); /* store pre-act in acts[lnid] */
                        cpu_exec_fluid_or_norm_fwd(ref, lnid, vl, tmp, is_eval);
                        memcpy(vl, tmp, elems * sizeof(double));
                    }
                    for (int m = 0; m < n->right_len; m++) {
                        int rnid = n->right_nodes[m];
                        memcpy(ref->acts[rnid], vr, elems * sizeof(double)); /* store pre-act in acts[rnid] */
                        cpu_exec_fluid_or_norm_fwd(ref, rnid, vr, tmp, is_eval);
                        memcpy(vr, tmp, elems * sizeof(double));
                    }
                    for (size_t e = 0; e < elems; e++) out[e] = vl[e] * vr[e];
                    free(vl); free(vr); free(tmp);
                } else {
                    cpu_exec_fluid_or_norm_fwd(ref, i, in0, out, is_eval);
                }
                break;
            }
            case OP_GQA_ATTN: {
                int Seq = n->H * n->W;
                int Q_H = n->q_heads, KV_H = n->kv_heads, hd = n->head_dim;
                int group_g = Q_H / KV_H;
                double scale = 1.0 / sqrt((double)hd);
                double cap = (double)n->attn_softcap;
                int win = n->sliding_window;
                int win2d = n->window_2d;
                int grid_w = n->W;
                int fused_qkv = (n->in1 < 0);
                int qkv_stride = (Q_H + 2 * KV_H) * hd;
                int q_stride = Q_H * hd, kv_stride = KV_H * hd;
                const double *K_base = fused_qkv ? in0 : ref->acts[n->in1];
                const double *V_base = fused_qkv ? in0 : ref->acts[n->in2];

                double *scores = (double*)malloc((size_t)Seq * sizeof(double));
                int    *masked = (int*)malloc((size_t)Seq * sizeof(int));
                for (int b = 0; b < B; b++) {
                    for (int qh = 0; qh < Q_H; qh++) {
                        int kvh = qh / group_g;
                        for (int qi = 0; qi < Seq; qi++) {
                            const double *q_vec = fused_qkv
                                ? (in0 + ((size_t)b * Seq + qi) * qkv_stride + qh * hd)
                                : (in0 + ((size_t)b * Seq + qi) * q_stride   + qh * hd);
                            double mx = -1e300;
                            for (int kj = 0; kj < Seq; kj++) {
                                int win_m = (win > 0) ? (n->causal ? ((qi - kj) >= win) : (abs(qi - kj) >= win)) : 0;
                                int win2d_m = (win2d > 0 && grid_w > 0)
                                    ? (((qi / grid_w) / win2d != (kj / grid_w) / win2d) ||
                                       ((qi % grid_w) / win2d != (kj % grid_w) / win2d))
                                    : 0;
                                masked[kj] = (n->causal && kj > qi) || win_m || win2d_m;
                                if (masked[kj]) {
                                    scores[kj] = -1e300;
                                    continue;
                                }
                                const double *k_vec = fused_qkv
                                    ? (K_base + ((size_t)b * Seq + kj) * qkv_stride + (Q_H + kvh) * hd)
                                    : (K_base + ((size_t)b * Seq + kj) * kv_stride  + kvh * hd);
                                double dot = 0.0;
                                for (int d = 0; d < hd; d++) dot += q_vec[d] * k_vec[d];
                                double s = dot * scale;
                                if (cap > 0.0) s = tanh(s / cap) * cap;
                                scores[kj] = s;
                                if (s > mx) mx = s;
                            }
                            double sum = 0.0;
                            for (int kj = 0; kj < Seq; kj++) {
                                if (masked[kj]) scores[kj] = 0.0;
                                else {
                                    scores[kj] = exp(scores[kj] - mx);
                                    sum += scores[kj];
                                }
                            }
                            double *o_vec = out + ((size_t)b * Seq + qi) * q_stride + qh * hd;
                            for (int d = 0; d < hd; d++) o_vec[d] = 0.0;
                            for (int kj = 0; kj < Seq; kj++) {
                                double p_ij = (sum > 0.0) ? (scores[kj] / sum) : 0.0;
                                const double *v_vec = fused_qkv
                                    ? (V_base + ((size_t)b * Seq + kj) * qkv_stride + (Q_H + KV_H + kvh) * hd)
                                    : (V_base + ((size_t)b * Seq + kj) * kv_stride  + kvh * hd);
                                for (int d = 0; d < hd; d++) o_vec[d] += p_ij * v_vec[d];
                            }
                        }
                    }
                }
                free(masked);
                free(scores);
                break;
            }
            case OP_SOFTMAX: {
                for (int r = 0; r < rows; r++) {
                    const double *zr = in0 + (size_t)r * C;
                    double *pr = out + (size_t)r * C;
                    double mx = zr[0];
                    for (int c = 1; c < C; c++) if (zr[c] > mx) mx = zr[c];
                    double sum = 0.0;
                    for (int c = 0; c < C; c++) { pr[c] = exp(zr[c] - mx); sum += pr[c]; }
                    for (int c = 0; c < C; c++) pr[c] /= sum;
                }
                break;
            }
            case OP_SOFTMAX_CE:
            case OP_SOFTMAX_FOCAL:
            case OP_SOFTMAX_MSE: {
                int in_cols = g->nodes[n->in0].C;
                int loss_rows = B * g->nodes[n->in0].H * g->nodes[n->in0].W;
                int valid_rows = 0;
                for (int r = 0; r < loss_rows; r++) {
                    int lbl = labels ? (int)labels[r] : 0;
                    if (lbl >= 0 && lbl < in_cols) valid_rows++;
                }
                if (valid_rows <= 0) valid_rows = 1;
                double inv_rows = 1.0 / (double)valid_rows;
                double gamma = (double)n->fval;
                total_loss = 0.0;
                for (int r = 0; r < loss_rows; r++) {
                    int lbl = labels ? (int)labels[r] : 0;
                    if (lbl < 0 || lbl >= in_cols) continue;
                    const double *zr = in0 + (size_t)r * in_cols;
                    double mx = zr[0];
                    for (int c = 1; c < in_cols; c++) if (zr[c] > mx) mx = zr[c];
                    double sum = 0.0;
                    for (int c = 0; c < in_cols; c++) sum += exp(zr[c] - mx);
                    if (n->op == OP_SOFTMAX_CE) {
                        double log_py = (zr[lbl] - mx) - log(sum);
                        total_loss += -log_py * inv_rows;
                    } else if (n->op == OP_SOFTMAX_FOCAL) {
                        double log_py = (zr[lbl] - mx) - log(sum);
                        double py = exp(log_py);
                        double fw = pow(fmax(1.0 - py, 0.0), gamma);
                        total_loss += -fw * log_py * inv_rows;
                    } else {
                        for (int c = 0; c < in_cols; c++) {
                            double pc = exp((zr[c] - mx) - log(sum));
                            double diff = pc - (c == lbl ? 1.0 : 0.0);
                            total_loss += (diff * diff / (double)in_cols) * inv_rows;
                        }
                    }
                }
                break;
            }
            case OP_MSE_LOSS: {
                int in_cols = g->nodes[n->in0].C;
                size_t tot = (size_t)B * (size_t)g->nodes[n->in0].H * (size_t)g->nodes[n->in0].W * (size_t)in_cols;
                total_loss = 0.0;
                if (tot > 0) {
                    for (size_t idx = 0; idx < tot; idx++) {
                        double tgt = (ref->mse_target && idx < ref->mse_target_elems) ? ref->mse_target[idx] : 0.0;
                        double d   = in0[idx] - tgt;
                        total_loss += d * d;
                    }
                    total_loss /= (double)tot;
                }
                break;
            }
            default:
                cpu_exec_fluid_or_norm_fwd(ref, i, in0, out, is_eval);
                break;
        }
    }
    return total_loss;
}

static double tkm_cpu_ref_forward_impl(TkmCpuRef *ref, const double *input, const uint8_t *labels, int is_eval);

double tkm_cpu_ref_forward(TkmCpuRef *ref, const double *input, const uint8_t *labels, int is_eval) {
    double start = tkm_audit_start_stage();
    double loss = tkm_cpu_ref_forward_impl(ref, input, labels, is_eval);
    tkm_audit_elapsed(STAGE_CPU_REF, start);
    return loss;
}

static double tkm_cpu_ref_forward_impl(TkmCpuRef *ref, const double *input, const uint8_t *labels, int is_eval) {
    int32_t *lbl32 = NULL;
    if (labels) {
        const TkmGraph *g = ref->graph;
        size_t cap = (size_t)g->batch_size * g->nodes[0].H * g->nodes[0].W;
        for (int i = 1; i < g->num_nodes; i++) {
            if (!g->nodes[i].dead && (g->nodes[i].op == OP_SOFTMAX_CE || g->nodes[i].op == OP_SOFTMAX_FOCAL || g->nodes[i].op == OP_SOFTMAX_MSE)) {
                size_t lc = (size_t)g->batch_size * g->nodes[g->nodes[i].in0].H * g->nodes[g->nodes[i].in0].W;
                if (lc > cap) cap = lc;
            }
        }
        lbl32 = (int32_t*)malloc(cap * sizeof(int32_t));
        for (size_t k = 0; k < cap; k++) lbl32[k] = (int32_t)labels[k];
    }
    double res = tkm_cpu_ref_forward_i32(ref, input, lbl32, is_eval);
    free(lbl32);
    return res;
}

void tkm_cpu_ref_backward_i32(TkmCpuRef *ref, const int32_t *labels, const double *ext_dout) {
    const TkmGraph *g = ref->graph;
    int B = g->batch_size;
    tkm_cpu_ref_zero_grads(ref);

    /* Seed output gradient if graph does not end in a loss sink */
    int last_live = -1;
    for (int i = g->num_nodes - 1; i >= 0; i--) {
        if (!g->nodes[i].dead) { last_live = i; break; }
    }
    if (last_live >= 0 && ext_dout &&
        g->nodes[last_live].op != OP_SOFTMAX_CE &&
        g->nodes[last_live].op != OP_SOFTMAX_FOCAL &&
        g->nodes[last_live].op != OP_SOFTMAX_MSE &&
        g->nodes[last_live].op != OP_MSE_LOSS) {
        size_t out_elems = (size_t)B * g->nodes[last_live].H * g->nodes[last_live].W * g->nodes[last_live].C;
        memcpy(ref->grads[last_live], ext_dout, out_elems * sizeof(double));
    }

    for (int i = g->num_nodes - 1; i >= 1; i--) {
        const TkmNode *n = &g->nodes[i];
        if (n->dead) continue;
        TkmCpuNodeParams *p = &ref->params[i];
        const double *in0  = (n->in0 >= 0) ? ref->acts[n->in0]  : NULL;
        const double *out  = ref->acts[i];
        const double *dout = ref->grads[i];
        double       *din0 = (n->in0 >= 0) ? ref->grads[n->in0] : NULL;
        int rows = B * n->H * n->W;
        int C = n->C;

        if (n->cat == CAT_COORD) {
            if (n->in0 != 0) {
                for (size_t e = 0; e < (size_t)rows * C; e++) din0[e] += dout[e];
            }
            continue;
        }

        switch (n->op) {
            case OP_SOFTMAX_CE:
            case OP_SOFTMAX_FOCAL:
            case OP_SOFTMAX_MSE: {
                int cols = g->nodes[n->in0].C;
                int lrows = B * g->nodes[n->in0].H * g->nodes[n->in0].W;
                int valid_rows = 0;
                for (int r = 0; r < lrows; r++) {
                    int lbl = labels ? (int)labels[r] : 0;
                    if (lbl >= 0 && lbl < cols) valid_rows++;
                }
                if (valid_rows <= 0) valid_rows = 1;
                double inv_rows = 1.0 / (double)valid_rows;
                double gamma = (double)n->fval;
                for (int r = 0; r < lrows; r++) {
                    int lbl = labels ? (int)labels[r] : 0;
                    if (lbl < 0 || lbl >= cols) continue;
                    const double *zr = in0 + (size_t)r * cols;
                    double *dz = din0 + (size_t)r * cols;
                    double mx = zr[0];
                    for (int c = 1; c < cols; c++) if (zr[c] > mx) mx = zr[c];
                    double sum = 0.0;
                    for (int c = 0; c < cols; c++) sum += exp(zr[c] - mx);
                    double py = exp((zr[lbl] - mx) - log(sum));

                    double focal_scale = 1.0;
                    if (n->op == OP_SOFTMAX_FOCAL) {
                        double one_minus_py = fmax(1.0 - py, 0.0);
                        /* Match tkm_focal_scale: p log(p) tends to zero as p -> 0. */
                        if (gamma == 0.0 || py == 0.0) {
                            focal_scale = 1.0;
                        } else if (one_minus_py == 0.0) {
                            focal_scale = 0.0;
                        } else {
                            double log_py = (zr[lbl] - mx) - log(sum);
                            focal_scale = pow(one_minus_py, gamma)
                                        - gamma * py * pow(one_minus_py, gamma - 1.0) * log_py;
                        }
                    }

                    double brier_dot = 0.0;
                    if (n->op == OP_SOFTMAX_MSE) {
                        for (int c = 0; c < cols; c++) {
                            double pc = exp((zr[c] - mx) - log(sum));
                            brier_dot += pc * (pc - (c == lbl ? 1.0 : 0.0));
                        }
                    }

                    for (int c = 0; c < cols; c++) {
                        double pc = exp((zr[c] - mx) - log(sum));
                        double tgt = (c == lbl) ? 1.0 : 0.0;
                        double g_c = 0.0;
                        if (n->op == OP_SOFTMAX_CE) {
                            g_c = pc - tgt;
                        } else if (n->op == OP_SOFTMAX_FOCAL) {
                            g_c = focal_scale * (pc - tgt);
                        } else {
                            g_c = (2.0 / (double)cols) * pc * ((pc - tgt) - brier_dot);
                        }
                        dz[c] += g_c * inv_rows;
                    }
                }
                break;
            }
            case OP_SOFTMAX: {
                for (int r = 0; r < rows; r++) {
                    const double *pr = out  + (size_t)r * C;
                    const double *dp = dout + (size_t)r * C;
                    double       *dz = din0 + (size_t)r * C;
                    double dot = 0.0;
                    for (int c = 0; c < C; c++) dot += pr[c] * dp[c];
                    for (int c = 0; c < C; c++) dz[c] += pr[c] * (dp[c] - dot);
                }
                break;
            }
            case OP_EMBEDDING: {
                int V = n->vocab_size;
                for (int r = 0; r < rows; r++) {
                    int tok = (int)llround(in0[r]);
                    if (tok < 0) tok = 0;
                    if (tok >= V) tok = V - 1;
                    double *dw_tok = p->dW + (size_t)tok * C;
                    const double *dy = dout + (size_t)r * C;
                    for (int c = 0; c < C; c++) dw_tok[c] += dy[c];
                }
                break;
            }
            case OP_MOE_FFN: {
                int E = n->moe_experts, K_top = n->moe_top_k, D = n->moe_interm;
                const double *W_router  = p->W;
                const double *W_gu      = W_router + (size_t)C * (size_t)E;
                const double *W_down    = W_gu + (size_t)E * (size_t)C * (size_t)(2 * D);
                double       *dW_router = p->dW;
                double       *dW_gu     = dW_router + (size_t)C * (size_t)E;
                double       *dW_down   = dW_gu + (size_t)E * (size_t)C * (size_t)(2 * D);

                double  *probs  = (double*)malloc((size_t)E * sizeof(double));
                double  *probs0 = (double*)malloc((size_t)E * sizeof(double));
                int32_t *tk_idx = (int32_t*)malloc((size_t)K_top * sizeof(int32_t));
                double  *tk_w   = (double*)malloc((size_t)K_top * sizeof(double));
                double  *dw_tok = (double*)malloc((size_t)K_top * sizeof(double));
                double  *dp_loc = (double*)malloc((size_t)K_top * sizeof(double));
                double  *u_buf  = (double*)malloc((size_t)K_top * (size_t)D * sizeof(double));
                double  *v_buf  = (double*)malloc((size_t)K_top * (size_t)D * sizeof(double));
                double  *h_buf  = (double*)malloc((size_t)K_top * (size_t)D * sizeof(double));
                double  *ye_buf = (double*)malloc((size_t)K_top * (size_t)C * sizeof(double));

                for (int r = 0; r < rows; r++) {
                    const double *xr = in0  + (size_t)r * (size_t)C;
                    const double *dy = dout + (size_t)r * (size_t)C;
                    double       *dx = din0 + (size_t)r * (size_t)C;

                    double mx = -1e300;
                    for (int e = 0; e < E; e++) {
                        double acc = 0.0;
                        for (int k = 0; k < C; k++) acc += xr[k] * W_router[(size_t)k * (size_t)E + (size_t)e];
                        probs[e] = acc;
                        if (acc > mx) mx = acc;
                    }
                    double lsum = 0.0;
                    for (int e = 0; e < E; e++) { probs[e] = exp(probs[e] - mx); lsum += probs[e]; }
                    for (int e = 0; e < E; e++) {
                        probs[e]  = (lsum > 0.0) ? (probs[e] / lsum) : 0.0;
                        probs0[e] = probs[e];
                    }
                    double sum_w = 0.0;
                    for (int m = 0; m < K_top; m++) {
                        double bm = -1.0;
                        int be = E;
                        for (int e = 0; e < E; e++) {
                            if (probs[e] > bm || (probs[e] == bm && e < be)) { bm = probs[e]; be = e; }
                        }
                        probs[be] = -2.0;
                        tk_idx[m] = be;
                        tk_w[m]   = bm;
                        sum_w    += bm;
                    }
                    if (n->moe_norm_topk && sum_w > 0.0) {
                        for (int m = 0; m < K_top; m++) tk_w[m] /= sum_w;
                    }

                    for (int m = 0; m < K_top; m++) {
                        int e = tk_idx[m];
                        const double *we = W_gu + (size_t)e * (size_t)(2 * C * D);
                        const double *wd = W_down + (size_t)e * (size_t)(D * C);
                        for (int d = 0; d < D; d++) {
                            double u = 0.0, v = 0.0;
                            for (int k = 0; k < C; k++) {
                                u += xr[k] * we[(size_t)k * (size_t)(2 * D) + (size_t)d];
                                v += xr[k] * we[(size_t)k * (size_t)(2 * D) + (size_t)(D + d)];
                            }
                            if (p->lora_r > 0 && p->lora_slices >= 2) {
                                double lscale = p->lora_alpha / (double)p->lora_r;
                                int N0 = E * 2 * D;
                                int col_u = e * 2 * D + d;
                                int col_v = col_u + D;
                                for (int j = 0; j < p->lora_r; j++) {
                                    double xaj = 0.0;
                                    for (int k = 0; k < C; k++) xaj += xr[k] * p->lora_A[0][(size_t)k * (size_t)p->lora_r + (size_t)j];
                                    u += lscale * xaj * p->lora_B[0][(size_t)j * (size_t)N0 + (size_t)col_u];
                                    v += lscale * xaj * p->lora_B[0][(size_t)j * (size_t)N0 + (size_t)col_v];
                                }
                            }
                            double sig = 1.0 / (1.0 + exp(-u));
                            u_buf[(size_t)m * D + d] = u;
                            v_buf[(size_t)m * D + d] = v;
                            h_buf[(size_t)m * D + d] = (u * sig) * v;
                        }
                        double dwt = 0.0;
                        for (int c = 0; c < C; c++) {
                            double ye = 0.0;
                            for (int d = 0; d < D; d++) ye += h_buf[(size_t)m * D + d] * wd[(size_t)d * (size_t)C + (size_t)c];
                            if (p->lora_r > 0 && p->lora_slices >= 2) {
                                double lscale = p->lora_alpha / (double)p->lora_r;
                                const double *a1e = p->lora_A[1] + (size_t)(e * D) * (size_t)p->lora_r;
                                for (int j = 0; j < p->lora_r; j++) {
                                    double ha_j = 0.0;
                                    for (int d = 0; d < D; d++) ha_j += h_buf[(size_t)m * D + d] * a1e[(size_t)d * (size_t)p->lora_r + (size_t)j];
                                    ye += lscale * ha_j * p->lora_B[1][(size_t)j * (size_t)C + (size_t)c];
                                }
                            }
                            ye_buf[(size_t)m * C + c] = ye;
                            dwt += dy[c] * ye;
                        }
                        dw_tok[m] = dwt;
                    }

                    double dot_p = 0.0;
                    if (n->moe_norm_topk) {
                        double d_w = 0.0;
                        for (int m = 0; m < K_top; m++) d_w += tk_w[m] * dw_tok[m];
                        double inv_sw = (sum_w > 0.0) ? (1.0 / sum_w) : 0.0;
                        for (int m = 0; m < K_top; m++) {
                            dp_loc[m] = (dw_tok[m] - d_w) * inv_sw;
                            dot_p += probs0[tk_idx[m]] * dp_loc[m];
                        }
                    } else {
                        for (int m = 0; m < K_top; m++) {
                            dp_loc[m] = dw_tok[m];
                            dot_p += probs0[tk_idx[m]] * dp_loc[m];
                        }
                    }

                    for (int e = 0; e < E; e++) {
                        double dp_e = 0.0;
                        for (int m = 0; m < K_top; m++) {
                            if (tk_idx[m] == e) { dp_e = dp_loc[m]; break; }
                        }
                        double dg = probs0[e] * (dp_e - dot_p);
                        for (int k = 0; k < C; k++) {
                            dx[k] += dg * W_router[(size_t)k * (size_t)E + (size_t)e];
                            if (dW_router) dW_router[(size_t)k * (size_t)E + (size_t)e] += xr[k] * dg;
                        }
                    }

                    for (int m = 0; m < K_top; m++) {
                        int e = tk_idx[m];
                        double wm = tk_w[m];
                        const double *we = W_gu + (size_t)e * (size_t)(2 * C * D);
                        const double *wd = W_down + (size_t)e * (size_t)(D * C);
                        double *dwe = dW_gu ? (dW_gu + (size_t)e * (size_t)(2 * C * D)) : NULL;
                        double *dwd = dW_down ? (dW_down + (size_t)e * (size_t)(D * C)) : NULL;

                        for (int d = 0; d < D; d++) {
                            double acc_dh = 0.0;
                            double hd_val = h_buf[(size_t)m * D + d];
                            for (int c = 0; c < C; c++) {
                                acc_dh += dy[c] * wd[(size_t)d * (size_t)C + (size_t)c];
                                if (dwd) dwd[(size_t)d * (size_t)C + (size_t)c] += wm * hd_val * dy[c];
                            }
                            if (p->lora_r > 0 && p->lora_slices >= 2) {
                                double lscale = p->lora_alpha / (double)p->lora_r;
                                const double *a1d = p->lora_A[1] + (size_t)(e * D + d) * (size_t)p->lora_r;
                                double *da1d      = p->lora_dA[1] + (size_t)(e * D + d) * (size_t)p->lora_r;
                                for (int j = 0; j < p->lora_r; j++) {
                                    double dha_j = 0.0;
                                    const double *b1j = p->lora_B[1] + (size_t)j * (size_t)C;
                                    for (int c = 0; c < C; c++) dha_j += lscale * dy[c] * b1j[c];
                                    acc_dh  += dha_j * a1d[j];
                                    da1d[j] += wm * hd_val * dha_j;
                                }
                            }
                            double dh = wm * acc_dh;
                            double u = u_buf[(size_t)m * D + d];
                            double v = v_buf[(size_t)m * D + d];
                            double sig = 1.0 / (1.0 + exp(-u));
                            double silu_u = u * sig;
                            double dsilu_u = sig * (1.0 + u * (1.0 - sig));
                            double du = dh * v * dsilu_u;
                            double dv = dh * silu_u;
                            for (int k = 0; k < C; k++) {
                                dx[k] += du * we[(size_t)k * (size_t)(2 * D) + (size_t)d]
                                       + dv * we[(size_t)k * (size_t)(2 * D) + (size_t)(D + d)];
                                if (dwe) {
                                    dwe[(size_t)k * (size_t)(2 * D) + (size_t)d]       += xr[k] * du;
                                    dwe[(size_t)k * (size_t)(2 * D) + (size_t)(D + d)] += xr[k] * dv;
                                }
                            }
                            if (p->lora_r > 0 && p->lora_slices >= 2) {
                                double lscale = p->lora_alpha / (double)p->lora_r;
                                int N0 = E * 2 * D;
                                int col_u = e * 2 * D + d;
                                int col_v = col_u + D;
                                for (int j = 0; j < p->lora_r; j++) {
                                    double xaj = 0.0;
                                    for (int k = 0; k < C; k++) xaj += xr[k] * p->lora_A[0][(size_t)k * (size_t)p->lora_r + (size_t)j];
                                    p->lora_dB[0][(size_t)j * (size_t)N0 + (size_t)col_u] += lscale * xaj * du;
                                    p->lora_dB[0][(size_t)j * (size_t)N0 + (size_t)col_v] += lscale * xaj * dv;
                                    double dxa_j = lscale * (du * p->lora_B[0][(size_t)j * (size_t)N0 + (size_t)col_u] +
                                                             dv * p->lora_B[0][(size_t)j * (size_t)N0 + (size_t)col_v]);
                                    for (int k = 0; k < C; k++) {
                                        p->lora_dA[0][(size_t)k * (size_t)p->lora_r + (size_t)j] += xr[k] * dxa_j;
                                        dx[k] += dxa_j * p->lora_A[0][(size_t)k * (size_t)p->lora_r + (size_t)j];
                                    }
                                }
                            }
                        }
                        if (p->lora_r > 0 && p->lora_slices >= 2) {
                            double lscale = p->lora_alpha / (double)p->lora_r;
                            const double *a1e = p->lora_A[1] + (size_t)(e * D) * (size_t)p->lora_r;
                            for (int j = 0; j < p->lora_r; j++) {
                                double ha_j = 0.0;
                                for (int d = 0; d < D; d++) ha_j += h_buf[(size_t)m * D + d] * a1e[(size_t)d * (size_t)p->lora_r + (size_t)j];
                                double s_ha = lscale * wm * ha_j;
                                for (int c = 0; c < C; c++) {
                                    p->lora_dB[1][(size_t)j * (size_t)C + (size_t)c] += s_ha * dy[c];
                                }
                            }
                        }
                    }

                    int S = n->moe_shared_interm;
                    if (S > 0) {
                        int has_sg = n->moe_shared_gate ? 1 : 0;
                        const double *W_sh_gu  = W_down + (size_t)E * (size_t)D * (size_t)C;
                        const double *W_sh_dn  = W_sh_gu + (size_t)C * (size_t)(2 * S);
                        const double *W_sh_gt  = W_sh_dn + (size_t)S * (size_t)C;
                        double       *dW_sh_gu = dW_down ? (dW_down + (size_t)E * (size_t)D * (size_t)C) : NULL;
                        double       *dW_sh_dn = dW_sh_gu ? (dW_sh_gu + (size_t)C * (size_t)(2 * S)) : NULL;
                        double       *dW_sh_gt = dW_sh_dn ? (dW_sh_dn + (size_t)S * (size_t)C) : NULL;
                        double *sh_u = (double*)malloc((size_t)S * sizeof(double));
                        double *sh_v = (double*)malloc((size_t)S * sizeof(double));
                        double *sh_h = (double*)malloc((size_t)S * sizeof(double));
                        for (int d = 0; d < S; d++) {
                            double u = 0.0, v = 0.0;
                            for (int k = 0; k < C; k++) {
                                u += xr[k] * W_sh_gu[(size_t)k * (size_t)(2 * S) + (size_t)d];
                                v += xr[k] * W_sh_gu[(size_t)k * (size_t)(2 * S) + (size_t)(S + d)];
                            }
                            double sig = 1.0 / (1.0 + exp(-u));
                            sh_u[d] = u; sh_v[d] = v; sh_h[d] = (u * sig) * v;
                        }
                        double gprob = 1.0;
                        if (has_sg) {
                            double gdot = 0.0;
                            for (int k = 0; k < C; k++) gdot += xr[k] * W_sh_gt[k];
                            gprob = 1.0 / (1.0 + exp(-gdot));
                            double dys_dot = 0.0;
                            for (int c = 0; c < C; c++) {
                                double ys = 0.0;
                                for (int d = 0; d < S; d++) ys += sh_h[d] * W_sh_dn[(size_t)d * (size_t)C + (size_t)c];
                                dys_dot += dy[c] * ys;
                            }
                            double dg_sh = dys_dot * gprob * (1.0 - gprob);
                            for (int k = 0; k < C; k++) {
                                dx[k] += dg_sh * W_sh_gt[k];
                                if (dW_sh_gt) dW_sh_gt[k] += xr[k] * dg_sh;
                            }
                        }
                        for (int d = 0; d < S; d++) {
                            double acc_dh = 0.0;
                            for (int c = 0; c < C; c++) {
                                double dy_s = gprob * dy[c];
                                acc_dh += dy_s * W_sh_dn[(size_t)d * (size_t)C + (size_t)c];
                                if (dW_sh_dn) dW_sh_dn[(size_t)d * (size_t)C + (size_t)c] += sh_h[d] * dy_s;
                            }
                            double u = sh_u[d], v = sh_v[d];
                            double sig = 1.0 / (1.0 + exp(-u));
                            double silu_u = u * sig;
                            double dsilu_u = sig * (1.0 + u * (1.0 - sig));
                            double du = acc_dh * v * dsilu_u;
                            double dv = acc_dh * silu_u;
                            for (int k = 0; k < C; k++) {
                                dx[k] += du * W_sh_gu[(size_t)k * (size_t)(2 * S) + (size_t)d]
                                       + dv * W_sh_gu[(size_t)k * (size_t)(2 * S) + (size_t)(S + d)];
                                if (dW_sh_gu) {
                                    dW_sh_gu[(size_t)k * (size_t)(2 * S) + (size_t)d]       += xr[k] * du;
                                    dW_sh_gu[(size_t)k * (size_t)(2 * S) + (size_t)(S + d)] += xr[k] * dv;
                                }
                            }
                        }
                        free(sh_u); free(sh_v); free(sh_h);
                    }
                }
                free(probs); free(probs0); free(tk_idx); free(tk_w);
                free(dw_tok); free(dp_loc); free(u_buf); free(v_buf);
                free(h_buf); free(ye_buf);
                break;
            }
            case OP_FC:
            case OP_FC_TWIN_FUSED:
            case OP_FC_QKV_FUSED: {
                int K = p->in_dim, N_out = p->out_dim;
                double *dz_tmp = NULL;
                const double *eff_dout = dout;
                if (n->op == OP_FC && n->cublaslt_epilogue != TKM_EPILOGUE_NONE) {
                    size_t tot = (size_t)rows * (size_t)N_out;
                    if (n->cublaslt_epilogue == TKM_EPILOGUE_RELU_BIAS) {
                        const double *out_y = ref->acts[i];
                        dz_tmp = (double*)malloc(tot * sizeof(double));
                        for (size_t idx = 0; idx < tot; idx++) dz_tmp[idx] = (out_y[idx] > 0.0) ? dout[idx] : 0.0;
                        eff_dout = dz_tmp;
                    } else if (n->cublaslt_epilogue == TKM_EPILOGUE_GELU_BIAS) {
                        dz_tmp = (double*)malloc(tot * sizeof(double));
                        for (int r = 0; r < rows; r++) {
                            const double *xr = in0 + (size_t)r * K;
                            for (int o = 0; o < N_out; o++) {
                                double z = p->bias ? p->bias[o] : 0.0;
                                for (int k = 0; k < K; k++) z += xr[k] * p->W[(size_t)k * N_out + o];
                                double kk = 0.7978845608028654 * (z + 0.044715 * z * z * z);
                                double tt = tanh(kk);
                                double dg = 0.5 * (1.0 + tt) + 0.5 * z * (1.0 - tt * tt) * 0.7978845608028654 * (1.0 + 0.134145 * z * z);
                                dz_tmp[(size_t)r * N_out + o] = dout[(size_t)r * N_out + o] * dg;
                            }
                        }
                        eff_dout = dz_tmp;
                    }
                    if (p->dbias) {
                        for (int r = 0; r < rows; r++) {
                            const double *dy = eff_dout + (size_t)r * N_out;
                            for (int o = 0; o < N_out; o++) p->dbias[o] += dy[o];
                        }
                    }
                }
                if (n->op == OP_FC && n->tie_nid >= 0) {
                    const double *E = ref->params[n->tie_nid].W;
                    double *dE = ref->params[n->tie_nid].dW;
                    for (int r = 0; r < rows; r++) {
                        const double *xr = in0  + (size_t)r * K;
                        const double *dy = eff_dout + (size_t)r * N_out;
                        double       *dx = din0 + (size_t)r * K;
                        for (int o = 0; o < N_out; o++) {
                            double dyo = dy[o];
                            const double *eo = E  + (size_t)o * K;
                            double *deo      = dE + (size_t)o * K;
                            for (int k = 0; k < K; k++) {
                                deo[k] += dyo * xr[k];
                                dx[k]  += dyo * eo[k];
                            }
                        }
                    }
                } else {
                    for (int r = 0; r < rows; r++) {
                        const double *xr = in0  + (size_t)r * K;
                        const double *dy = eff_dout + (size_t)r * N_out;
                        double       *dx = din0 + (size_t)r * K;
                        for (int k = 0; k < K; k++) {
                            double xk = xr[k];
                            double *dw_k = p->dW + (size_t)k * N_out;
                            const double *w_k = p->W + (size_t)k * N_out;
                            double acc_dx = 0.0;
                            for (int o = 0; o < N_out; o++) {
                                dw_k[o] += xk * dy[o];
                                acc_dx  += dy[o] * w_k[o];
                            }
                            dx[k] += acc_dx;
                        }
                    }
                }
                if (dz_tmp) free(dz_tmp);
                if (p->lora_r > 0 && p->lora_slices > 0) {
                    int rank = p->lora_r;
                    double lscale = p->lora_alpha / (double)rank;
                    int col_off = 0;
                    double *xa   = (double*)malloc((size_t)rank * sizeof(double));
                    double *d_xa = (double*)malloc((size_t)rank * sizeof(double));
                    for (int s = 0; s < p->lora_slices; s++) {
                        int Ns = p->lora_slice_n[s];
                        const double *A   = p->lora_A[s];
                        const double *B_m = p->lora_B[s];
                        double *dA        = p->lora_dA[s];
                        double *dB        = p->lora_dB[s];
                        for (int r = 0; r < rows; r++) {
                            const double *xr = in0  + (size_t)r * K;
                            const double *dy = dout + (size_t)r * N_out + col_off;
                            double       *dx = din0 + (size_t)r * K;
                            for (int j = 0; j < rank; j++) { xa[j] = 0.0; d_xa[j] = 0.0; }
                            for (int k = 0; k < K; k++) {
                                double xk = xr[k];
                                const double *ak = A + (size_t)k * rank;
                                for (int j = 0; j < rank; j++) xa[j] += xk * ak[j];
                            }
                            for (int j = 0; j < rank; j++) {
                                double xaj = xa[j], acc_dxa = 0.0;
                                const double *bj = B_m + (size_t)j * Ns;
                                double       *dbj = dB + (size_t)j * Ns;
                                for (int o = 0; o < Ns; o++) {
                                    dbj[o]  += lscale * xaj * dy[o];
                                    acc_dxa += dy[o] * bj[o];
                                }
                                d_xa[j] = lscale * acc_dxa;
                            }
                            for (int k = 0; k < K; k++) {
                                double xk = xr[k], acc_dx = 0.0;
                                const double *ak  = A  + (size_t)k * rank;
                                double       *dak = dA + (size_t)k * rank;
                                for (int j = 0; j < rank; j++) {
                                    dak[j] += xk * d_xa[j];
                                    acc_dx += d_xa[j] * ak[j];
                                }
                                dx[k] += acc_dx;
                            }
                        }
                        col_off += Ns;
                    }
                    free(xa);
                    free(d_xa);
                }
                break;
            }
            case OP_CONV: {
                const TkmNode *in_node = &g->nodes[n->in0];
                int H_in = in_node->H, W_in = in_node->W, C_in = in_node->C;
                int H_out = n->H, W_out = n->W, C_out = n->C;
                int kh = n->k > 0 ? n->k : 3;
                int st = n->s > 0 ? n->s : 1;
                int pad = n->p;
                for (int b = 0; b < B; b++) {
                    for (int oy = 0; oy < H_out; oy++) {
                        for (int ox = 0; ox < W_out; ox++) {
                            const double *dy = dout + (((size_t)b * H_out + oy) * W_out + ox) * C_out;
                            for (int ky = 0; ky < kh; ky++) {
                                int iy = oy * st - pad + ky;
                                if (iy < 0 || iy >= H_in) continue;
                                for (int kx = 0; kx < kh; kx++) {
                                    int ix = ox * st - pad + kx;
                                    if (ix < 0 || ix >= W_in) continue;
                                    int tap = ky * kh + kx;
                                    const double *xs = in0  + (((size_t)b * H_in + iy) * W_in + ix) * C_in;
                                    double       *dx = din0 + (((size_t)b * H_in + iy) * W_in + ix) * C_in;
                                    for (int ci = 0; ci < C_in; ci++) {
                                        double xv = xs[ci];
                                        double *dw_row = p->dW + (size_t)(tap * C_in + ci) * C_out;
                                        const double *w_row = p->W + (size_t)(tap * C_in + ci) * C_out;
                                        double acc_dx = 0.0;
                                        for (int co = 0; co < C_out; co++) {
                                            dw_row[co] += xv * dy[co];
                                            acc_dx     += dy[co] * w_row[co];
                                        }
                                        dx[ci] += acc_dx;
                                    }
                                }
                            }
                        }
                    }
                }
                break;
            }
            case OP_MIXPOOL:
            case OP_AVGPOOL: {
                const TkmNode *in_node = &g->nodes[n->in0];
                int H_in = in_node->H, W_in = in_node->W;
                int H_out = n->H, W_out = n->W;
                int kw = n->k > 0 ? n->k : 2;
                double ratio = (n->op == OP_AVGPOOL) ? 0.0 : (double)n->fval;
                double aw = (1.0 - ratio) / (double)(kw * kw);
                for (int b = 0; b < B; b++) {
                    for (int oy = 0; oy < H_out; oy++) {
                        for (int ox = 0; ox < W_out; ox++) {
                            for (int c = 0; c < C; c++) {
                                double g_val = dout[(((size_t)b * H_out + oy) * W_out + ox) * C + c];
                                double mx = -1e300;
                                int best_k = 0;
                                for (int ky = 0; ky < kw; ky++) {
                                    for (int kx = 0; kx < kw; kx++) {
                                        int iy = oy * kw + ky, ix = ox * kw + kx;
                                        double v = in0[(((size_t)b * H_in + iy) * W_in + ix) * C + c];
                                        int k_idx = ky * kw + kx;
                                        if (k_idx == 0 || v > mx) { mx = v; best_k = k_idx; }
                                    }
                                }
                                for (int ky = 0; ky < kw; ky++) {
                                    for (int kx = 0; kx < kw; kx++) {
                                        int iy = oy * kw + ky, ix = ox * kw + kx;
                                        int k_idx = ky * kw + kx;
                                        double w_tap = (k_idx == best_k) ? (ratio + aw) : aw;
                                        din0[(((size_t)b * H_in + iy) * W_in + ix) * C + c] += g_val * w_tap;
                                    }
                                }
                            }
                        }
                    }
                }
                break;
            }
            case OP_CONV1D: {
                const TkmNode *in_node = &g->nodes[n->in0];
                int W_in = in_node->W, C_in = in_node->C;
                int W_out = n->W, C_out = n->C;
                int kw = n->k > 0 ? n->k : 3;
                int st = n->s > 0 ? n->s : 1;
                int groups = n->conv_groups > 0 ? n->conv_groups : 1;
                int pad_l = n->causal ? (kw - 1) : n->p;
                int Cin_g = C_in / groups, Cout_g = C_out / groups;
                for (int b = 0; b < B; b++) {
                    for (int ox = 0; ox < W_out; ox++) {
                        const double *dy = dout + ((size_t)b * W_out + ox) * C_out;
                        for (int co = 0; co < C_out; co++) {
                            int grp = co / Cout_g;
                            double dy_v = dy[co];
                            for (int kx = 0; kx < kw; kx++) {
                                int ix = ox * st - pad_l + kx;
                                if (ix < 0 || ix >= W_in) continue;
                                const double *xs = in0  + ((size_t)b * W_in + ix) * C_in + grp * Cin_g;
                                double       *dx = din0 + ((size_t)b * W_in + ix) * C_in + grp * Cin_g;
                                const double *wk  = p->W  + (size_t)(kx * Cin_g) * C_out + co;
                                double       *dwk = p->dW + (size_t)(kx * Cin_g) * C_out + co;
                                for (int ci = 0; ci < Cin_g; ci++) {
                                    dwk[(size_t)ci * C_out] += xs[ci] * dy_v;
                                    dx[ci]                  += dy_v * wk[(size_t)ci * C_out];
                                }
                            }
                        }
                    }
                }
                break;
            }
            case OP_CROSS_ATTN: {
                int C_ctx = n->ctx_dim > 0 ? n->ctx_dim : C;
                int hd = n->head_dim > 0 ? n->head_dim : 64;
                int qh = n->q_heads, kvh = n->kv_heads > 0 ? n->kv_heads : qh;
                int Q_dim = qh * hd, KV_dim = kvh * hd;
                int q_len = n->H * n->W;
                int has_ext = (ref->cross_ctx != NULL && ref->cross_ctx_len > 0 && ref->cross_ctx_dim == C_ctx);
                int kv_len = has_ext ? ref->cross_ctx_len : q_len;
                const double *ctx_src = has_ext ? ref->cross_ctx : in0;
                double       *dctx_dst = has_ext ? ref->cross_dctx : din0;

                const double *W_q = p->W;
                const double *W_k = W_q + (size_t)C * (size_t)Q_dim;
                const double *W_v = W_k + (size_t)C_ctx * (size_t)KV_dim;
                const double *W_o = W_v + (size_t)C_ctx * (size_t)KV_dim;
                double *dW_q = p->dW;
                double *dW_k = dW_q ? (dW_q + (size_t)C * (size_t)Q_dim) : NULL;
                double *dW_v = dW_k ? (dW_k + (size_t)C_ctx * (size_t)KV_dim) : NULL;
                double *dW_o = dW_v ? (dW_v + (size_t)C_ctx * (size_t)KV_dim) : NULL;

                const double *b_q = p->bias;
                const double *b_k = p->bias ? (b_q + Q_dim) : NULL;
                const double *b_v = p->bias ? (b_k + KV_dim) : NULL;
                double *db_q = p->dbias;
                double *db_k = p->dbias ? (db_q + Q_dim) : NULL;
                double *db_v = p->dbias ? (db_k + KV_dim) : NULL;
                double *db_o = p->dbias ? (db_v + KV_dim) : NULL;

                double *Q  = (double*)calloc((size_t)B * q_len * Q_dim, sizeof(double));
                double *K  = (double*)calloc((size_t)B * kv_len * KV_dim, sizeof(double));
                double *V  = (double*)calloc((size_t)B * kv_len * KV_dim, sizeof(double));
                double *O  = (double*)calloc((size_t)B * q_len * Q_dim, sizeof(double));
                double *dQ = (double*)calloc((size_t)B * q_len * Q_dim, sizeof(double));
                double *dK = (double*)calloc((size_t)B * kv_len * KV_dim, sizeof(double));
                double *dV = (double*)calloc((size_t)B * kv_len * KV_dim, sizeof(double));
                double *dO = (double*)calloc((size_t)B * q_len * Q_dim, sizeof(double));
                double *probs = (double*)malloc((size_t)kv_len * sizeof(double));
                double *dp    = (double*)malloc((size_t)kv_len * sizeof(double));
                double scale = 1.0 / sqrt((double)hd);
                int q_per_kv = qh / kvh;

                for (int r = 0; r < B * q_len; r++) {
                    const double *xr = in0 + (size_t)r * C;
                    double *qr = Q + (size_t)r * Q_dim;
                    for (int o = 0; o < Q_dim; o++) {
                        double acc = b_q ? b_q[o] : 0.0;
                        for (int k = 0; k < C; k++) acc += xr[k] * W_q[(size_t)k * Q_dim + o];
                        qr[o] = acc;
                    }
                }
                for (int r = 0; r < B * kv_len; r++) {
                    const double *cr = ctx_src + (size_t)r * C_ctx;
                    double *kr = K + (size_t)r * KV_dim;
                    double *vr = V + (size_t)r * KV_dim;
                    for (int o = 0; o < KV_dim; o++) {
                        double ak = b_k ? b_k[o] : 0.0;
                        double av = b_v ? b_v[o] : 0.0;
                        for (int k = 0; k < C_ctx; k++) {
                            ak += cr[k] * W_k[(size_t)k * KV_dim + o];
                            av += cr[k] * W_v[(size_t)k * KV_dim + o];
                        }
                        kr[o] = ak;
                        vr[o] = av;
                    }
                }
                for (int b = 0; b < B; b++) {
                    for (int qi = 0; qi < q_len; qi++) {
                        for (int h = 0; h < qh; h++) {
                            int kh = h / q_per_kv;
                            const double *qh_vec = Q + ((size_t)b * q_len + qi) * Q_dim + (size_t)h * hd;
                            double *oh_vec = O + ((size_t)b * q_len + qi) * Q_dim + (size_t)h * hd;
                            double mx = -1e300;
                            for (int kj = 0; kj < kv_len; kj++) {
                                const double *kh_vec = K + ((size_t)b * kv_len + kj) * KV_dim + (size_t)kh * hd;
                                double dot = 0.0;
                                for (int d = 0; d < hd; d++) dot += qh_vec[d] * kh_vec[d];
                                probs[kj] = dot * scale;
                                if (probs[kj] > mx) mx = probs[kj];
                            }
                            double lsum = 0.0;
                            for (int kj = 0; kj < kv_len; kj++) { probs[kj] = exp(probs[kj] - mx); lsum += probs[kj]; }
                            for (int kj = 0; kj < kv_len; kj++) probs[kj] = (lsum > 0.0) ? (probs[kj] / lsum) : 0.0;
                            for (int kj = 0; kj < kv_len; kj++) {
                                const double *vh_vec = V + ((size_t)b * kv_len + kj) * KV_dim + (size_t)kh * hd;
                                double pj = probs[kj];
                                for (int d = 0; d < hd; d++) oh_vec[d] += pj * vh_vec[d];
                            }
                        }
                    }
                }
                for (int r = 0; r < B * q_len; r++) {
                    const double *dy = dout + (size_t)r * C;
                    const double *orow = O + (size_t)r * Q_dim;
                    double *dorow = dO + (size_t)r * Q_dim;
                    if (db_o) for (int c = 0; c < C; c++) db_o[c] += dy[c];
                    for (int k = 0; k < Q_dim; k++) {
                        double acc = 0.0;
                        for (int c = 0; c < C; c++) {
                            acc += dy[c] * W_o[(size_t)k * C + c];
                            if (dW_o) dW_o[(size_t)k * C + c] += orow[k] * dy[c];
                        }
                        dorow[k] = acc;
                    }
                }
                for (int b = 0; b < B; b++) {
                    for (int qi = 0; qi < q_len; qi++) {
                        for (int h = 0; h < qh; h++) {
                            int kh = h / q_per_kv;
                            const double *qh_vec  = Q  + ((size_t)b * q_len + qi) * Q_dim + (size_t)h * hd;
                            const double *oh_vec  = O  + ((size_t)b * q_len + qi) * Q_dim + (size_t)h * hd;
                            const double *doh_vec = dO + ((size_t)b * q_len + qi) * Q_dim + (size_t)h * hd;
                            double *dqh_vec       = dQ + ((size_t)b * q_len + qi) * Q_dim + (size_t)h * hd;
                            double mx = -1e300;
                            for (int kj = 0; kj < kv_len; kj++) {
                                const double *kh_vec = K + ((size_t)b * kv_len + kj) * KV_dim + (size_t)kh * hd;
                                double dot = 0.0;
                                for (int d = 0; d < hd; d++) dot += qh_vec[d] * kh_vec[d];
                                probs[kj] = dot * scale;
                                if (probs[kj] > mx) mx = probs[kj];
                            }
                            double lsum = 0.0;
                            for (int kj = 0; kj < kv_len; kj++) { probs[kj] = exp(probs[kj] - mx); lsum += probs[kj]; }
                            for (int kj = 0; kj < kv_len; kj++) probs[kj] = (lsum > 0.0) ? (probs[kj] / lsum) : 0.0;
                            double row_d = 0.0;
                            for (int d = 0; d < hd; d++) row_d += doh_vec[d] * oh_vec[d];
                            for (int kj = 0; kj < kv_len; kj++) {
                                const double *vh_vec = V + ((size_t)b * kv_len + kj) * KV_dim + (size_t)kh * hd;
                                double *dvh_vec = dV + ((size_t)b * kv_len + kj) * KV_dim + (size_t)kh * hd;
                                double dp_j = 0.0;
                                for (int d = 0; d < hd; d++) {
                                    dp_j += doh_vec[d] * vh_vec[d];
                                    dvh_vec[d] += probs[kj] * doh_vec[d];
                                }
                                dp[kj] = dp_j;
                            }
                            for (int kj = 0; kj < kv_len; kj++) {
                                const double *kh_vec = K  + ((size_t)b * kv_len + kj) * KV_dim + (size_t)kh * hd;
                                double *dkh_vec      = dK + ((size_t)b * kv_len + kj) * KV_dim + (size_t)kh * hd;
                                double ds = probs[kj] * (dp[kj] - row_d) * scale;
                                for (int d = 0; d < hd; d++) {
                                    dqh_vec[d] += ds * kh_vec[d];
                                    dkh_vec[d] += ds * qh_vec[d];
                                }
                            }
                        }
                    }
                }
                for (int r = 0; r < B * q_len; r++) {
                    const double *xr  = in0  + (size_t)r * C;
                    double       *dxr = din0 + (size_t)r * C;
                    const double *dqr = dQ   + (size_t)r * Q_dim;
                    if (db_q) for (int o = 0; o < Q_dim; o++) db_q[o] += dqr[o];
                    for (int k = 0; k < C; k++) {
                        double acc = 0.0;
                        for (int o = 0; o < Q_dim; o++) {
                            acc += dqr[o] * W_q[(size_t)k * Q_dim + o];
                            if (dW_q) dW_q[(size_t)k * Q_dim + o] += xr[k] * dqr[o];
                        }
                        dxr[k] += acc;
                    }
                }
                for (int r = 0; r < B * kv_len; r++) {
                    const double *cr   = ctx_src + (size_t)r * C_ctx;
                    double       *dcr  = dctx_dst + (size_t)r * C_ctx;
                    const double *dkr  = dK + (size_t)r * KV_dim;
                    const double *dvr  = dV + (size_t)r * KV_dim;
                    if (db_k) for (int o = 0; o < KV_dim; o++) db_k[o] += dkr[o];
                    if (db_v) for (int o = 0; o < KV_dim; o++) db_v[o] += dvr[o];
                    for (int k = 0; k < C_ctx; k++) {
                        double acc = 0.0;
                        for (int o = 0; o < KV_dim; o++) {
                            acc += dkr[o] * W_k[(size_t)k * KV_dim + o] + dvr[o] * W_v[(size_t)k * KV_dim + o];
                            if (dW_k) dW_k[(size_t)k * KV_dim + o] += cr[k] * dkr[o];
                            if (dW_v) dW_v[(size_t)k * KV_dim + o] += cr[k] * dvr[o];
                        }
                        if (dctx_dst) dcr[k] += acc;
                    }
                }
                free(Q); free(K); free(V); free(O);
                free(dQ); free(dK); free(dV); free(dO);
                free(probs); free(dp);
                break;
            }
            case OP_GATED_DELTANET: {
                int H_g = n->q_heads, D_g = n->head_dim, inner = H_g * D_g;
                int T = n->H * n->W;
                const double *W_ba  = p->W;
                const double *W_qkv = W_ba + (size_t)C * (size_t)(2 * H_g);
                const double *W_out = W_qkv + (size_t)C * (size_t)(3 * inner);
                double *dW_ba  = p->dW;
                double *dW_qkv = dW_ba ? (dW_ba + (size_t)C * (size_t)(2 * H_g)) : NULL;
                double *dW_out = dW_qkv ? (dW_qkv + (size_t)C * (size_t)(3 * inner)) : NULL;

                double *BA   = (double*)calloc((size_t)rows * (2 * H_g), sizeof(double));
                double *QKV  = (double*)calloc((size_t)rows * (3 * inner), sizeof(double));
                double *O    = (double*)calloc((size_t)rows * inner, sizeof(double));
                double *dBA  = (double*)calloc((size_t)rows * (2 * H_g), sizeof(double));
                double *dQKV = (double*)calloc((size_t)rows * (3 * inner), sizeof(double));
                double *dO   = (double*)calloc((size_t)rows * inner, sizeof(double));
                double *S_hist = (double*)calloc((size_t)B * H_g * (T + 1) * D_g * D_g, sizeof(double));
                double *dS   = (double*)calloc((size_t)D_g * D_g, sizeof(double));
                double *dS_c = (double*)calloc((size_t)D_g * D_g, sizeof(double));
                double *sq   = (double*)malloc((size_t)D_g * sizeof(double));
                double *sk   = (double*)malloc((size_t)D_g * sizeof(double));
                double *dsq  = (double*)malloc((size_t)D_g * sizeof(double));
                double *dsk  = (double*)malloc((size_t)D_g * sizeof(double));
                double *sdot = (double*)malloc((size_t)D_g * sizeof(double));
                double *delt = (double*)malloc((size_t)D_g * sizeof(double));
                double lscale = (p->lora_r > 0) ? (p->lora_alpha / (double)p->lora_r) : 0.0;
                double *xa   = (p->lora_r > 0) ? (double*)malloc((size_t)p->lora_r * sizeof(double)) : NULL;
                double *dxa  = (p->lora_r > 0) ? (double*)malloc((size_t)p->lora_r * sizeof(double)) : NULL;

                for (int r = 0; r < rows; r++) {
                    const double *xr = in0 + (size_t)r * C;
                    double *bar  = BA  + (size_t)r * (2 * H_g);
                    double *qkvr = QKV + (size_t)r * (3 * inner);
                    for (int o = 0; o < 2 * H_g; o++) {
                        double acc = 0.0;
                        for (int k = 0; k < C; k++) acc += xr[k] * W_ba[(size_t)k * (2 * H_g) + o];
                        bar[o] = acc;
                    }
                    for (int o = 0; o < 3 * inner; o++) {
                        double acc = 0.0;
                        for (int k = 0; k < C; k++) acc += xr[k] * W_qkv[(size_t)k * (3 * inner) + o];
                        qkvr[o] = acc;
                    }
                    if (p->lora_r > 0 && p->lora_slices >= 2) {
                        for (int j = 0; j < p->lora_r; j++) {
                            double acc = 0.0;
                            for (int k = 0; k < C; k++) acc += xr[k] * p->lora_A[0][(size_t)k * p->lora_r + j];
                            xa[j] = acc;
                        }
                        for (int j = 0; j < p->lora_r; j++) {
                            double s_xaj = lscale * xa[j];
                            const double *b0j = p->lora_B[0] + (size_t)j * (3 * inner);
                            for (int o = 0; o < 3 * inner; o++) qkvr[o] += s_xaj * b0j[o];
                        }
                    }
                }

                double inv_sqrt_d = 1.0 / sqrt((double)D_g);
                for (int b = 0; b < B; b++) {
                    for (int h = 0; h < H_g; h++) {
                        double *S_bh = S_hist + ((size_t)b * H_g + h) * (size_t)(T + 1) * D_g * D_g;
                        memset(S_bh, 0, (size_t)D_g * D_g * sizeof(double));
                        double bias_b = p->bias ? p->bias[h]       : -1.0;
                        double bias_a = p->bias ? p->bias[H_g + h] :  2.0;
                        for (int t = 0; t < T; t++) {
                            size_t r = (size_t)b * T + t;
                            const double *S_prev = S_bh + (size_t)t * D_g * D_g;
                            double       *S_curr = S_bh + (size_t)(t + 1) * D_g * D_g;
                            const double *qkvr = QKV + r * (3 * inner);
                            const double *qv = qkvr + (size_t)h * D_g;
                            const double *kv = qkvr + (size_t)inner + (size_t)h * D_g;
                            const double *vv = qkvr + (size_t)(2 * inner) + (size_t)h * D_g;
                            double q_sq = 0.0, k_sq = 0.0;
                            for (int i = 0; i < D_g; i++) { q_sq += qv[i] * qv[i]; k_sq += kv[i] * kv[i]; }
                            double rq = 1.0 / sqrt(q_sq + 1e-6);
                            double rk = 1.0 / sqrt(k_sq + 1e-6);
                            for (int i = 0; i < D_g; i++) {
                                sq[i] = qv[i] * rq * inv_sqrt_d;
                                sk[i] = kv[i] * rk;
                            }
                            double raw_b = BA[r * (2 * H_g) + h] + bias_b;
                            double raw_a = BA[r * (2 * H_g) + H_g + h] + bias_a;
                            double beta  = 1.0 / (1.0 + exp(-raw_b));
                            double gamma = 1.0 / (1.0 + exp(-raw_a));
                            double *oh = O + r * inner + (size_t)h * D_g;
                            for (int j = 0; j < D_g; j++) {
                                double u = 0.0;
                                for (int i = 0; i < D_g; i++) u += S_prev[(size_t)i * D_g + j] * sk[i];
                                u *= gamma;
                                double delta = beta * (vv[j] - u);
                                double oval = 0.0;
                                for (int i = 0; i < D_g; i++) {
                                    double ns = gamma * S_prev[(size_t)i * D_g + j] + sk[i] * delta;
                                    S_curr[(size_t)i * D_g + j] = ns;
                                    oval += ns * sq[i];
                                }
                                oh[j] = oval;
                            }
                        }
                    }
                }

                for (int r = 0; r < rows; r++) {
                    const double *dy   = dout + (size_t)r * C;
                    const double *orow = O    + (size_t)r * inner;
                    double       *dor  = dO   + (size_t)r * inner;
                    for (int k = 0; k < inner; k++) {
                        double acc = 0.0;
                        for (int c = 0; c < C; c++) {
                            acc += dy[c] * W_out[(size_t)k * C + c];
                            if (dW_out) dW_out[(size_t)k * C + c] += orow[k] * dy[c];
                        }
                        dor[k] = acc;
                    }
                    if (p->lora_r > 0 && p->lora_slices >= 2) {
                        for (int j = 0; j < p->lora_r; j++) {
                            double acc = 0.0;
                            for (int k = 0; k < inner; k++) acc += orow[k] * p->lora_A[1][(size_t)k * p->lora_r + j];
                            xa[j] = acc;
                        }
                        for (int j = 0; j < p->lora_r; j++) {
                            double acc_dxa = 0.0;
                            for (int c = 0; c < C; c++) {
                                p->lora_dB[1][(size_t)j * C + c] += lscale * xa[j] * dy[c];
                                acc_dxa += dy[c] * p->lora_B[1][(size_t)j * C + c];
                            }
                            dxa[j] = lscale * acc_dxa;
                        }
                        for (int k = 0; k < inner; k++) {
                            double acc = 0.0;
                            for (int j = 0; j < p->lora_r; j++) {
                                p->lora_dA[1][(size_t)k * p->lora_r + j] += orow[k] * dxa[j];
                                acc += dxa[j] * p->lora_A[1][(size_t)k * p->lora_r + j];
                            }
                            dor[k] += acc;
                        }
                    }
                }

                for (int b = 0; b < B; b++) {
                    for (int h = 0; h < H_g; h++) {
                        const double *S_bh = S_hist + ((size_t)b * H_g + h) * (size_t)(T + 1) * D_g * D_g;
                        memset(dS, 0, (size_t)D_g * D_g * sizeof(double));
                        double bias_b = p->bias ? p->bias[h]       : -1.0;
                        double bias_a = p->bias ? p->bias[H_g + h] :  2.0;
                        for (int t = T - 1; t >= 0; t--) {
                            size_t r = (size_t)b * T + t;
                            const double *S_prev = S_bh + (size_t)t * D_g * D_g;
                            const double *S_curr = S_bh + (size_t)(t + 1) * D_g * D_g;
                            const double *qkvr = QKV + r * (3 * inner);
                            const double *qv = qkvr + (size_t)h * D_g;
                            const double *kv = qkvr + (size_t)inner + (size_t)h * D_g;
                            const double *vv = qkvr + (size_t)(2 * inner) + (size_t)h * D_g;
                            double *dqv = dQKV + r * (3 * inner) + (size_t)h * D_g;
                            double *dkv = dQKV + r * (3 * inner) + (size_t)inner + (size_t)h * D_g;
                            double *dvv = dQKV + r * (3 * inner) + (size_t)(2 * inner) + (size_t)h * D_g;
                            const double *doh = dO + r * inner + (size_t)h * D_g;

                            double q_sq = 0.0, k_sq = 0.0;
                            for (int i = 0; i < D_g; i++) { q_sq += qv[i] * qv[i]; k_sq += kv[i] * kv[i]; }
                            double rq = 1.0 / sqrt(q_sq + 1e-6);
                            double rk = 1.0 / sqrt(k_sq + 1e-6);
                            for (int i = 0; i < D_g; i++) {
                                sq[i] = qv[i] * rq * inv_sqrt_d;
                                sk[i] = kv[i] * rk;
                            }
                            double raw_b = BA[r * (2 * H_g) + h] + bias_b;
                            double raw_a = BA[r * (2 * H_g) + H_g + h] + bias_a;
                            double beta  = 1.0 / (1.0 + exp(-raw_b));
                            double gamma = 1.0 / (1.0 + exp(-raw_a));

                            for (int j = 0; j < D_g; j++) {
                                double sd = 0.0;
                                for (int i = 0; i < D_g; i++) sd += S_prev[(size_t)i * D_g + j] * sk[i];
                                sdot[j] = sd;
                                delt[j] = beta * (vv[j] - gamma * sd);
                            }

                            for (int i = 0; i < D_g; i++) {
                                double acc_dsq = 0.0;
                                for (int j = 0; j < D_g; j++) {
                                    acc_dsq += S_curr[(size_t)i * D_g + j] * doh[j];
                                    dS_c[(size_t)i * D_g + j] = dS[(size_t)i * D_g + j] + sq[i] * doh[j];
                                }
                                dsq[i] = acc_dsq;
                                dsk[i] = 0.0;
                            }

                            double dgamma = 0.0, dbeta = 0.0;
                            for (int j = 0; j < D_g; j++) {
                                double ddelta_j = 0.0;
                                for (int i = 0; i < D_g; i++) {
                                    double dsc = dS_c[(size_t)i * D_g + j];
                                    ddelta_j += dsc * sk[i];
                                    dsk[i]   += dsc * delt[j];
                                    dgamma   += dsc * S_prev[(size_t)i * D_g + j];
                                    dS[(size_t)i * D_g + j] = gamma * dsc;
                                }
                                double u_j = gamma * sdot[j];
                                dbeta   += ddelta_j * (vv[j] - u_j);
                                dvv[j]   = beta * ddelta_j;
                                double du_j = -beta * ddelta_j;
                                dgamma  += du_j * sdot[j];
                                double dsdot = gamma * du_j;
                                for (int i = 0; i < D_g; i++) {
                                    dS[(size_t)i * D_g + j] += dsdot * sk[i];
                                    dsk[i] += S_prev[(size_t)i * D_g + j] * dsdot;
                                }
                            }

                            double draw_b = dbeta * beta * (1.0 - beta);
                            double draw_a = dgamma * gamma * (1.0 - gamma);
                            dBA[r * (2 * H_g) + h]       = draw_b;
                            dBA[r * (2 * H_g) + H_g + h] = draw_a;
                            if (p->dbias) {
                                p->dbias[h]       += draw_b;
                                p->dbias[H_g + h] += draw_a;
                            }

                            double dot_q = 0.0, dot_k = 0.0;
                            for (int i = 0; i < D_g; i++) {
                                dot_q += (dsq[i] * inv_sqrt_d) * qv[i];
                                dot_k += dsk[i] * kv[i];
                            }
                            for (int i = 0; i < D_g; i++) {
                                dqv[i] = rq * (dsq[i] * inv_sqrt_d - qv[i] * (rq * rq) * dot_q);
                                dkv[i] = rk * (dsk[i] - kv[i] * (rk * rk) * dot_k);
                            }
                        }
                    }
                }

                for (int r = 0; r < rows; r++) {
                    const double *xr   = in0  + (size_t)r * C;
                    double       *dxr  = din0 + (size_t)r * C;
                    const double *dbar = dBA  + (size_t)r * (2 * H_g);
                    const double *dqkvr= dQKV + (size_t)r * (3 * inner);
                    for (int k = 0; k < C; k++) {
                        double acc = 0.0;
                        for (int o = 0; o < 2 * H_g; o++) {
                            acc += dbar[o] * W_ba[(size_t)k * (2 * H_g) + o];
                            if (dW_ba) dW_ba[(size_t)k * (2 * H_g) + o] += xr[k] * dbar[o];
                        }
                        for (int o = 0; o < 3 * inner; o++) {
                            acc += dqkvr[o] * W_qkv[(size_t)k * (3 * inner) + o];
                            if (dW_qkv) dW_qkv[(size_t)k * (3 * inner) + o] += xr[k] * dqkvr[o];
                        }
                        dxr[k] += acc;
                    }
                    if (p->lora_r > 0 && p->lora_slices >= 2) {
                        for (int j = 0; j < p->lora_r; j++) {
                            double acc = 0.0;
                            for (int k = 0; k < C; k++) acc += xr[k] * p->lora_A[0][(size_t)k * p->lora_r + j];
                            xa[j] = acc;
                        }
                        for (int j = 0; j < p->lora_r; j++) {
                            double acc_dxa = 0.0;
                            for (int o = 0; o < 3 * inner; o++) {
                                p->lora_dB[0][(size_t)j * (3 * inner) + o] += lscale * xa[j] * dqkvr[o];
                                acc_dxa += dqkvr[o] * p->lora_B[0][(size_t)j * (3 * inner) + o];
                            }
                            dxa[j] = lscale * acc_dxa;
                        }
                        for (int k = 0; k < C; k++) {
                            double acc = 0.0;
                            for (int j = 0; j < p->lora_r; j++) {
                                p->lora_dA[0][(size_t)k * p->lora_r + j] += xr[k] * dxa[j];
                                acc += dxa[j] * p->lora_A[0][(size_t)k * p->lora_r + j];
                            }
                            dxr[k] += acc;
                        }
                    }
                }
                free(BA); free(QKV); free(O);
                free(dBA); free(dQKV); free(dO);
                free(S_hist); free(dS); free(dS_c);
                free(sq); free(sk); free(dsq); free(dsk);
                free(sdot); free(delt); free(xa); free(dxa);
                break;
            }
            case OP_FLATTEN: {
                size_t elems = (size_t)rows * C;
                for (size_t e = 0; e < elems; e++) din0[e] += dout[e];
                break;
            }
            case OP_POS_EMBED_2D: {
                int H = n->H, W = n->W, G = n->k > 0 ? n->k : 1, mode = n->pos2d_mode;
                if (mode == 2) {
                    int S_len = H * W;
                    for (int b = 0; b < B; b++) {
                        for (int s = 0; s < S_len; s++) {
                            size_t r = (size_t)b * S_len + s;
                            int pos = (s < G) ? s : (G - 1);
                            const double *dy = dout + r * C;
                            double *dx = din0 + r * C;
                            double *dw = p->dW + (size_t)pos * C;
                            for (int c = 0; c < C; c++) {
                                dx[c] += dy[c];
                                dw[c] += dy[c];
                            }
                        }
                    }
                    break;
                }
                for (int b = 0; b < B; b++) {
                    for (int py = 0; py < H; py++) {
                        for (int px = 0; px < W; px++) {
                            size_t r = ((size_t)b * H + py) * W + px;
                            const double *dy = dout + r * C;
                            double *dx = din0 + r * C;
                            for (int c = 0; c < C; c++) dx[c] += dy[c];
                            if (H == G && W == G) {
                                double *dw = p->dW + (size_t)(py * G + px) * C;
                                for (int c = 0; c < C; c++) dw[c] += dy[c];
                            } else if (mode == 1) {
                                float fh = fminf((float)py / (float)H, 1.0f - 1e-6f) * (float)G;
                                float fw = fminf((float)px / (float)W, 1.0f - 1e-6f) * (float)G;
                                int gh = (int)floorf(fh); if (gh < 0) gh = 0; if (gh >= G) gh = G - 1;
                                int gw = (int)floorf(fw); if (gw < 0) gw = 0; if (gw >= G) gw = G - 1;
                                double *dw = p->dW + (size_t)(gh * G + gw) * C;
                                for (int c = 0; c < C; c++) dw[c] += dy[c];
                            } else {
                                float fy = (H > 1 && G > 1) ? ((float)py * (float)(G - 1) / (float)(H - 1)) : 0.0f;
                                float fx = (W > 1 && G > 1) ? ((float)px * (float)(G - 1) / (float)(W - 1)) : 0.0f;
                                int y0 = (int)floorf(fy); if (y0 < 0) y0 = 0; if (y0 >= G) y0 = G - 1;
                                int x0 = (int)floorf(fx); if (x0 < 0) x0 = 0; if (x0 >= G) x0 = G - 1;
                                int y1 = (y0 + 1 < G) ? (y0 + 1) : y0;
                                int x1 = (x0 + 1 < G) ? (x0 + 1) : x0;
                                double wy = (double)(fy - (float)y0), wx = (double)(fx - (float)x0);
                                double ws[4] = { (1.0 - wy) * (1.0 - wx), (1.0 - wy) * wx, wy * (1.0 - wx), wy * wx };
                                int ys[4] = { y0, y0, y1, y1 }, xs[4] = { x0, x1, x0, x1 };
                                for (int t = 0; t < 4; t++) {
                                    if (ws[t] == 0.0) continue;
                                    double *dw = p->dW + (size_t)(ys[t] * G + xs[t]) * C;
                                    for (int c = 0; c < C; c++) dw[c] += dy[c] * ws[t];
                                }
                            }
                        }
                    }
                }
                break;
            }
            case OP_PIXEL_SHUFFLE: {
                const TkmNode *in_node = &g->nodes[n->in0];
                int H_in = in_node->H, W_in = in_node->W, C_in = in_node->C;
                int H_out = n->H, W_out = n->W, C_out = n->C;
                int r = n->k > 0 ? n->k : 1;
                for (int b = 0; b < B; b++) {
                    for (int oh = 0; oh < H_out; oh++) {
                        for (int ow = 0; ow < W_out; ow++) {
                            for (int oc = 0; oc < C_out; oc++) {
                                int tap = oc / C_in, ic = oc % C_in;
                                int kh = tap / r, kw = tap % r;
                                int ih = oh * r + kh, iw = ow * r + kw;
                                size_t in_idx  = (((size_t)b * H_in  + ih) * W_in  + iw) * C_in  + ic;
                                size_t out_idx = (((size_t)b * H_out + oh) * W_out + ow) * C_out + oc;
                                din0[in_idx] += dout[out_idx];
                            }
                        }
                    }
                }
                break;
            }
            case OP_MSE_LOSS: {
                int in_cols = g->nodes[n->in0].C;
                size_t tot = (size_t)B * (size_t)g->nodes[n->in0].H * (size_t)g->nodes[n->in0].W * (size_t)in_cols;
                if (tot > 0) {
                    double g_sc = 2.0 / (double)tot;
                    for (size_t idx = 0; idx < tot; idx++) {
                        double tgt = (ref->mse_target && idx < ref->mse_target_elems) ? ref->mse_target[idx] : 0.0;
                        din0[idx] += g_sc * (in0[idx] - tgt);
                    }
                }
                break;
            }
            case OP_TIME_EMBED: {
                if (n->is_ext_cond && ref->cond_dvec) {
                    for (int b = 0; b < B; b++) {
                        for (int c = 0; c < C && c < ref->cond_dim; c++) {
                            ref->cond_dvec[(size_t)b * ref->cond_dim + c] += dout[(size_t)b * C + c];
                        }
                    }
                }
                break;
            }
            case OP_GROUPNORM: {
                int G = (n->norm_groups > 0) ? n->norm_groups : 32;
                int S = n->H * n->W;
                int K = C / G;
                int M = S * K;
                double eps = (n->fval > 0.0f) ? (double)n->fval : 1e-5;
                for (int b = 0; b < B; b++) {
                    for (int grp = 0; grp < G; grp++) {
                        int c_base = grp * K;
                        double sum_x = 0.0;
                        for (int s = 0; s < S; s++) {
                            for (int k = 0; k < K; k++) {
                                sum_x += in0[((size_t)b * S + s) * C + c_base + k];
                            }
                        }
                        double mean = sum_x / (double)M;
                        double sum_sq = 0.0;
                        for (int s = 0; s < S; s++) {
                            for (int k = 0; k < K; k++) {
                                double d = in0[((size_t)b * S + s) * C + c_base + k] - mean;
                                sum_sq += d * d;
                            }
                        }
                        double rstd = 1.0 / sqrt(sum_sq / (double)M + eps);
                        double sum_dxh = 0.0, sum_dxh_xh = 0.0;
                        for (int s = 0; s < S; s++) {
                            for (int k = 0; k < K; k++) {
                                int c = c_base + k;
                                size_t off = ((size_t)b * S + s) * C + c;
                                double xh  = (in0[off] - mean) * rstd;
                                double gm  = p->w_vec ? p->w_vec[c] : 1.0;
                                double dxh = dout[off] * gm;
                                sum_dxh    += dxh;
                                sum_dxh_xh += dxh * xh;
                                if (p->dw_vec) p->dw_vec[c] += dout[off] * xh;
                                if (p->dbeta)  p->dbeta[c]  += dout[off];
                            }
                        }
                        double c1 = sum_dxh / (double)M;
                        double c2 = sum_dxh_xh / (double)M;
                        for (int s = 0; s < S; s++) {
                            for (int k = 0; k < K; k++) {
                                int c = c_base + k;
                                size_t off = ((size_t)b * S + s) * C + c;
                                double xh  = (in0[off] - mean) * rstd;
                                double gm  = p->w_vec ? p->w_vec[c] : 1.0;
                                double dxh = dout[off] * gm;
                                din0[off] += rstd * (dxh - c1 - xh * c2);
                            }
                        }
                    }
                }
                break;
            }
            case OP_ADALN: {
                const double *mod = ref->acts[n->in1];
                double       *dmod = ref->grads[n->in1];
                int S = n->H * n->W;
                double eps = (n->fval > 0.0f) ? (double)n->fval : 1e-6;
                for (int r = 0; r < rows; r++) {
                    int b = r / S;
                    const double *xr   = in0  + (size_t)r * C;
                    const double *dyr  = dout + (size_t)r * C;
                    const double *modb = mod  + (size_t)b * (2 * C);
                    double *dxr        = din0 + (size_t)r * C;
                    double *dmodb      = dmod + (size_t)b * (2 * C);
                    double mean = 0.0;
                    if (!n->adaln_rms) {
                        for (int c = 0; c < C; c++) mean += xr[c];
                        mean /= (double)C;
                    }
                    double sq = 0.0;
                    for (int c = 0; c < C; c++) {
                        double d = xr[c] - mean;
                        sq += d * d;
                    }
                    double rstd = 1.0 / sqrt(sq / (double)C + eps);
                    double s1 = 0.0, s2 = 0.0;
                    for (int c = 0; c < C; c++) {
                        double xh    = (xr[c] - mean) * rstd;
                        double scale = modb[C + c];
                        double dxh   = dyr[c] * (1.0 + scale);
                        s1 += dxh;
                        s2 += dxh * xh;
                        dmodb[c]     += dyr[c];
                        dmodb[C + c] += dyr[c] * xh;
                    }
                    double m1 = n->adaln_rms ? 0.0 : (s1 / (double)C);
                    double m2 = s2 / (double)C;
                    for (int c = 0; c < C; c++) {
                        double xh    = (xr[c] - mean) * rstd;
                        double scale = modb[C + c];
                        double dxh   = dyr[c] * (1.0 + scale);
                        dxr[c]      += rstd * (dxh - m1 - xh * m2);
                    }
                }
                break;
            }
            case OP_PIXEL_UNSHUFFLE: {
                const TkmNode *in_node = &g->nodes[n->in0];
                int H_in = in_node->H, W_in = in_node->W, C_in = in_node->C;
                int H_out = n->H, W_out = n->W, C_out = n->C;
                int r = n->k > 0 ? n->k : 1;
                for (int b = 0; b < B; b++) {
                    for (int oh = 0; oh < H_out; oh++) {
                        for (int ow = 0; ow < W_out; ow++) {
                            for (int oc = 0; oc < C_out; oc++) {
                                int ih = oh / r, kh = oh % r;
                                int iw = ow / r, kw = ow % r;
                                int ic = (kh * r + kw) * C_out + oc;
                                size_t in_idx  = (((size_t)b * H_in  + ih) * W_in  + iw) * C_in  + ic;
                                size_t out_idx = (((size_t)b * H_out + oh) * W_out + ow) * C_out + oc;
                                din0[in_idx] += dout[out_idx];
                            }
                        }
                    }
                }
                break;
            }
            case OP_UPSAMPLE2D: {
                const TkmNode *in_node = &g->nodes[n->in0];
                int H_in = in_node->H, W_in = in_node->W;
                int H_out = n->H, W_out = n->W;
                int r = n->k > 0 ? n->k : 2;
                for (int b = 0; b < B; b++) {
                    for (int oh = 0; oh < H_out; oh++) {
                        for (int ow = 0; ow < W_out; ow++) {
                            if (n->upsample_mode == 1) {
                                double fy = fmin(fmax(((double)oh + 0.5) / (double)r - 0.5, 0.0), (double)(H_in - 1));
                                double fx = fmin(fmax(((double)ow + 0.5) / (double)r - 0.5, 0.0), (double)(W_in - 1));
                                int y0 = (int)floor(fy), y1 = (y0 + 1 < H_in) ? (y0 + 1) : (H_in - 1);
                                int x0 = (int)floor(fx), x1 = (x0 + 1 < W_in) ? (x0 + 1) : (W_in - 1);
                                double ay = fy - (double)y0, ax = fx - (double)x0;
                                double w00 = (1.0 - ay) * (1.0 - ax);
                                double w01 = (1.0 - ay) * ax;
                                double w10 = ay * (1.0 - ax);
                                double w11 = ay * ax;
                                for (int c = 0; c < C; c++) {
                                    double g_y = dout[(((size_t)b * H_out + oh) * W_out + ow) * C + c];
                                    din0[(((size_t)b * H_in + y0) * W_in + x0) * C + c] += g_y * w00;
                                    din0[(((size_t)b * H_in + y0) * W_in + x1) * C + c] += g_y * w01;
                                    din0[(((size_t)b * H_in + y1) * W_in + x0) * C + c] += g_y * w10;
                                    din0[(((size_t)b * H_in + y1) * W_in + x1) * C + c] += g_y * w11;
                                }
                            } else {
                                int ih = oh / r, iw = ow / r;
                                for (int c = 0; c < C; c++) {
                                    din0[(((size_t)b * H_in + ih) * W_in + iw) * C + c] +=
                                        dout[(((size_t)b * H_out + oh) * W_out + ow) * C + c];
                                }
                            }
                        }
                    }
                }
                break;
            }
            case OP_CONCAT: {
                const TkmNode *n0 = &g->nodes[n->in0], *n1 = &g->nodes[n->in1];
                double *din1 = ref->grads[n->in1];
                for (int r = 0; r < rows; r++) {
                    for (int c = 0; c < n0->C; c++) din0[(size_t)r * n0->C + c] += dout[(size_t)r * C + c];
                    for (int c = 0; c < n1->C; c++) din1[(size_t)r * n1->C + c] += dout[(size_t)r * C + n0->C + c];
                }
                break;
            }
            case OP_MUL: {
                if (n->in1 < 0 && g->nodes[n->in0].op == OP_FC_TWIN_FUSED) {
                    size_t elems = (size_t)rows * C;
                    double *vl_end = (double*)malloc(elems * sizeof(double));
                    double *vr_end = (double*)malloc(elems * sizeof(double));
                    double *tmp    = (double*)malloc(elems * sizeof(double));
                    double *dvl    = (double*)malloc(elems * sizeof(double));
                    double *dvr    = (double*)malloc(elems * sizeof(double));
                    for (int r = 0; r < rows; r++) {
                        memcpy(vl_end + (size_t)r * C, in0 + (size_t)r * (2 * C),     C * sizeof(double));
                        memcpy(vr_end + (size_t)r * C, in0 + (size_t)r * (2 * C) + C, C * sizeof(double));
                    }
                    for (int m = 0; m < n->left_len; m++) {
                        cpu_exec_fluid_or_norm_fwd(ref, n->left_nodes[m], vl_end, tmp, 0);
                        memcpy(vl_end, tmp, elems * sizeof(double));
                    }
                    for (int m = 0; m < n->right_len; m++) {
                        cpu_exec_fluid_or_norm_fwd(ref, n->right_nodes[m], vr_end, tmp, 0);
                        memcpy(vr_end, tmp, elems * sizeof(double));
                    }
                    for (size_t e = 0; e < elems; e++) {
                        dvl[e] = dout[e] * vr_end[e];
                        dvr[e] = dout[e] * vl_end[e];
                    }
                    for (int m = n->left_len - 1; m >= 0; m--) {
                        int lnid = n->left_nodes[m];
                        memset(tmp, 0, elems * sizeof(double));
                        cpu_exec_fluid_or_norm_bwd(ref, lnid, ref->acts[lnid], dvl, tmp);
                        memcpy(dvl, tmp, elems * sizeof(double));
                    }
                    for (int m = n->right_len - 1; m >= 0; m--) {
                        int rnid = n->right_nodes[m];
                        memset(tmp, 0, elems * sizeof(double));
                        cpu_exec_fluid_or_norm_bwd(ref, rnid, ref->acts[rnid], dvr, tmp);
                        memcpy(dvr, tmp, elems * sizeof(double));
                    }
                    for (int r = 0; r < rows; r++) {
                        for (int c = 0; c < C; c++) {
                            din0[(size_t)r * (2 * C) + c]     += dvl[(size_t)r * C + c];
                            din0[(size_t)r * (2 * C) + C + c] += dvr[(size_t)r * C + c];
                        }
                    }
                    free(vl_end); free(vr_end); free(tmp); free(dvl); free(dvr);
                } else {
                    cpu_exec_fluid_or_norm_bwd(ref, i, in0, dout, din0);
                }
                break;
            }
            case OP_GQA_ATTN: {
                int Seq = n->H * n->W;
                int Q_H = n->q_heads, KV_H = n->kv_heads, hd = n->head_dim;
                int group_g = Q_H / KV_H;
                double scale = 1.0 / sqrt((double)hd);
                double cap = (double)n->attn_softcap;
                int win = n->sliding_window;
                int win2d = n->window_2d;
                int grid_w = n->W;
                int fused_qkv = (n->in1 < 0);
                int qkv_stride = (Q_H + 2 * KV_H) * hd;
                int q_stride = Q_H * hd, kv_stride = KV_H * hd;

                const double *K_base = fused_qkv ? in0 : ref->acts[n->in1];
                const double *V_base = fused_qkv ? in0 : ref->acts[n->in2];
                double *dK_base = fused_qkv ? din0 : ref->grads[n->in1];
                double *dV_base = fused_qkv ? din0 : ref->grads[n->in2];

                double *probs  = (double*)malloc((size_t)Seq * sizeof(double));
                double *dp     = (double*)malloc((size_t)Seq * sizeof(double));
                double *raw_t  = (double*)malloc((size_t)Seq * sizeof(double));
                int    *masked = (int*)malloc((size_t)Seq * sizeof(int));

                for (int b = 0; b < B; b++) {
                    for (int qh = 0; qh < Q_H; qh++) {
                        int kvh = qh / group_g;
                        for (int qi = 0; qi < Seq; qi++) {
                            const double *q_vec = fused_qkv
                                ? (in0 + ((size_t)b * Seq + qi) * qkv_stride + qh * hd)
                                : (in0 + ((size_t)b * Seq + qi) * q_stride   + qh * hd);
                            double *dq_vec = fused_qkv
                                ? (din0 + ((size_t)b * Seq + qi) * qkv_stride + qh * hd)
                                : (din0 + ((size_t)b * Seq + qi) * q_stride   + qh * hd);
                            const double *do_vec = dout + ((size_t)b * Seq + qi) * q_stride + qh * hd;

                            double mx = -1e300;
                            for (int kj = 0; kj < Seq; kj++) {
                                int win_m = (win > 0) ? (n->causal ? ((qi - kj) >= win) : (abs(qi - kj) >= win)) : 0;
                                int win2d_m = (win2d > 0 && grid_w > 0)
                                    ? (((qi / grid_w) / win2d != (kj / grid_w) / win2d) ||
                                       ((qi % grid_w) / win2d != (kj % grid_w) / win2d))
                                    : 0;
                                masked[kj] = (n->causal && kj > qi) || win_m || win2d_m;
                                if (masked[kj]) {
                                    probs[kj] = -1e300; raw_t[kj] = 0.0; continue;
                                }
                                const double *k_vec = fused_qkv
                                    ? (K_base + ((size_t)b * Seq + kj) * qkv_stride + (Q_H + kvh) * hd)
                                    : (K_base + ((size_t)b * Seq + kj) * kv_stride  + kvh * hd);
                                double dot = 0.0;
                                for (int d = 0; d < hd; d++) dot += q_vec[d] * k_vec[d];
                                double s = dot * scale;
                                if (cap > 0.0) {
                                    double th = tanh(s / cap);
                                    raw_t[kj] = th;
                                    s = th * cap;
                                } else {
                                    raw_t[kj] = 0.0;
                                }
                                probs[kj] = s;
                                if (s > mx) mx = s;
                            }
                            double sum = 0.0;
                            for (int kj = 0; kj < Seq; kj++) {
                                if (masked[kj]) probs[kj] = 0.0;
                                else { probs[kj] = exp(probs[kj] - mx); sum += probs[kj]; }
                            }
                            for (int kj = 0; kj < Seq; kj++) probs[kj] = (sum > 0.0) ? (probs[kj] / sum) : 0.0;

                            double D_i = 0.0;
                            for (int kj = 0; kj < Seq; kj++) {
                                const double *v_vec = fused_qkv
                                    ? (V_base + ((size_t)b * Seq + kj) * qkv_stride + (Q_H + KV_H + kvh) * hd)
                                    : (V_base + ((size_t)b * Seq + kj) * kv_stride  + kvh * hd);
                                double *dv_vec = fused_qkv
                                    ? (dV_base + ((size_t)b * Seq + kj) * qkv_stride + (Q_H + KV_H + kvh) * hd)
                                    : (dV_base + ((size_t)b * Seq + kj) * kv_stride  + kvh * hd);
                                double dp_ij = 0.0;
                                for (int d = 0; d < hd; d++) {
                                    dp_ij     += do_vec[d] * v_vec[d];
                                    dv_vec[d] += probs[kj] * do_vec[d];
                                }
                                dp[kj] = dp_ij;
                                D_i   += probs[kj] * dp_ij;
                            }

                            for (int kj = 0; kj < Seq; kj++) {
                                if (masked[kj]) continue;
                                double sc_d = (cap > 0.0) ? (1.0 - raw_t[kj] * raw_t[kj]) : 1.0;
                                double ds_ij = probs[kj] * (dp[kj] - D_i) * sc_d * scale;
                                const double *k_vec = fused_qkv
                                    ? (K_base + ((size_t)b * Seq + kj) * qkv_stride + (Q_H + kvh) * hd)
                                    : (K_base + ((size_t)b * Seq + kj) * kv_stride  + kvh * hd);
                                double *dk_vec = fused_qkv
                                    ? (dK_base + ((size_t)b * Seq + kj) * qkv_stride + (Q_H + kvh) * hd)
                                    : (dK_base + ((size_t)b * Seq + kj) * kv_stride  + kvh * hd);
                                for (int d = 0; d < hd; d++) {
                                    dq_vec[d] += ds_ij * k_vec[d];
                                    dk_vec[d] += ds_ij * q_vec[d];
                                }
                            }
                        }
                    }
                }
                free(masked);
                free(probs);
                free(dp);
                free(raw_t);
                break;
            }
            default:
                cpu_exec_fluid_or_norm_bwd(ref, i, in0, dout, din0);
                break;
        }
    }
}

static void tkm_cpu_ref_backward_impl(TkmCpuRef *ref, const uint8_t *labels, const double *ext_dout);

void tkm_cpu_ref_backward(TkmCpuRef *ref, const uint8_t *labels, const double *ext_dout) {
    double start = tkm_audit_start_stage();
    tkm_cpu_ref_backward_impl(ref, labels, ext_dout);
    tkm_audit_elapsed(STAGE_CPU_REF, start);
}

static void tkm_cpu_ref_backward_impl(TkmCpuRef *ref, const uint8_t *labels, const double *ext_dout) {
    int32_t *lbl32 = NULL;
    if (labels) {
        const TkmGraph *g = ref->graph;
        size_t cap = (size_t)g->batch_size * g->nodes[0].H * g->nodes[0].W;
        for (int i = 1; i < g->num_nodes; i++) {
            if (!g->nodes[i].dead && (g->nodes[i].op == OP_SOFTMAX_CE || g->nodes[i].op == OP_SOFTMAX_FOCAL || g->nodes[i].op == OP_SOFTMAX_MSE)) {
                size_t lc = (size_t)g->batch_size * g->nodes[g->nodes[i].in0].H * g->nodes[g->nodes[i].in0].W;
                if (lc > cap) cap = lc;
            }
        }
        lbl32 = (int32_t*)malloc(cap * sizeof(int32_t));
        for (size_t k = 0; k < cap; k++) lbl32[k] = (int32_t)labels[k];
    }
    tkm_cpu_ref_backward_i32(ref, lbl32, ext_dout);
    free(lbl32);
}

/* =========================================================================
   Stage A: 4th-Order Richardson Central Difference Self-Verification (FP64)
   Proves that tkm_cpu_ref's analytical backward formulas have < 1e-10 error
   BEFORE using tkm_cpu_ref to judge GPU kernels!
   ========================================================================= */
static double scalar_loss_dot(const double *a, const double *b, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

static int verify_graph_fd64(const char *case_name, const TkmGraph *g, int has_loss, int verbose) {
    TkmCpuRef ref;
    tkm_cpu_ref_init(&ref, g);

    int B = ref.graph->batch_size;
    size_t in_elems = (size_t)B * ref.graph->nodes[0].H * ref.graph->nodes[0].W * ref.graph->nodes[0].C;
    int last_id = ref.graph->num_nodes - 1;
    while (last_id > 0 && ref.graph->nodes[last_id].dead) last_id--;
    size_t out_elems = (size_t)B * ref.graph->nodes[last_id].H * ref.graph->nodes[last_id].W * ref.graph->nodes[last_id].C;

    double *x = (double*)malloc(in_elems * sizeof(double));
    double *cot = (double*)malloc(out_elems * sizeof(double));
    size_t label_cap = (size_t)B * (size_t)ref.graph->nodes[0].H * (size_t)ref.graph->nodes[0].W;
    for (int i = 1; i < ref.graph->num_nodes; i++) {
        if (!ref.graph->nodes[i].dead &&
            (ref.graph->nodes[i].op == OP_SOFTMAX_CE ||
             ref.graph->nodes[i].op == OP_SOFTMAX_FOCAL ||
             ref.graph->nodes[i].op == OP_SOFTMAX_MSE)) {
            const TkmNode *pn = &ref.graph->nodes[ref.graph->nodes[i].in0];
            size_t lc = (size_t)B * (size_t)pn->H * (size_t)pn->W;
            if (lc > label_cap) label_cap = lc;
        }
    }
    if (label_cap < 64) label_cap = 64;
    uint8_t *labels = (uint8_t*)malloc(label_cap);
    for (size_t i = 0; i < label_cap; i++) labels[i] = (uint8_t)((i * 3 + 1) % (ref.graph->nodes[last_id].C > 0 ? ref.graph->nodes[last_id].C : 4));

    /* Smooth away-from-kink deterministic inputs & weights */
    if (ref.graph->nodes[0].is_token_input) {
        int vocab = 8;
        for (int nid = 1; nid < ref.graph->num_nodes; nid++)
            if (ref.graph->nodes[nid].op == OP_EMBEDDING) { vocab = ref.graph->nodes[nid].vocab_size; break; }
        for (size_t i = 0; i < in_elems; i++) x[i] = (double)((i * 3 + 1) % (size_t)vocab);
    } else {
        for (size_t i = 0; i < in_elems; i++) {
            double v = 0.7 * sin((double)(i + 1) * 0.37) + 0.4 * cos((double)(i + 3) * 0.23);
            if (fabs(v) < 0.15) v = (v >= 0.0) ? 0.22 : -0.22;
            if (fabs(fabs(v) - 3.0) < 0.15) v += 0.25;
            x[i] = v;
        }
    }
    for (size_t i = 0; i < out_elems; i++) {
        cot[i] = 0.5 * cos((double)(i + 2) * 0.41) - 0.3 * sin((double)(i + 5) * 0.19);
    }
    for (int nid = 1; nid < ref.graph->num_nodes; nid++) {
        TkmCpuNodeParams *p = &ref.params[nid];
        int C = ref.graph->nodes[nid].C;
        if (p->W) {
            size_t wn = (size_t)p->in_dim * p->out_dim;
            for (size_t k = 0; k < wn; k++) p->W[k] = 0.25 * sin((double)(k + nid) * 0.53);
        }
        for (int ls = 0; ls < p->lora_slices; ls++) {
            int Ks = p->lora_slice_k[ls] > 0 ? p->lora_slice_k[ls] : p->in_dim;
            if (p->lora_A[ls]) {
                size_t na = (size_t)Ks * p->lora_r;
                for (size_t k = 0; k < na; k++) p->lora_A[ls][k] = 0.21 * cos((double)(k + ls * 7 + nid) * 0.41);
            }
            if (p->lora_B[ls]) {
                size_t nb = (size_t)p->lora_r * p->lora_slice_n[ls];
                for (size_t k = 0; k < nb; k++) p->lora_B[ls][k] = 0.19 * sin((double)(k + ls * 11 + nid) * 0.37);
            }
        }
        int bn = p->bias_elems > 0 ? p->bias_elems : C;
        if (p->bias)  for (int c = 0; c < bn; c++) p->bias[c] = 0.12 * cos((double)(c + nid) * 0.31);
        if (p->w_vec) for (int c = 0; c < C; c++) p->w_vec[c] = 0.65 + 0.25 * sin((double)(c + 1) * 0.47);
        if (p->beta)  for (int c = 0; c < C; c++) p->beta[c]  = -0.08 * sin((double)(c + 2) * 0.29);
        if (p->drop_mask) {
            size_t mn = (size_t)B * ref.graph->nodes[nid].H * ref.graph->nodes[nid].W * ((C + 1) / 2);
            for (size_t m = 0; m < mn; m++)
                p->drop_mask[m] = ((m % 3 != 0) ? 1u : 0u) | (((m % 4 != 1) ? 1u : 0u) << 8);
            p->has_gpu_mask = 1;
        }
        if (ref.graph->nodes[nid].op == OP_MSE_LOSS) {
            const TkmNode *pn = &ref.graph->nodes[ref.graph->nodes[nid].in0];
            size_t tn = (size_t)B * (size_t)pn->H * (size_t)pn->W * (size_t)pn->C;
            double *tgt = (double*)malloc(tn * sizeof(double));
            for (size_t k = 0; k < tn; k++) tgt[k] = 0.33 * sin((double)(k + 3) * 0.41);
            tkm_cpu_ref_set_mse_target(&ref, tgt, tn);
            free(tgt);
        }
    }

    tkm_cpu_ref_forward(&ref, x, labels, 0);
    tkm_cpu_ref_backward(&ref, labels, has_loss ? NULL : cot);

    double *ana_dx = (double*)malloc(in_elems * sizeof(double));
    memcpy(ana_dx, ref.grads[0], in_elems * sizeof(double));

    const double h = 1e-5;
    double max_rel = 0.0;
    size_t compared = 0;

    /* Check input gradients via 4th-order Richardson central difference (skip discrete token IDs) */
    if (!ref.graph->nodes[0].is_token_input) {
        size_t step_x = in_elems > 24 ? (in_elems / 24) : 1;
        for (size_t idx = 0; idx < in_elems; idx += step_x) {
            double orig = x[idx];
            double f_p2, f_p1, f_m1, f_m2;
            x[idx] = orig + 2.0 * h; f_p2 = has_loss ? tkm_cpu_ref_forward(&ref, x, labels, 0) : (tkm_cpu_ref_forward(&ref, x, labels, 0), scalar_loss_dot(ref.acts[last_id], cot, out_elems));
            x[idx] = orig + 1.0 * h; f_p1 = has_loss ? tkm_cpu_ref_forward(&ref, x, labels, 0) : (tkm_cpu_ref_forward(&ref, x, labels, 0), scalar_loss_dot(ref.acts[last_id], cot, out_elems));
            x[idx] = orig - 1.0 * h; f_m1 = has_loss ? tkm_cpu_ref_forward(&ref, x, labels, 0) : (tkm_cpu_ref_forward(&ref, x, labels, 0), scalar_loss_dot(ref.acts[last_id], cot, out_elems));
            x[idx] = orig - 2.0 * h; f_m2 = has_loss ? tkm_cpu_ref_forward(&ref, x, labels, 0) : (tkm_cpu_ref_forward(&ref, x, labels, 0), scalar_loss_dot(ref.acts[last_id], cot, out_elems));
            x[idx] = orig;
            double num = (-f_p2 + 8.0 * f_p1 - 8.0 * f_m1 + f_m2) / (12.0 * h);
            double err = fabs(ana_dx[idx] - num) / fmax(1.0, fmax(fabs(ana_dx[idx]), fabs(num)));
            ++compared;
            max_rel = tkm_audit_max_error(max_rel, err);
        }
    }

    /* Re-run fwd/bwd at orig to also check parameter gradients */
    tkm_cpu_ref_forward(&ref, x, labels, 0);
    tkm_cpu_ref_backward(&ref, labels, has_loss ? NULL : cot);

    for (int nid = 1; nid < ref.graph->num_nodes; nid++) {
        TkmCpuNodeParams *p = &ref.params[nid];
        int C = ref.graph->nodes[nid].C;
        int bn = p->bias_elems > 0 ? p->bias_elems : C;
        int K0 = p->lora_slice_k[0] > 0 ? p->lora_slice_k[0] : p->in_dim;
        int K1 = p->lora_slice_k[1] > 0 ? p->lora_slice_k[1] : p->in_dim;
        int K2 = p->lora_slice_k[2] > 0 ? p->lora_slice_k[2] : p->in_dim;
        struct { double *val; const double *grad; size_t len; } psets[10] = {
            { p->W,     p->dW,     (size_t)p->in_dim * p->out_dim },
            { p->bias,  p->dbias,  (size_t)bn },
            { p->w_vec, p->dw_vec, (size_t)C },
            { p->beta,  p->dbeta,  (size_t)C },
            { p->lora_A[0], p->lora_dA[0], p->lora_slices > 0 ? (size_t)K0 * p->lora_r : 0 },
            { p->lora_B[0], p->lora_dB[0], p->lora_slices > 0 ? (size_t)p->lora_r * p->lora_slice_n[0] : 0 },
            { p->lora_A[1], p->lora_dA[1], p->lora_slices > 1 ? (size_t)K1 * p->lora_r : 0 },
            { p->lora_B[1], p->lora_dB[1], p->lora_slices > 1 ? (size_t)p->lora_r * p->lora_slice_n[1] : 0 },
            { p->lora_A[2], p->lora_dA[2], p->lora_slices > 2 ? (size_t)K2 * p->lora_r : 0 },
            { p->lora_B[2], p->lora_dB[2], p->lora_slices > 2 ? (size_t)p->lora_r * p->lora_slice_n[2] : 0 }
        };
        for (int s = 0; s < 10; s++) {
            if (!psets[s].val || !psets[s].grad || psets[s].len == 0) continue;
            double *saved_g = (double*)malloc(psets[s].len * sizeof(double));
            memcpy(saved_g, psets[s].grad, psets[s].len * sizeof(double));
            size_t stride = psets[s].len > 12 ? (psets[s].len / 12) : 1;
            for (size_t idx = 0; idx < psets[s].len; idx += stride) {
                double orig = psets[s].val[idx];
                double f_p2, f_p1, f_m1, f_m2;
                psets[s].val[idx] = orig + 2.0 * h; f_p2 = has_loss ? tkm_cpu_ref_forward(&ref, x, labels, 0) : (tkm_cpu_ref_forward(&ref, x, labels, 0), scalar_loss_dot(ref.acts[last_id], cot, out_elems));
                psets[s].val[idx] = orig + 1.0 * h; f_p1 = has_loss ? tkm_cpu_ref_forward(&ref, x, labels, 0) : (tkm_cpu_ref_forward(&ref, x, labels, 0), scalar_loss_dot(ref.acts[last_id], cot, out_elems));
                psets[s].val[idx] = orig - 1.0 * h; f_m1 = has_loss ? tkm_cpu_ref_forward(&ref, x, labels, 0) : (tkm_cpu_ref_forward(&ref, x, labels, 0), scalar_loss_dot(ref.acts[last_id], cot, out_elems));
                psets[s].val[idx] = orig - 2.0 * h; f_m2 = has_loss ? tkm_cpu_ref_forward(&ref, x, labels, 0) : (tkm_cpu_ref_forward(&ref, x, labels, 0), scalar_loss_dot(ref.acts[last_id], cot, out_elems));
                psets[s].val[idx] = orig;
                double num = (-f_p2 + 8.0 * f_p1 - 8.0 * f_m1 + f_m2) / (12.0 * h);
                double err = fabs(saved_g[idx] - num) / fmax(1.0, fmax(fabs(saved_g[idx]), fabs(num)));
                ++compared;
                max_rel = tkm_audit_max_error(max_rel, err);
            }
            free(saved_g);
        }
    }

    int fail = !compared || !(max_rel < 1e-9);
    if (verbose || fail) {
        printf("  [Stage-A FP64 4th-Order FD] %-32s | MaxRelErr: %.2e | %s\n",
               case_name, max_rel, fail ? "FAIL!" : "PASS");
    }

    free(ana_dx);
    free(labels);
    free(x);
    free(cot);
    tkm_cpu_ref_free(&ref);
    return fail;
}

/* A passing graph is evidence of membership, not an isolated derivative
   check for each intermediate. Count each registry identity at most once
   per graph, including user formulas that share the OP_USER_FLUID enum. */
typedef struct {
    int single, composite, last_graph;
} FdCoverage;

static int check_fd_graph(const char *name, const TkmGraph *g, int has_loss, int verbose,
                          FdCoverage *coverage, int count, int expected, int graph_id) {
    if (verify_graph_fd64(name, g, has_loss, verbose)) return 1;
    int found = 0;
    for (int i = 1; i < g->num_nodes; ++i) {
        const TkmNode *node = &g->nodes[i];
        if (node->dead) continue;
        int sid = tkm_get_spec_index(tkm_find_spec_for_node(g, node));
        if (sid < 0 || sid >= count || node->cat == CAT_COORD) {
            fprintf(stderr, "[FD64] Unmapped or unsupported live node %d in %s\n", i, name);
            return 1;
        }
        if (expected >= 0 && sid != expected) {
            fprintf(stderr, "[FD64] Wrong operator in standalone case %s\n", name);
            return 1;
        }
        ++found;
        if (coverage[sid].last_graph == graph_id) continue;
        coverage[sid].last_graph = graph_id;
        if (expected >= 0) ++coverage[sid].single;
        else ++coverage[sid].composite;
    }
    return expected >= 0 ? found != 1 : found == 0;
}

int tkm_cpu_ref_self_verify_fd64(int verbose) {
    int fails = 0;
    TkmGraph *g = (TkmGraph*)calloc(1, sizeof(TkmGraph));

    const int count = tkm_get_spec_count();
    TKM_AUDIT_REQUIRE(g && count > 0);
    FdCoverage *coverage = (FdCoverage*)calloc((size_t)count, sizeof(*coverage));
    TKM_AUDIT_REQUIRE(coverage);
    int graph_id = 0;
    /* 1. Unary Fluid & Norm Ops in Registry */
    for (int sid = 0; sid < count; sid++) {
        const TkmOpSpec *spec = tkm_find_spec_by_index(sid);
        TKM_AUDIT_REQUIRE(spec && spec->dsl_name);
        if (spec->cat != CAT_FLUID && spec->cat != CAT_NORM) continue;
        if (spec->op == OP_ADD || spec->op == OP_MUL) continue;

        char dsl[256];
        if (spec->op == OP_QKNORM) {
            snprintf(dsl, sizeof(dsl), "input: 1x2x128\nflow:\n  x: QKNorm");
        } else if (spec->op == OP_ROPE) {
            snprintf(dsl, sizeof(dsl), "input: 1x3x128\nflow:\n  x: RoPE(theta=500000, scale=8, low_freq_factor=1, high_freq_factor=4, original_context_length=8192)");
        } else if (!strcmp(spec->dsl_name, "Clamp")) {
            snprintf(dsl, sizeof(dsl), "input: 1x1x8\nflow:\n  x: Clamp(8.0)");
        } else {
            snprintf(dsl, sizeof(dsl), "input: 1x1x8\nflow:\n  x: %s", spec->dsl_name);
        }
        tkm_parse_dsl(g, dsl, 2);
        tkm_infer_shapes(g);
        fails += check_fd_graph(spec->dsl_name, g, 0, verbose, coverage, count, sid, ++graph_id);
    }

    /* 2. Composite / Structural / Anchor / Loss Ops */
    const struct { const char *name; const char *dsl; int optimized; int has_loss; } cases[] = {
        { "FC + Bias",          "input: 1x1x6\nflow:\n  h: FC(8)", 0, 0 },
        { "Conv(k=3,s=1,p=1)",  "input: 4x4x2\nflow:\n  c: Conv(c=4, k=3, s=1, p=1)", 0, 0 },
        { "Conv(k=5,s=2,p=2)",  "input: 6x6x2\nflow:\n  c: Conv(c=4, k=5, s=2, p=2)", 0, 0 },
        { "MixPool(2, 0.85)",   "input: 4x4x4\nflow:\n  p: MixPool(2, ratio=0.85)", 0, 0 },
        { "AvgPool(2)",         "input: 4x4x4\nflow:\n  p: AvgPool(2)", 0, 0 },
        { "Add +Mul Branches",  "input: 1x1x6\nflow:\n  a: { l: SiLU, r: Tanh } -> Add -> { g: GELU, u: Sin(1.3) } -> Mul", 0, 0 },
        { "Twin-FC Fused GLU",  "input: 1x1x6\nflow:\n  m: { g: FC(6) -> SiLU -> LayerScale(0.3), u: FC(6) -> DyT(0.5) } -> Mul", 1, 0 },
        { "SiLU + QKNorm D30",  "input: 1x5x60\nflow:\n  x: SiLU -> QKNorm(d=30)", 1, 0 },
        { "GQA + QKNorm + RoPE","input: 1x4x128\nflow:\n  a: { q: FC(128)->QKNorm->RoPE, k: FC(64)->QKNorm->RoPE, v: FC(64) } -> GQA(q=2, kv=1, d=64, causal=true)", 1, 0 },
        { "Spatial GQA SoftCap", "input: 1x5x80\nflow:\n  a: { q: FC(80), k: FC(40), v: FC(40) } -> GQA(q=2, kv=1, d=40, causal=false, softcap=0.25)", 1, 0 },
        { "GQA SoftCap+Win+QK1e-6","input: 1x6x128\nflow:\n  a: { q: FC(128)->QKNorm(1e-6, d=64)->RoPE, k: FC(64)->QKNorm(1e-6, d=64)->RoPE, v: FC(64) } -> GQA(q=2, kv=1, d=64, causal=true, softcap=30.0, window=4)", 1, 0 },
        { "Softmax (Standalone)","input: 1x2x6\nflow:\n  s: Softmax", 0, 0 },
        { "SoftmaxCE Sink",     "input: 1x2x6\nflow:\n  s: SoftmaxCE", 0, 1 },
        { "SoftmaxFocal(2.0)",  "input: 1x2x6\nflow:\n  s: SoftmaxFocal(2.0)", 0, 1 },
        { "SoftmaxMSE Sink",    "input: 1x2x6\nflow:\n  s: SoftmaxMSE", 0, 1 },
        { "Embedding + TiedFC", "input: tokens 1x4\nflow:\n  emb: Embedding(vocab=10, c=8) -> RMSNorm -> SiLU\n  hd: FC(tie=emb) -> SoftmaxCE", 1, 1 },
        { "PosEmbed2D(bilinear)", "input: 5x5x4\nflow:\n  p: PosEmbed2D(grid=3, mode=bilinear) -> FC(4)", 0, 0 },
        { "PosEmbed2D(bucket)",   "input: 5x5x4\nflow:\n  p: PosEmbed2D(grid=3, mode=bucket) -> FC(4)", 0, 0 },
        { "PixelShuffle(2)",      "input: 4x4x4\nflow:\n  p: PixelShuffle(2) -> FC(8)", 0, 0 },
        { "GQA 3D M-RoPE",        "input: 1x4x64\nflow:\n  a: { q: FC(64)->RoPE(mrope_t=8, mrope_h=12, mrope_w=12), k: FC(64)->RoPE(mrope_t=8, mrope_h=12, mrope_w=12), v: FC(64) } -> GQA(q=1, kv=1, d=64, causal=true)", 1, 0 },
        { "QLoRA Fused QKV+Twin",
          "input: 1x2x64\nquant: w4a16(group=8)\nlora: r=4, alpha=12\nflow:\n"
          "  a: { q: FC(64)->RoPE, k: FC(64)->RoPE, v: FC(64) } -> GQA(q=1, kv=1, d=64, causal=true)\n"
          "  m: { g: FC(64)->SiLU, u: FC(64) } -> Mul\n"
          "  p: FC(8)\n"
          "  h: FC(6, bias=false) -> SoftmaxCE", 1, 1 },
        { "Sparse MoE(E=4,k=2,norm=true)",
          "input: 1x3x8\nflow:\n"
          "  m: MoE(experts=4, top_k=2, interm=6, norm_topk=true)", 0, 0 },
        { "Sparse MoE(E=4,k=2,norm=false)",
          "input: 1x3x8\nflow:\n"
          "  m: MoE(experts=4, top_k=2, interm=6, norm_topk=false)", 0, 0 },
        { "ViT GQA(d=80,win2d=2)+RoPE2D",
          "input: 4x4x80\nflow:\n"
          "  a: { q: FC(80)->RoPE(d=80, mode=2d), k: FC(80)->RoPE(d=80, mode=2d), v: FC(80) } -> GQA(q=1, kv=1, d=80, causal=false, window_2d=2)", 1, 0 },
        { "PosEmbed1D(len=6)",
          "input: 1x4x8\nflow:\n"
          "  p: PosEmbed1D(len=6) -> FC(6)", 0, 0 },
        { "Conv1D(k=3,s=1,p=1)",
          "input: 1x6x4\nflow:\n"
          "  c: Conv1D(c=6, k=3, s=1, p=1)", 0, 0 },
        { "Conv1D(k=3,s=2,groups=2)",
          "input: 1x7x4\nflow:\n"
          "  c: Conv1D(c=6, k=3, s=2, p=1, groups=2)", 0, 0 },
        { "Conv1D(k=3,causal,dw)",
          "input: 1x6x4\nflow:\n"
          "  c: Conv1D(c=4, k=3, causal=true, groups=4)", 0, 0 },
        { "CrossGQA(q=2,kv=1,d=64)",
          "input: 1x3x16\nflow:\n"
          "  x: CrossGQA(q=2, kv=1, d=64, ctx_dim=16)", 0, 0 },
        { "GatedDeltaNet(h=2,d=4)",
          "input: 1x5x8\nflow:\n"
          "  g: GatedDeltaNet(heads=2, d=4)", 0, 0 },
        { "GatedDeltaNet(T=18)+LoRA",
          "input: 1x18x8\nlora: r=3, alpha=6\nflow:\n"
          "  g: GatedDeltaNet(heads=2, d=4)", 0, 0 },
        { "MoE Shared(gate=false)",
          "input: 1x3x8\nflow:\n"
          "  m: MoE(experts=4, top_k=2, interm=6, shared_interm=4, norm_topk=true)", 0, 0 },
        { "MoE Shared(gate=true)",
          "input: 1x3x8\nflow:\n"
          "  m: MoE(experts=4, top_k=2, interm=6, shared_interm=4, shared_gate=true, norm_topk=true)", 0, 0 },
        { "MoE + LoRA + SharedGate",
          "input: 1x3x8\nlora: r=3, alpha=6\nflow:\n"
          "  m: MoE(experts=4, top_k=2, interm=6, shared_interm=4, shared_gate=true, norm_topk=true)", 0, 0 },
        { "GroupNorm(groups=2)",
          "input: 3x3x8\nflow:\n"
          "  gn: GroupNorm(groups=2, eps=1e-5) -> SiLU", 1, 0 },
        { "TimeEmbed + Broadcast Add/Mul",
          "input: 3x3x8\nflow:\n"
          "  temb: @input -> TimeEmbed(8) -> FC(8) -> SiLU\n"
          "  h: @input -> Conv(8, k=3, s=1, p=1)\n"
          "  a: { m: Identity, t: @temb -> FC(8) } -> Add\n"
          "  g: { m: Identity, t: @temb -> FC(8) } -> Mul", 1, 0 },
        { "AdaLN(mode=ln) + ZeroGate",
          "input: 2x3x8\nflow:\n"
          "  temb: @input -> TimeEmbed(8) -> FC(8) -> SiLU\n"
          "  norm: { x: @input, mod: @temb -> FC(16) } -> AdaLN(1e-6)\n"
          "  gate: { x: FC(8), g: @temb -> FC(8) } -> Mul", 1, 0 },
        { "AdaRMSNorm(mode=rms)",
          "input: 2x3x8\nflow:\n"
          "  temb: @input -> TimeEmbed(8) -> SiLU\n"
          "  norm: { x: @input, mod: @temb -> FC(16) } -> AdaRMSNorm(1e-5)", 1, 0 },
        { "Upsample2D(nearest & bilinear)",
          "input: 2x2x4\nflow:\n"
          "  u1: Upsample2D(2, mode=nearest) -> Conv(4, k=3, s=1, p=1) -> Upsample2D(2, mode=bilinear)", 1, 0 },
        { "Unpatchify(2) RGB C=3 + MSELoss",
          "input: 2x2x12\nflow:\n"
          "  h: FC(12) -> Unpatchify(2) -> Conv(3, k=3, s=1, p=1) -> MSELoss", 1, 1 },
        { "UNet @skip Concat Valley",
          "input: 4x4x4\nflow:\n"
          "  enc: Conv(4, k=3, s=1, p=1) -> GroupNorm(2)\n"
          "  bot: Conv(6, k=3, s=2, p=1) -> SiLU -> Upsample2D(2, mode=nearest) -> Conv(4, k=3, s=1, p=1)\n"
          "  dec: { u: Identity, s: @enc } -> Concat -> Conv(4, k=1, s=1, p=0) -> MSELoss", 1, 1 },
        { "Spatial GQA(d=40) + 2D CrossGQA",
          "input: 2x2x40\nflow:\n"
          "  sa: { q: FC(40), k: FC(40), v: FC(40) } -> GQA(q=1, kv=1, d=40, causal=false)\n"
          "  xa: CrossGQA(q=1, kv=1, d=40, ctx_dim=40)", 1, 0 }
    };

    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        tkm_parse_dsl(g, cases[i].dsl, 2);
        if (cases[i].optimized) tkm_optimize_and_bind(g);
        else                    tkm_infer_shapes(g);
        fails += check_fd_graph(cases[i].name, g, cases[i].has_loss, verbose,
                                coverage, count, -1, ++graph_id);
    }

    /* 3. External Cross-Context Encoder Gradient FD64 Check (ctx_dim != C, S_kv != S_q) */
    {
        tkm_parse_dsl(g, "input: 1x3x8\nflow:\n  x: CrossGQA(q=2, kv=1, d=64, ctx_dim=6)", 2);
        tkm_infer_shapes(g);
        TkmCpuRef cref;
        tkm_cpu_ref_init(&cref, g);
        int B = 2, S_q = 3, C_q = 8, S_kv = 5, C_ctx = 6;
        size_t x_len = (size_t)B * S_q * C_q;
        size_t c_len = (size_t)B * S_kv * C_ctx;
        double *x   = (double*)malloc(x_len * sizeof(double));
        double *ctx = (double*)malloc(c_len * sizeof(double));
        double *cot = (double*)malloc(x_len * sizeof(double));
        for (size_t k = 0; k < x_len; k++) x[k]   = 0.37 * sin((double)(k + 1) * 0.43);
        for (size_t k = 0; k < c_len; k++) ctx[k] = 0.41 * cos((double)(k + 2) * 0.31);
        for (size_t k = 0; k < x_len; k++) cot[k] = 0.29 * sin((double)(k + 5) * 0.57);
        TkmCpuNodeParams *p = &cref.params[1];
        for (int k = 0; k < p->in_dim * p->out_dim; k++) p->W[k] = 0.18 * sin((double)(k + 3) * 0.23);
        for (int k = 0; k < p->bias_elems; k++) p->bias[k] = 0.09 * cos((double)(k + 1) * 0.37);

        tkm_cpu_ref_set_cross_context(&cref, ctx, S_kv, C_ctx);
        tkm_cpu_ref_forward(&cref, x, NULL, 0);
        tkm_cpu_ref_backward(&cref, NULL, cot);
        double *ana_dctx = (double*)malloc(c_len * sizeof(double));
        memcpy(ana_dctx, cref.cross_dctx, c_len * sizeof(double));

        double max_rel = 0.0;
        const double h = 1e-5;
        for (size_t idx = 0; idx < c_len; idx += 3) {
            double orig = cref.cross_ctx[idx];
            double f_p2, f_p1, f_m1, f_m2;
            cref.cross_ctx[idx] = orig + 2.0 * h; tkm_cpu_ref_forward(&cref, x, NULL, 0); f_p2 = scalar_loss_dot(cref.acts[1], cot, x_len);
            cref.cross_ctx[idx] = orig + 1.0 * h; tkm_cpu_ref_forward(&cref, x, NULL, 0); f_p1 = scalar_loss_dot(cref.acts[1], cot, x_len);
            cref.cross_ctx[idx] = orig - 1.0 * h; tkm_cpu_ref_forward(&cref, x, NULL, 0); f_m1 = scalar_loss_dot(cref.acts[1], cot, x_len);
            cref.cross_ctx[idx] = orig - 2.0 * h; tkm_cpu_ref_forward(&cref, x, NULL, 0); f_m2 = scalar_loss_dot(cref.acts[1], cot, x_len);
            cref.cross_ctx[idx] = orig;
            double num = (-f_p2 + 8.0 * f_p1 - 8.0 * f_m1 + f_m2) / (12.0 * h);
            double err = fabs(ana_dctx[idx] - num) / fmax(1.0, fmax(fabs(ana_dctx[idx]), fabs(num)));
            max_rel = tkm_audit_max_error(max_rel, err);
        }
        int fail = !(max_rel < 1e-9);
        if (verbose || fail) {
            printf("  [Stage-A FP64 4th-Order FD] %-32s | MaxRelErr: %.2e | %s\n",
                   "CrossGQA External dCtx", max_rel, fail ? "FAIL!" : "PASS");
        }
        fails += fail;
        free(x); free(ctx); free(cot); free(ana_dctx);
        tkm_cpu_ref_free(&cref);
    }

    /* 4. External CondInput Vector Gradient FD64 Check */
    {
        tkm_parse_dsl(g,
            "input: 2x2x6\nflow:\n"
            "  c: @input -> CondInput(6) -> FC(12)\n"
            "  y: { x: @input, mod: @c } -> AdaLN(1e-6)", 2);
        tkm_infer_shapes(g);
        TkmCpuRef cref;
        tkm_cpu_ref_init(&cref, g);
        int B = 2, C_q = 6;
        size_t x_len = (size_t)B * 4u * (size_t)C_q;
        size_t c_len = (size_t)B * (size_t)C_q;
        double *x    = (double*)malloc(x_len * sizeof(double));
        double *cvec = (double*)malloc(c_len * sizeof(double));
        double *cot  = (double*)malloc(x_len * sizeof(double));
        for (size_t k = 0; k < x_len; k++) x[k]    = 0.35 * sin((double)(k + 1) * 0.41);
        for (size_t k = 0; k < c_len; k++) cvec[k] = 0.27 * cos((double)(k + 2) * 0.53);
        for (size_t k = 0; k < x_len; k++) cot[k]  = 0.31 * sin((double)(k + 4) * 0.29);
        for (int nid = 1; nid < cref.graph->num_nodes; nid++) {
            TkmCpuNodeParams *p = &cref.params[nid];
            if (p->W) for (int k = 0; k < p->in_dim * p->out_dim; k++) p->W[k] = 0.22 * sin((double)(k + 2) * 0.31);
            if (p->bias) for (int k = 0; k < cref.graph->nodes[nid].C; k++) p->bias[k] = 0.07 * cos((double)(k + 1) * 0.19);
        }
        tkm_cpu_ref_set_cond_vector(&cref, cvec, C_q);
        tkm_cpu_ref_forward(&cref, x, NULL, 0);
        tkm_cpu_ref_backward(&cref, NULL, cot);
        double *ana_dc = (double*)malloc(c_len * sizeof(double));
        memcpy(ana_dc, cref.cond_dvec, c_len * sizeof(double));
        int last_nid = cref.graph->num_nodes - 1;
        double max_rel = 0.0;
        const double h = 1e-5;
        for (size_t idx = 0; idx < c_len; idx++) {
            double orig = cref.cond_vec[idx];
            double f_p2, f_p1, f_m1, f_m2;
            cref.cond_vec[idx] = orig + 2.0 * h; tkm_cpu_ref_forward(&cref, x, NULL, 0); f_p2 = scalar_loss_dot(cref.acts[last_nid], cot, x_len);
            cref.cond_vec[idx] = orig + 1.0 * h; tkm_cpu_ref_forward(&cref, x, NULL, 0); f_p1 = scalar_loss_dot(cref.acts[last_nid], cot, x_len);
            cref.cond_vec[idx] = orig - 1.0 * h; tkm_cpu_ref_forward(&cref, x, NULL, 0); f_m1 = scalar_loss_dot(cref.acts[last_nid], cot, x_len);
            cref.cond_vec[idx] = orig - 2.0 * h; tkm_cpu_ref_forward(&cref, x, NULL, 0); f_m2 = scalar_loss_dot(cref.acts[last_nid], cot, x_len);
            cref.cond_vec[idx] = orig;
            double num = (-f_p2 + 8.0 * f_p1 - 8.0 * f_m1 + f_m2) / (12.0 * h);
            double err = fabs(ana_dc[idx] - num) / fmax(1.0, fmax(fabs(ana_dc[idx]), fabs(num)));
            max_rel = tkm_audit_max_error(max_rel, err);
        }
        int fail = !(max_rel < 1e-9);
        if (verbose || fail) {
            printf("  [Stage-A FP64 4th-Order FD] %-32s | MaxRelErr: %.2e | %s\n",
                   "CondInput External dCond", max_rel, fail ? "FAIL!" : "PASS");
        }
        fails += fail;
        free(x); free(cvec); free(cot); free(ana_dc);
        tkm_cpu_ref_free(&cref);
    }

    /* 5. A zero-probability target has infinite focal loss but a finite
       limiting gradient. Finite differences cannot check this endpoint. */
    {
        tkm_parse_dsl(g, "input: 1x1x2\nflow:\n  s: SoftmaxFocal(2.0)", 1);
        tkm_infer_shapes(g);
        TkmCpuRef cref;
        tkm_cpu_ref_init(&cref, g);
        const double logits[] = {0.0, -INFINITY};
        const uint8_t label = 1;
        double loss = tkm_cpu_ref_forward(&cref, logits, &label, 0);
        tkm_cpu_ref_backward(&cref, &label, NULL);
        const double *dx = cref.grads[0];
        if (loss != INFINITY || dx[0] != 1.0 || dx[1] != -1.0) {
            printf("  [SoftmaxFocal FAIL] target=-inf loss=%g dx=(%g,%g)\n", loss, dx[0], dx[1]);
            ++fails;
        }
        tkm_cpu_ref_free(&cref);
    }

    TKM_AUDIT_REQUIRE(tkm_get_spec_count() == count);
    int single = 0, composite = 0, meta = 0, coord = 0, absent = 0;
    for (int sid = 0; sid < count; ++sid) {
        const TkmOpSpec *spec = tkm_find_spec_by_index(sid);
        const FdCoverage *c = &coverage[sid];
        const char *kind;
        if (spec->cat == CAT_META) { ++meta; kind = "meta"; }
        else if (spec->cat == CAT_COORD) { ++coord; kind = "coord"; }
        else if (c->single) { ++single; kind = "single"; }
        else if (c->composite) { ++composite; kind = "composite"; }
        else { ++absent; kind = "absent"; }
        if (verbose)
            printf("  [FD64 row] %s %s single=%d composite=%d\n", spec->dsl_name, kind,
                   c->single, c->composite);
    }
    printf("  [FD64 inventory] registered=%d single=%d composite_only=%d coord=%d meta=%d absent=%d\n",
           count, single, composite, coord, meta, absent);
    if (!single || !composite) ++fails;
    free(coverage);
    tkm_graph_free(g);
    free(g);
    return fails;
}
