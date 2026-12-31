// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/*
 * src/tkm_codegen.c -- 100% Table-Driven NVRTC Codegen
 *   Supports Sub-Warp, Multi-Warp & Multi-Chunk Block Reductions, Centered Variance,
 *   Per-Head QKNorm State, Register Micro-Replay (incl. Add/Mul/Drop), and Standalone RoPE/Mul.
 */
#include "tkm.h"
#include "tkm_formula.h"
#include "tkm_jit_attention.h"
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <ctype.h>

#define TKM_ROWS_PER_CTA 16

typedef struct {
    char  *buf;
    size_t len;
    size_t cap;
    int    oom;
} StrBuf;

static void sb_init(StrBuf *sb) {
    sb->cap = 16384;
    sb->len = 0;
    sb->oom = 0;
    sb->buf = (char*)malloc(sb->cap);
    if (sb->buf) {
        sb->buf[0] = '\0';
    } else {
        sb->cap = 0;
        sb->oom = 1;
    }
}

/* Emit FP32 constants with %.9ef: fixed decimal places can round small
   positive parameters (notably normalization epsilon) to literal zero. */
static void sb_printf(StrBuf *sb, const char *fmt, ...) {
    if (!sb || sb->oom || !sb->buf) return;
    va_list ap;
    va_start(ap, fmt);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need < 0) {
        sb->oom = 1;
        return;
    }
    size_t un = (size_t)need;
    if (un > SIZE_MAX - sb->len - 1) {
        sb->oom = 1;
        return;
    }
    while (sb->len + un + 1 > sb->cap) {
        if (sb->cap > SIZE_MAX / 2) {
            sb->oom = 1;
            return;
        }
        size_t ncap = sb->cap * 2;
        char *nb = (char*)realloc(sb->buf, ncap);
        if (!nb) {
            sb->oom = 1;
            return;
        }
        sb->buf = nb;
        sb->cap = ncap;
    }
    va_start(ap, fmt);
    vsnprintf(sb->buf + sb->len, un + 1, fmt, ap);
    va_end(ap);
    sb->len += un;
}

static void emit_compute_rope_pos(StrBuf *sb, const TkmNode *n, int slot, int seq_len, int hd_override, const char *indent) {
    int hd = hd_override > 0 ? hd_override : (n->head_dim > 0 ? n->head_dim : 64);
    if (n->rope_2d) {
        int rH = (n->H > 0) ? n->H : 1;
        int rW = (n->W > 0) ? n->W : 1;
        int qtr = (hd / 4 > 0) ? (hd / 4) : 1;
        sb_printf(sb, "%s(void)pos_off_s%d;\n", indent, slot);
        sb_printf(sb, "%sint s_local = row %% %d;\n", indent, rH * rW);
        sb_printf(sb, "%sint py = s_local / %d, px = s_local %% %d;\n", indent, rW, rW);
        sb_printf(sb, "%sint pos = (lane < %d) ? py : px;\n", indent, qtr);
        sb_printf(sb, "%sint lane_2d = (lane < %d) ? lane : (lane - %d);\n", indent, qtr, qtr);
        return;
    }
    int rseq = (seq_len > 0) ? seq_len : 1;
    sb_printf(sb, "%sint s_local = row %% %d;\n", indent, rseq);
    sb_printf(sb, "%sint b_idx = row / %d;\n", indent, rseq);
    sb_printf(sb, "%sint base_pos = pos_off_s%d[0];\n", indent, slot);
    sb_printf(sb, "%sint pos = (base_pos < 0) ? pos_off_s%d[1 + row] : (base_pos + s_local); (void)b_idx;\n", indent, slot);
    if (n->mrope_sections[0] > 0) {
        int t0 = n->mrope_sections[0];
        int t1 = t0 + n->mrope_sections[1];
        sb_printf(sb,
            "%sif (mrope_pos_s%d[0] != 0) {\n"
            "%s    int m_stride = mrope_pos_s%d[1];\n"
            "%s    int m_len    = mrope_pos_s%d[2];\n"
            "%s    int t_idx    = pos;\n"
            "%s    if (t_idx < m_len) {\n"
            "%s        const int *thw = &mrope_pos_s%d[4 + (b_idx * m_stride + t_idx) * 3];\n"
            "%s        pos = (lane < %d) ? thw[0] : ((lane < %d) ? thw[1] : thw[2]);\n"
            "%s    } else if (m_len > 0) {\n"
            "%s        const int *last = &mrope_pos_s%d[4 + (b_idx * m_stride + (m_len - 1)) * 3];\n"
            "%s        int mx = (last[0] > last[1]) ? last[0] : last[1];\n"
            "%s        if (last[2] > mx) mx = last[2];\n"
            "%s        pos = mx + (t_idx - m_len + 1);\n"
            "%s    }\n"
            "%s}\n",
            indent, slot,
            indent, slot,
            indent, slot,
            indent,
            indent,
            indent, slot,
            indent, t0, t1,
            indent,
            indent, slot,
            indent,
            indent,
            indent,
            indent,
            indent);
    }
}

static void emit_rope_rotation(StrBuf *sb, const TkmNode *n, int hd_override,
                               const char *dst_var, const char *src_var, int inverse) {
    int hd = hd_override > 0 ? hd_override : (n->head_dim > 0 ? n->head_dim : 64);
    int freq_hd = n->rope_2d ? (hd / 2 > 0 ? hd / 2 : 1) : hd;
    const char *lane_var = n->rope_2d ? "lane_2d" : "lane";
    float theta = n->rope_theta > 0.0f ? n->rope_theta : 10000.0f;
    sb_printf(sb, "                float inv_freq = __expf(-logf(%.9ef) * (2.0f * (float)%s) / %d.0f);\n",
              theta, lane_var, freq_hd);
    if (n->rope_scale > 1.0f) {
        sb_printf(sb,
                  "                float wavelen = 6.283185307179586f / inv_freq;\n"
                  "                float low_wavelen = %.9ef / %.9ef;\n"
                  "                float high_wavelen = %.9ef / %.9ef;\n"
                  "                if (wavelen > low_wavelen) inv_freq /= %.9ef;\n"
                  "                else if (wavelen >= high_wavelen) {\n"
                  "                    float smooth = (%.9ef / wavelen - %.9ef) / (%.9ef - %.9ef);\n"
                  "                    inv_freq *= 1.0f - smooth * (1.0f - 1.0f / %.9ef);\n"
                  "                }\n",
                  n->rope_original_context_length, n->rope_low_freq_factor,
                  n->rope_original_context_length, n->rope_high_freq_factor,
                  n->rope_scale, n->rope_original_context_length,
                  n->rope_low_freq_factor, n->rope_high_freq_factor,
                  n->rope_low_freq_factor, n->rope_scale);
    }
    sb_printf(sb, "                float freq = (float)pos * inv_freq;\n");
    sb_printf(sb, "                float sf, cf; __sincosf(freq, &sf, &cf);\n");
    if (inverse) {
        sb_printf(sb, "                %s = make_float2(%s.x * cf + %s.y * sf, -%s.x * sf + %s.y * cf);\n",
                  dst_var, src_var, src_var, src_var, src_var);
    } else {
        sb_printf(sb, "                %s = make_float2(%s.x * cf - %s.y * sf, %s.x * sf + %s.y * cf);\n",
                  dst_var, src_var, src_var, src_var, src_var);
    }
}

static const char *cuda_math_name(const char *name) {
    if (!strcmp(name, "exp")) return "expf";
    if (!strcmp(name, "log") || !strcmp(name, "ln")) return "logf";
    if (!strcmp(name, "log1p")) return "log1pf";
    if (!strcmp(name, "sqrt")) return "sqrtf";
    if (!strcmp(name, "sin")) return "sinf";
    if (!strcmp(name, "cos")) return "cosf";
    if (!strcmp(name, "tanh")) return "tanhf";
    if (!strcmp(name, "erf")) return "erff";
    if (!strcmp(name, "atan")) return "atanf";
    if (!strcmp(name, "abs")) return "fabsf";
    if (!strcmp(name, "max")) return "fmaxf";
    if (!strcmp(name, "min")) return "fminf";
    if (!strcmp(name, "pow")) return "powf";
    return name;
}

static void emit_math_expr(StrBuf *sb, const char *expr, const char *x_name, const char *w_name) {
    const char *p = expr;
    while (*p) {
        if (isalpha((unsigned char)*p) || *p == '_') {
            char name[32];
            int len = 0;
            while ((isalnum((unsigned char)*p) || *p == '_') && len < (int)sizeof(name) - 1) {
                name[len++] = *p++;
            }
            name[len] = '\0';
            if (!strcmp(name, "x")) sb_printf(sb, "(%s)", x_name);
            else if (w_name && !strcmp(name, "w")) sb_printf(sb, "(%s)", w_name);
            else if (!strcmp(name, "pi")) sb_printf(sb, "3.14159265358979323846f");
            else sb_printf(sb, "%s", cuda_math_name(name));
        } else if (isdigit((unsigned char)*p) || (*p == '.' && isdigit((unsigned char)p[1]))) {
            const char *start = p;
            int is_flt = 0;
            while (isdigit((unsigned char)*p) || *p == '.') {
                if (*p == '.') is_flt = 1;
                p++;
            }
            if (*p == 'e' || *p == 'E') {
                is_flt = 1;
                p++;
                if (*p == '+' || *p == '-') p++;
                while (isdigit((unsigned char)*p)) p++;
            }
            sb_printf(sb, "%.*s", (int)(p - start), start);
            if (*p == 'f' || *p == 'F') {
                sb_printf(sb, "%c", *p++);
            } else if (is_flt) {
                sb_printf(sb, "f");
            }
        } else {
            sb_printf(sb, "%c", *p++);
        }
    }
}

static void emit_math_pair(StrBuf *sb, const char *expr, const char *dst,
                           const char *x_name, const char *y_name,
                           const char *wx_name, const char *wy_name, const char *assign) {
    sb_printf(sb, "%s.x %s ", dst, assign);
    emit_math_expr(sb, expr, x_name, wx_name);
    sb_printf(sb, ";\n%s.y %s ", dst, assign);
    emit_math_expr(sb, expr, y_name, wy_name);
    sb_printf(sb, ";");
}

static void emit_sig_bounds(StrBuf *sb, const TkmKernelSig *sig, int min_blocks) {
    sb_printf(sb, "extern \"C\" __global__ __launch_bounds__(%d, %d)\nvoid %s(\n",
              sig->block_x, min_blocks, sig->func_name);
    for (int i = 0; i < sig->num_args; i++) {
        sb_printf(sb, "    %-30s %s%s\n",
                  sig->args[i].c_type, sig->args[i].c_name, (i + 1 < sig->num_args) ? "," : "");
    }
    sb_printf(sb, ") {\n");
}

static void emit_sig(StrBuf *sb, const TkmKernelSig *sig) {
    emit_sig_bounds(sb, sig, 4);
}

static void emit_coord_plasma_group(const TkmGraph *g, const PlasmaGroup *pg, StrBuf *sb, int include_backward) {
    int H = pg->H, W = pg->W, C = pg->C, HW = H * W, HWC = HW * C;
    const char *sampler = pg->use_reflect_border ? "bilinear_sample_nhwc_reflect_h" : "bilinear_sample_nhwc_h";
    int has_color = 0;
    for (int i = 0; i < pg->count; i++) {
        const TkmOpSpec *spec = tkm_find_spec_for_node(g, &g->nodes[pg->node_ids[i]]);
        if (spec && (spec->res_flags & RES_AUG_COLOR)) has_color = 1;
    }

    emit_sig(sb, &pg->fwd_sig);
    sb_printf(sb, "    int img_id = blockIdx.x;\n");
    sb_printf(sb, "    const int H = %d, W = %d, C = %d;\n", H, W, C);
    sb_printf(sb, "    const float cx = %.9ef, cy = %.9ef;\n", (W - 1) * 0.5f, (H - 1) * 0.5f);
    sb_printf(sb, "    const __half* src_img = in_img  + (size_t)img_id * %d;\n", HWC);
    sb_printf(sb, "    __half*       dst_img = out_img + (size_t)img_id * %d;\n", HWC);
    sb_printf(sb, "    uint32_t base_seed = *d_seed;\n");
    sb_printf(sb, "    for (int pix_id = threadIdx.x; pix_id < %d; pix_id += blockDim.x) {\n", HW);
    sb_printf(sb, "        int px = pix_id %% W, py = pix_id / W;\n");
    sb_printf(sb, "        float fx = (float)px, fy = (float)py;\n");

    for (int i = 0; i < pg->count; i++) {
        const TkmNode *n = &g->nodes[pg->node_ids[i]];
        const TkmOpSpec *spec = tkm_find_spec_for_node(g, n);
        if (!spec || (spec->res_flags & (RES_AUG_PIXEL | RES_AUG_COLOR)) || n->op == OP_BORDER_REFLECT) continue;
        const char *rng_s = tkm_rng_struct_name(n->rng_type);
        sb_printf(sb, "        { // [Coord Brick #%d: %s]\n", n->id, spec->dsl_name);
        sb_printf(sb, "          const float fval = %.9ef, fval2 = %.9ef; (void)fval; (void)fval2;\n", n->fval, n->fval2);
        sb_printf(sb, "          %s img_rng; rng_init(&img_rng, base_seed ^ %du, (uint32_t)img_id);\n", rng_s, n->id * 19937 + 1);
        sb_printf(sb, "          %s\n        }\n", spec->fwd_cuda);
    }

    if (has_color) {
        sb_printf(sb, "        float pix[3];\n");
        sb_printf(sb, "        for (int ch = 0; ch < 3; ch++) pix[ch] = %s(src_img, fx, fy, ch, H, W, C);\n", sampler);
        for (int i = 0; i < pg->count; i++) {
            const TkmNode *n = &g->nodes[pg->node_ids[i]];
            const TkmOpSpec *spec = tkm_find_spec_for_node(g, n);
            if (!spec || !(spec->res_flags & (RES_AUG_PIXEL | RES_AUG_COLOR))) continue;
            const char *rng_s = tkm_rng_struct_name(n->rng_type);
            if (spec->res_flags & RES_AUG_COLOR) {
                sb_printf(sb, "        { // [Color Brick #%d: %s]\n", n->id, spec->dsl_name);
                sb_printf(sb, "          float3 rgb = make_float3(pix[0], pix[1], pix[2]);\n");
                sb_printf(sb, "          const float fval = %.9ef, fval2 = %.9ef;\n", n->fval, n->fval2);
                sb_printf(sb, "          %s img_rng; rng_init(&img_rng, base_seed ^ %du, (uint32_t)img_id);\n", rng_s, n->id * 19937 + 1);
                sb_printf(sb, "          (void)fval; (void)fval2; (void)img_rng;\n");
                sb_printf(sb, "          %s\n", spec->fwd_cuda);
                sb_printf(sb, "          pix[0] = rgb.x; pix[1] = rgb.y; pix[2] = rgb.z;\n        }\n");
            } else {
                sb_printf(sb, "        for (int ch = 0; ch < 3; ch++) {\n");
                sb_printf(sb, "          float val = pix[ch];\n");
                sb_printf(sb, "          { // [Pixel Brick #%d: %s]\n", n->id, spec->dsl_name);
                sb_printf(sb, "            const float fval = %.9ef, fval2 = %.9ef;\n", n->fval, n->fval2);
                sb_printf(sb, "            %s img_rng; rng_init(&img_rng, base_seed ^ %du, (uint32_t)img_id);\n", rng_s, n->id * 19937 + 1);
                sb_printf(sb, "            %s pix_rng; rng_init(&pix_rng, base_seed ^ %du, (uint32_t)((img_id * %d + pix_id) * 3 + ch));\n", rng_s, n->id * 31337 + 7, HW);
                sb_printf(sb, "            (void)fval; (void)fval2; (void)img_rng; (void)pix_rng;\n");
                sb_printf(sb, "            %s\n          }\n", spec->fwd_cuda);
                sb_printf(sb, "          pix[ch] = val;\n        }\n");
            }
        }
        sb_printf(sb, "        for (int ch = 0; ch < 3; ch++) dst_img[pix_id * 3 + ch] = __float2half(pix[ch]);\n");
    } else {
        sb_printf(sb, "        for (int ch = 0; ch < C; ch++) {\n");
        sb_printf(sb, "            float val = %s(src_img, fx, fy, ch, H, W, C);\n", sampler);
        for (int i = 0; i < pg->count; i++) {
            const TkmNode *n = &g->nodes[pg->node_ids[i]];
            const TkmOpSpec *spec = tkm_find_spec_for_node(g, n);
            if (!spec || !(spec->res_flags & RES_AUG_PIXEL)) continue;
            const char *rng_s = tkm_rng_struct_name(n->rng_type);
            sb_printf(sb, "            { // [Pixel Brick #%d: %s]\n", n->id, spec->dsl_name);
            sb_printf(sb, "              const float fval = %.9ef, fval2 = %.9ef;\n", n->fval, n->fval2);
            sb_printf(sb, "              %s img_rng; rng_init(&img_rng, base_seed ^ %du, (uint32_t)img_id);\n", rng_s, n->id * 19937 + 1);
            sb_printf(sb, "              %s pix_rng; rng_init(&pix_rng, base_seed ^ %du, (uint32_t)((img_id * %d + pix_id) * C + ch));\n",
                      rng_s, n->id * 31337 + 7, HW);
            sb_printf(sb, "              (void)fval; (void)fval2; (void)img_rng; (void)pix_rng;\n");
            sb_printf(sb, "              %s\n            }\n", spec->fwd_cuda);
        }
        sb_printf(sb, "            dst_img[pix_id * C + ch] = __float2half(val);\n");
        sb_printf(sb, "        }\n");
    }
    sb_printf(sb, "    }\n}\n\n");

    if (!include_backward) return;
    sb_printf(sb, "#ifndef TKM_INFER_ONLY\n");
    emit_sig(sb, &pg->bwd_sig);
    sb_printf(sb, "    int img_id = blockIdx.x;\n");
    sb_printf(sb, "    for (int idx = threadIdx.x; idx < %d; idx += blockDim.x) {\n", HWC);
    sb_printf(sb, "        size_t off = (size_t)img_id * %d + idx;\n", HWC);
    sb_printf(sb, "        din_img[off] = __float2half(__half2float(din_img[off]) + __half2float(dout_img[off]));\n    }\n}\n#endif\n\n");
}

/* A 256-thread CTA processes 16 rows per tile. Groups have a stable
   (head, channel-pair) assignment so dX and dGamma can share the
   normalized input and incoming gradient. For a single head the
   group is a full warp. Otherwise both halves of a warp always see
   the same row, including at the tail. */
static void emit_qknorm_folded_bwd(StrBuf *sb, int hd, int heads, int rows) {
    const int width = hd < 32 && heads > 1 ? 16 : 32;
    const int groups = 256 / width;
    sb_printf(sb,
        "    const int width = %d, groups = %d;\n"
        "    const int pairs = %d, heads = %d;\n"
        "    const size_t rows = %d, tile = %d;\n"
        "    int group = threadIdx.x / width, col = threadIdx.x %% width;\n"
        "    int head = group %% heads;\n"
        "    int k = head*pairs + col;\n"
        "    float2 dw = make_float2(0.f, 0.f);\n"
        "    float2 w = make_float2(0.f, 0.f);\n"
        "    if (col < pairs) w = w_vec_s0[k];\n"
        "    for (size_t first = blockIdx.x*tile; first < rows; first += gridDim.x*tile) {\n"
        "        #pragma unroll\n"
        "        for (int r = 0; r < (int)tile; r += groups/heads) {\n"
        "            size_t row = first + r + group/heads;\n"
        "            if (row >= rows) continue;\n"
        "            size_t stat = row * heads + head;\n"
        "            size_t i = stat * pairs + col;\n"
        "            float2 x = make_float2(0.f, 0.f), dy = x;\n"
        "            if (col < pairs) {\n"
        "                x = __half22float2(save_xhat_s0[i]);\n"
        "                dy = __half22float2(dout_0[i]);\n"
        "                dw.x += dy.x*x.x; dw.y += dy.y*x.y;\n"
        "            }\n"
        "            float sum = dy.x*w.x*x.x + dy.y*w.y*x.y;\n"
        "            float m = subwarp_reduce_sum(sum, width/2) / %d.0f;\n"
        "            if (col < pairs) {\n"
        "                float inv = save_istd_s0[stat];\n"
        "                float2 prev = __half22float2(din_0[i]);\n"
        "                din_0[i] = __floats2half2_rn(prev.x+inv*(dy.x*w.x-x.x*m), prev.y+inv*(dy.y*w.y-x.y*m));\n"
        "            }\n"
        "        }\n"
        "    }\n", width, groups, hd / 2, heads, rows, TKM_ROWS_PER_CTA, hd);
    if (heads < groups) {
        sb_printf(sb,
            "    __shared__ float2 partial[256];\n"
            "    partial[threadIdx.x] = dw;\n"
            "    __syncthreads();\n"
            "    if (group < heads && col < pairs) {\n"
            "        #pragma unroll\n"
            "        for (int w = heads; w < groups; w += heads) {\n"
            "            float2 v = partial[width*(group+w)+col];\n"
            "            dw.x += v.x; dw.y += v.y;\n"
            "        }\n");
    } else {
        sb_printf(sb, "    if (col < pairs) {\n");
    }
    sb_printf(sb,
        "        atomicAdd(&dw_vec_s0[2*k], dw.x);\n"
        "        atomicAdd(&dw_vec_s0[2*k+1], dw.y);\n"
        "    }\n");
}

/* The general path uses one warp per (row, head), including lanes
   without a pair in the last iteration. Both paths use 256 threads. */
static void emit_qknorm_generic(const PlasmaGroup *pg, StrBuf *sb, int backward,
                                int rows, int hd, float eps) {
    const int heads = pg->C / hd;
    for (int bwd = 0; bwd <= (backward != 0); ++bwd) {
        if (bwd) sb_printf(sb, "#ifndef TKM_INFER_ONLY\n");
        emit_sig(sb, bwd ? &pg->bwd_sig : &pg->fwd_sig);
        // A single tile may expose the latency of a full warp per head.
        const int short_wide = hd > 32 && heads >= 4 && rows <= TKM_ROWS_PER_CTA;
        if (bwd && !short_wide && heads > 0 && 8 % heads == 0 && hd > 16 && hd < 64) {
            emit_qknorm_folded_bwd(sb, hd, heads, rows);
            sb_printf(sb, "}\n#endif\n\n");
            continue;
        }
        sb_printf(sb,
            "    const int pairs = %d, heads = %d;\n"
            "    int lane = threadIdx.x & 31;\n"
            "    const size_t rows = %d, tile = %d, work = %lluULL;\n",
            hd / 2, heads, rows, TKM_ROWS_PER_CTA, (unsigned long long)TKM_ROWS_PER_CTA * heads);
        if (bwd) {
            /* One thread owns a gamma pair across this CTA's tiles. Keep
               accumulator storage constant even for arbitrary head widths. */
            sb_printf(sb,
                "    for (int k = threadIdx.x; k < heads*pairs; k += 256) {\n"
                "        float2 dw = make_float2(0.f,0.f);\n"
                "        for (size_t first = blockIdx.x*tile; first < rows; first += gridDim.x*tile) {\n"
                "            for (size_t r = first; r < first+tile && r < rows; ++r) {\n"
                "                size_t i = (size_t)r*heads*pairs+k;\n"
                "                float2 x = __half22float2(save_xhat_s0[i]);\n"
                "                float2 dy = __half22float2(dout_0[i]);\n"
                "                dw.x += dy.x*x.x; dw.y += dy.y*x.y;\n"
                "            }\n"
                "        }\n"
                "        atomicAdd(&dw_vec_s0[2*k], dw.x);\n"
                "        atomicAdd(&dw_vec_s0[2*k+1], dw.y);\n"
                "    }\n");
        }
        sb_printf(sb,
            "    for (size_t first = blockIdx.x*tile; first < rows; first += gridDim.x*tile) {\n"
            "      for (size_t t = threadIdx.x / 32; t < work; t += 8) {\n"
            "        size_t row = first + t / heads;\n"
            "        if (row >= rows) break;\n"
            "        int head = (int)(t %% heads);\n"
            "        size_t stat = (size_t)row * heads + head;\n"
            "        size_t base = stat * pairs;\n"
            "        float sum = 0.0f;\n"
            "        for (int j = lane; j < pairs; j += 32) {\n");
        if (!bwd) {
            sb_printf(sb,
                "            float2 v = __half22float2(in_0[base+j]);\n"
                "            sum += v.x*v.x + v.y*v.y;\n"
                "        }\n"
                "        float inv = rsqrtf(subwarp_reduce_sum(sum,16) / %d.0f + %.9ef);\n"
                "        if (!lane) save_istd_s0[stat] = inv;\n"
                "        for (int j = lane; j < pairs; j += 32) {\n"
                "            float2 v = __half22float2(in_0[base+j]);\n"
                "            float2 w = w_vec_s0[head*pairs+j];\n"
                "            float2 x = make_float2(v.x*inv, v.y*inv);\n"
                "            save_xhat_s0[base+j] = __float22half2_rn(x);\n"
                "            out_0[base+j] = __floats2half2_rn(x.x*w.x, x.y*w.y);\n", hd, eps);
        } else {
            sb_printf(sb,
                "            int k = head*pairs+j;\n"
                "            float2 x = __half22float2(save_xhat_s0[base+j]);\n"
                "            float2 dy = __half22float2(dout_0[base+j]);\n"
                "            float2 w = w_vec_s0[k];\n"
                "            sum += dy.x*w.x*x.x + dy.y*w.y*x.y;\n"
                "        }\n"
                "        float m = subwarp_reduce_sum(sum,16) / %d.0f;\n"
                "        float inv = save_istd_s0[stat];\n"
                "        for (int j = lane; j < pairs; j += 32) {\n"
                "            float2 x = __half22float2(save_xhat_s0[base+j]);\n"
                "            float2 dy = __half22float2(dout_0[base+j]);\n"
                "            float2 w = w_vec_s0[head*pairs+j];\n"
                "            float2 prev = __half22float2(din_0[base+j]);\n"
                "            din_0[base+j] = __floats2half2_rn(prev.x+inv*(dy.x*w.x-x.x*m), prev.y+inv*(dy.y*w.y-x.y*m));\n", hd);
        }
        sb_printf(sb, "        }\n      }\n    }\n}\n\n");
        if (bwd) sb_printf(sb, "#endif\n");
    }
}

static void emit_qkv_prep_plasma_group(const TkmGraph *g, const PlasmaGroup *pg, StrBuf *sb, int include_backward) {
    const TkmNode *n = &g->nodes[pg->node_ids[0]];
    const int slot = 0;
    int rows = g->batch_size * pg->H * pg->W;
    int seq_len = pg->H * pg->W;
    int C2 = pg->C / 2;
    int is_fused_qkv = (n->q_c > 0);
    int has_bias = is_fused_qkv && !n->no_bias;
    int qk_c2 = is_fused_qkv ? ((n->q_c + n->k_c) / 2) : C2;
    int has_qkn = is_fused_qkv ? n->has_qknorm : 1;
    int has_rp  = is_fused_qkv ? n->has_rope   : 0;
    float eps_val = (n->fval > 0.0f) ? n->fval : 1e-5f;
    int hd = (n->head_dim > 0) ? n->head_dim : 64;
    int hd2 = hd / 2;
    int is_pow2_hd2 = (hd2 > 0) && ((hd2 & (hd2 - 1)) == 0);
    if (!is_fused_qkv && (!is_pow2_hd2 || hd2 > 64 || hd2 == 1)) {
        emit_qknorm_generic(pg, sb, include_backward, rows, hd, eps_val);
        return;
    }
    int num_qk_heads = (qk_c2 > 0 && hd2 > 0) ? (qk_c2 / hd2) : 1;
    if (num_qk_heads < 1) num_qk_heads = 1;
    int shfl_span = (hd2 <= 32) ? (hd2 / 2) : 16;
    if (shfl_span < 1) shfl_span = 1;
    int aligned_c2 = ((C2 + 255) / 256) * 256;

    emit_sig(sb, &pg->fwd_sig);
    if (has_qkn && hd2 == 64) {
        sb_printf(sb, "    __shared__ float s_qkn_w[8];\n");
    }
    sb_printf(sb, "    int base_row = blockIdx.x * %d;\n", TKM_ROWS_PER_CTA);
    sb_printf(sb, "    for (int tid = threadIdx.x; tid < %d; tid += 256) {\n", aligned_c2);
    sb_printf(sb, "        int active_c = (tid < %d);\n", C2);
    if (has_bias) {
        sb_printf(sb, "        float2 b = active_c ? b_vec_s%d[tid] : make_float2(0.f, 0.f);\n", slot);
    }
    if (has_qkn) {
        sb_printf(sb, "        float2 gm = (active_c && tid < %d) ? w_vec_s%d[tid] : make_float2(1.f, 1.f);\n", qk_c2, slot);
    }
    sb_printf(sb, "        for (int r = 0; r < %d; r++) {\n", TKM_ROWS_PER_CTA);
    sb_printf(sb, "            int row = base_row + r;\n");
    sb_printf(sb, "            int active = active_c && (row < %d);\n", rows);
    sb_printf(sb, "            int idx2 = row * %d + tid;\n", C2);
    sb_printf(sb, "            float2 v = active ? __half22float2(__ldg(&in_0[idx2])) : make_float2(0.f, 0.f);\n");
    if (has_bias) {
        sb_printf(sb, "            v.x += b.x; v.y += b.y;\n");
    }
    if (has_qkn) {
        if (hd2 == 64) {
            sb_printf(sb, "            float local_sq = (active && tid < %d) ? (v.x * v.x + v.y * v.y) : 0.f;\n", qk_c2);
            sb_printf(sb, "            float sq = subwarp_reduce_sum(local_sq, 16);\n");
            sb_printf(sb, "            if ((threadIdx.x & 31) == 0) s_qkn_w[threadIdx.x >> 5] = sq;\n");
            sb_printf(sb, "            __syncthreads();\n");
            sb_printf(sb, "            sq = s_qkn_w[(threadIdx.x >> 5) & ~1] + s_qkn_w[(threadIdx.x >> 5) | 1];\n");
            sb_printf(sb, "            __syncthreads();\n");
        } else {
            sb_printf(sb, "            float sq = subwarp_reduce_sum(v.x * v.x + v.y * v.y, %d);\n", shfl_span);
        }
        sb_printf(sb, "            float istd = rsqrtf(sq * %.9ef + %.9ef);\n", 1.0f / (float)hd, eps_val);
        sb_printf(sb, "            if (active && tid < %d) {\n", qk_c2);
        sb_printf(sb, "                float2 xh = make_float2(v.x * istd, v.y * istd);\n");
        sb_printf(sb, "                save_xhat_s%d[idx2] = __float22half2_rn(xh);\n", slot);
        if (is_pow2_hd2)
            sb_printf(sb, "                if ((tid & %d) == 0) save_istd_s%d[row * %d + (tid / %d)] = istd;\n",
                      hd2 - 1, slot, num_qk_heads, hd2);
        else
            sb_printf(sb, "                if ((tid %% %d) == 0) save_istd_s%d[row * %d + (tid / %d)] = istd;\n",
                      hd2, slot, num_qk_heads, hd2);
        sb_printf(sb, "                v = make_float2(xh.x * gm.x, xh.y * gm.y);\n            }\n");
    }
    if (has_rp) {
        sb_printf(sb, "            if (active && tid < %d) {\n", qk_c2);
        if (is_pow2_hd2) sb_printf(sb, "                int lane = tid & %d;\n", hd2 - 1);
        else             sb_printf(sb, "                int lane = tid %% %d;\n", hd2);
        emit_compute_rope_pos(sb, n, slot, seq_len, hd, "                ");
        emit_rope_rotation(sb, n, hd, "v", "v", 0);
        sb_printf(sb, "            }\n");
    }
    sb_printf(sb, "            if (active) out_0[idx2] = __float22half2_rn(v);\n        }\n    }\n}\n\n");

    if (!include_backward) return;
    sb_printf(sb, "#ifndef TKM_INFER_ONLY\n");
    emit_sig(sb, &pg->bwd_sig);
    if (has_qkn && hd2 == 64) {
        sb_printf(sb, "    __shared__ float s_qkn_w[8];\n");
    }
    sb_printf(sb, "    int base_row = blockIdx.x * %d; (void)replay_in_0;\n", TKM_ROWS_PER_CTA);
    if (has_bias) sb_printf(sb, "    (void)b_vec_s%d;\n", slot);
    sb_printf(sb, "    for (int tid = threadIdx.x; tid < %d; tid += 256) {\n", aligned_c2);
    sb_printf(sb, "        int active_c = (tid < %d);\n", C2);
    sb_printf(sb, "        float2 acc_dw = make_float2(0.f, 0.f), acc_db = make_float2(0.f, 0.f); (void)acc_dw; (void)acc_db;\n");
    if (has_qkn) {
        sb_printf(sb, "        float2 gm = (active_c && tid < %d) ? w_vec_s%d[tid] : make_float2(1.f, 1.f);\n", qk_c2, slot);
    }
    sb_printf(sb, "        for (int r = 0; r < %d; r++) {\n", TKM_ROWS_PER_CTA);
    sb_printf(sb, "            int row = base_row + r;\n");
    sb_printf(sb, "            int active = active_c && (row < %d);\n", rows);
    sb_printf(sb, "            int idx2 = row * %d + tid;\n", C2);
    sb_printf(sb, "            float2 dy = active ? __half22float2(__ldg(&dout_0[idx2])) : make_float2(0.f, 0.f);\n");
    if (has_rp) {
        sb_printf(sb, "            if (active && tid < %d) {\n", qk_c2);
        if (is_pow2_hd2) sb_printf(sb, "                int lane = tid & %d;\n", hd2 - 1);
        else             sb_printf(sb, "                int lane = tid %% %d;\n", hd2);
        emit_compute_rope_pos(sb, n, slot, seq_len, hd, "                ");
        emit_rope_rotation(sb, n, hd, "dy", "dy", 1);
        sb_printf(sb, "            }\n");
    }
    if (has_qkn) {
        sb_printf(sb, "            float2 xh = (active && tid < %d) ? __half22float2(__ldg(&save_xhat_s%d[idx2])) : make_float2(0.f, 0.f);\n", qk_c2, slot);
        sb_printf(sb, "            if (active && tid < %d) { acc_dw.x += dy.x * xh.x; acc_dw.y += dy.y * xh.y; }\n", qk_c2);
        sb_printf(sb, "            float2 dxh = make_float2(dy.x * gm.x, dy.y * gm.y);\n");
        if (hd2 == 64) {
            sb_printf(sb, "            float local_m2 = (active && tid < %d) ? (dxh.x * xh.x + dxh.y * xh.y) : 0.f;\n", qk_c2);
            sb_printf(sb, "            float m2 = subwarp_reduce_sum(local_m2, 16);\n");
            sb_printf(sb, "            if ((threadIdx.x & 31) == 0) s_qkn_w[threadIdx.x >> 5] = m2;\n");
            sb_printf(sb, "            __syncthreads();\n");
            sb_printf(sb, "            m2 = (s_qkn_w[(threadIdx.x >> 5) & ~1] + s_qkn_w[(threadIdx.x >> 5) | 1]) * %.9ef;\n", 1.0f / (float)hd);
            sb_printf(sb, "            __syncthreads();\n");
        } else {
            sb_printf(sb, "            float m2 = subwarp_reduce_sum(dxh.x * xh.x + dxh.y * xh.y, %d) * %.9ef;\n", shfl_span, 1.0f / (float)hd);
        }
        sb_printf(sb, "            if (active && tid < %d) {\n", qk_c2);
        sb_printf(sb, "                float istd = save_istd_s%d[row * %d + (tid / %d)];\n", slot, num_qk_heads, hd2);
        sb_printf(sb, "                dy = make_float2(istd * (dxh.x - xh.x * m2), istd * (dxh.y - xh.y * m2));\n            }\n");
    }
    sb_printf(sb, "            if (active) {\n");
    if (has_bias) {
        sb_printf(sb, "                acc_db.x += dy.x; acc_db.y += dy.y;\n");
    }
    sb_printf(sb, "                float2 prev = __half22float2(din_0[idx2]);\n"
                  "                din_0[idx2] = __floats2half2_rn(prev.x + dy.x, prev.y + dy.y);\n            }\n        }\n");
    if (has_qkn) {
        sb_printf(sb, "        if (active_c && tid < %d) {\n"
                      "            atomicAdd(&dw_vec_s%d[tid*2+0], acc_dw.x); atomicAdd(&dw_vec_s%d[tid*2+1], acc_dw.y);\n        }\n",
                  qk_c2, slot, slot);
    }
    if (has_bias) {
        sb_printf(sb, "        if (active_c) {\n"
                      "            atomicAdd(&db_vec_s%d[tid*2+0], acc_db.x); atomicAdd(&db_vec_s%d[tid*2+1], acc_db.y);\n        }\n",
                  slot, slot);
    }
    sb_printf(sb, "    }\n}\n#endif\n\n");
}

/* The shorthand formula emitter only binds x and w. Other declared
   input names must be resolved before entering the CUDA scope, where
   names such as tid already refer to kernel locals. */
static int needs_named_input(const TkmOpSpec *spec) {
    return spec->op == OP_USER_FLUID && spec->num_inputs == 1 &&
           spec->num_params > 0 && strcmp(spec->param_names[0], "x") != 0;
}

static void emit_multivar_pair_fwd(StrBuf *sb, const TkmOpSpec *spec,
                                   const char *out_var, const char *in0_var,
                                   const char *in1_var, const char *in2_var,
                                   const char *w_var, const char *indent) {
    const char *vnames[TKM_FORMULA_MAX_VARS];
    char cbuf_x[TKM_FORMULA_MAX_VARS][32];
    char cbuf_y[TKM_FORMULA_MAX_VARS][32];
    const char *cnames_x[TKM_FORMULA_MAX_VARS];
    const char *cnames_y[TKM_FORMULA_MAX_VARS];
    int nv = 0, di = 0;
    const char *ins[3] = { in0_var, in1_var, in2_var };
    for (int i = 0; i < spec->num_params && nv < TKM_FORMULA_MAX_VARS; i++) {
        vnames[nv] = spec->param_names[i];
        if (strcmp(spec->param_names[i], "w") == 0) {
            snprintf(cbuf_x[nv], sizeof(cbuf_x[nv]), "%s.x", w_var ? w_var : "w");
            snprintf(cbuf_y[nv], sizeof(cbuf_y[nv]), "%s.y", w_var ? w_var : "w");
        } else {
            const char *iv = (di < 3 && ins[di]) ? ins[di] : in0_var;
            snprintf(cbuf_x[nv], sizeof(cbuf_x[nv]), "%s.x", iv);
            snprintf(cbuf_y[nv], sizeof(cbuf_y[nv]), "%s.y", iv);
            di++;
        }
        cnames_x[nv] = cbuf_x[nv];
        cnames_y[nv] = cbuf_y[nv];
        nv++;
    }
    char dstx[32], dsty[32];
    snprintf(dstx, sizeof(dstx), "%s.x", out_var);
    snprintf(dsty, sizeof(dsty), "%s.y", out_var);
    const char *exprs[1] = { spec->fwd_expr };
    const char *asgns[1] = { "=" };
    const char *dx_arr[1] = { dstx };
    const char *dy_arr[1] = { dsty };
    char *cx = tkm_formula_emit_cuda_vars_cse(exprs, dx_arr, asgns, 1, vnames, cnames_x, nv, indent);
    char *cy = tkm_formula_emit_cuda_vars_cse(exprs, dy_arr, asgns, 1, vnames, cnames_y, nv, indent);
    if (cx && cy) sb_printf(sb, "%s\n%s\n", cx, cy);
    else sb->oom = 1;  /* Never silently drop a formula. */
    free(cx); free(cy);
}

static void emit_multivar_pair_bwd(StrBuf *sb, const TkmOpSpec *spec,
                                   const char *dy_var,
                                   const char *in0_var, const char *in1_var, const char *in2_var,
                                   const char *din0_var, const char *din1_var, const char *din2_var,
                                   const char *w_var, const char *acc_dw_var,
                                   const char *indent) {
    const char *vnames[TKM_FORMULA_MAX_VARS];
    char cbuf_x[TKM_FORMULA_MAX_VARS][32];
    char cbuf_y[TKM_FORMULA_MAX_VARS][32];
    const char *cnames_x[TKM_FORMULA_MAX_VARS];
    const char *cnames_y[TKM_FORMULA_MAX_VARS];
    int nv = 0, di = 0;
    const char *ins[3] = { in0_var, in1_var, in2_var };
    for (int i = 0; i < spec->num_params && nv < TKM_FORMULA_MAX_VARS; i++) {
        vnames[nv] = spec->param_names[i];
        if (strcmp(spec->param_names[i], "w") == 0) {
            snprintf(cbuf_x[nv], sizeof(cbuf_x[nv]), "%s.x", w_var ? w_var : "w");
            snprintf(cbuf_y[nv], sizeof(cbuf_y[nv]), "%s.y", w_var ? w_var : "w");
        } else {
            const char *iv = (di < 3 && ins[di]) ? ins[di] : in0_var;
            snprintf(cbuf_x[nv], sizeof(cbuf_x[nv]), "%s.x", iv);
            snprintf(cbuf_y[nv], sizeof(cbuf_y[nv]), "%s.y", iv);
            di++;
        }
        cnames_x[nv] = cbuf_x[nv];
        cnames_y[nv] = cbuf_y[nv];
        nv++;
    }
    const char *exprs[4];
    char dstx_b[4][32], dsty_b[4][32], asgx_b[4][32], asgy_b[4][32];
    const char *dstx[4], *dsty[4], *asgx[4], *asgy[4];
    int ns = 0;
    if (acc_dw_var && spec->bwd_w_expr) {
        exprs[ns] = spec->bwd_w_expr;
        snprintf(dstx_b[ns], sizeof(dstx_b[ns]), "%s.x", acc_dw_var);
        snprintf(dsty_b[ns], sizeof(dsty_b[ns]), "%s.y", acc_dw_var);
        snprintf(asgx_b[ns], sizeof(asgx_b[ns]), "+= %s.x *", dy_var);
        snprintf(asgy_b[ns], sizeof(asgy_b[ns]), "+= %s.y *", dy_var);
        dstx[ns] = dstx_b[ns]; dsty[ns] = dsty_b[ns]; asgx[ns] = asgx_b[ns]; asgy[ns] = asgy_b[ns];
        ns++;
    }
    if (din1_var && spec->bwd_input_exprs[1]) {
        exprs[ns] = spec->bwd_input_exprs[1];
        snprintf(dstx_b[ns], sizeof(dstx_b[ns]), "%s.x", din1_var);
        snprintf(dsty_b[ns], sizeof(dsty_b[ns]), "%s.y", din1_var);
        snprintf(asgx_b[ns], sizeof(asgx_b[ns]), "= %s.x *", dy_var);
        snprintf(asgy_b[ns], sizeof(asgy_b[ns]), "= %s.y *", dy_var);
        dstx[ns] = dstx_b[ns]; dsty[ns] = dsty_b[ns]; asgx[ns] = asgx_b[ns]; asgy[ns] = asgy_b[ns];
        ns++;
    }
    if (din2_var && spec->bwd_input_exprs[2]) {
        exprs[ns] = spec->bwd_input_exprs[2];
        snprintf(dstx_b[ns], sizeof(dstx_b[ns]), "%s.x", din2_var);
        snprintf(dsty_b[ns], sizeof(dsty_b[ns]), "%s.y", din2_var);
        snprintf(asgx_b[ns], sizeof(asgx_b[ns]), "= %s.x *", dy_var);
        snprintf(asgy_b[ns], sizeof(asgy_b[ns]), "= %s.y *", dy_var);
        dstx[ns] = dstx_b[ns]; dsty[ns] = dsty_b[ns]; asgx[ns] = asgx_b[ns]; asgy[ns] = asgy_b[ns];
        ns++;
    }
    if (din0_var && spec->bwd_input_exprs[0]) {
        exprs[ns] = spec->bwd_input_exprs[0];
        snprintf(dstx_b[ns], sizeof(dstx_b[ns]), "%s.x", din0_var);
        snprintf(dsty_b[ns], sizeof(dsty_b[ns]), "%s.y", din0_var);
        if (strcmp(din0_var, dy_var) == 0) {
            snprintf(asgx_b[ns], sizeof(asgx_b[ns]), "*=");
            snprintf(asgy_b[ns], sizeof(asgy_b[ns]), "*=");
        } else {
            snprintf(asgx_b[ns], sizeof(asgx_b[ns]), "= %s.x *", dy_var);
            snprintf(asgy_b[ns], sizeof(asgy_b[ns]), "= %s.y *", dy_var);
        }
        dstx[ns] = dstx_b[ns]; dsty[ns] = dsty_b[ns]; asgx[ns] = asgx_b[ns]; asgy[ns] = asgy_b[ns];
        ns++;
    }
    if (ns > 0) {
        char *cx = tkm_formula_emit_cuda_vars_cse(exprs, dstx, asgx, ns, vnames, cnames_x, nv, indent);
        char *cy = tkm_formula_emit_cuda_vars_cse(exprs, dsty, asgy, ns, vnames, cnames_y, nv, indent);
        if (cx && cy) sb_printf(sb, "%s\n%s\n", cx, cy);
        else sb->oom = 1;  /* Never silently drop a formula. */
        free(cx); free(cy);
    }
}

static void emit_node_fwd_pointwise_or_subwarp(const TkmGraph *g, StrBuf *sb, const TkmNode *n, int slot, int pg_C, const char *var_name) {
    const TkmOpSpec *spec = tkm_find_spec_for_node(g, n);
    if (!spec) return;
    if (n->op != OP_ROPE && !(n->op == OP_MUL && n->in1 >= 0) && !spec->fwd_cuda && !spec->fwd_expr) return;
    uint32_t f = spec->res_flags;

    sb_printf(sb, "            { // [Op s%d: %s]\n", slot, spec->dsl_name);
    sb_printf(sb, "              float2 v = %s; const float fval = %.9ef; (void)fval;\n", var_name, n->fval);
    if (f & RES_PARAM_BIAS)   sb_printf(sb, "              const float2* b_vec = b_vec_s%d;\n", slot);
    if (f & RES_PARAM_WEIGHT) sb_printf(sb, "              const float2* w_vec = w_vec_s%d;\n", slot);
    if (f & RES_PARAM_BETA)   sb_printf(sb, "              const float2* beta_vec = beta_vec_s%d;\n", slot);
    if (f & RES_SAVE_ISTD)    sb_printf(sb, "              float* save_istd = save_istd_s%d;\n", slot);
    if (f & RES_SAVE_XHAT)    sb_printf(sb, "              __half2* save_xhat = save_xhat_s%d;\n", slot);
    if (f & RES_SAVE_MASK)    sb_printf(sb, "              uint16_t* save_mask = save_mask_s%d;\n", slot);
    if (f & RES_RNG_SEED) {
        const char *rng_s = tkm_rng_struct_name(n->rng_type);
        sb_printf(sb, "              %s rng; rng_init(&rng, (*d_seed_s%d) ^ %du, (uint32_t)idx2);\n",
                  rng_s, slot, n->id * 19937 + 1);
    }
    if ((f & RES_BRANCH_IN) && n->in1 >= 0)
        sb_printf(sb, "              const __half2* branch_in = branch_in_s%d;\n", slot);
    if ((f & RES_BRANCH_IN) && n->in2 >= 0)
        sb_printf(sb, "              const __half2* branch2_in = branch2_in_s%d;\n", slot);

    if (n->cat == CAT_NORM) {
        if (n->op == OP_RMSNORM || n->op == OP_L2NORM) {
            sb_printf(sb, "              float sq = row_reduce_sum(v.x * v.x + v.y * v.y);\n"
                          "              float istd = rsqrtf(sq * inv_C + fval);\n"
                          "              float2 xh = make_float2(v.x * istd, v.y * istd);\n"
                          "              if (active) {\n"
                          "                  if (tid == 0) save_istd[row] = istd;\n"
                          "                  save_xhat[idx2] = __float22half2_rn(xh);\n");
            if (f & RES_PARAM_WEIGHT)
                sb_printf(sb, "                  float2 gm = w_vec[tid]; v = make_float2(xh.x * gm.x, xh.y * gm.y);\n");
            else
                sb_printf(sb, "                  v = xh;\n");
            sb_printf(sb, "              }\n");
        } else {
            sb_printf(sb, "              float m = row_reduce_sum(v.x + v.y) * inv_C;\n"
                          "              float dx0 = v.x - m, dx1 = v.y - m;\n"
                          "              float vr = row_reduce_sum(dx0 * dx0 + dx1 * dx1) * inv_C;\n"
                          "              float istd = rsqrtf(vr + fval);\n"
                          "              float2 xh = make_float2(dx0 * istd, dx1 * istd);\n"
                          "              if (active) {\n"
                          "                  if (tid == 0) save_istd[row] = istd;\n"
                          "                  save_xhat[idx2] = __float22half2_rn(xh);\n"
                          "                  float2 gm = w_vec[tid], bt = beta_vec[tid];\n"
                          "                  v = make_float2(fmaf(gm.x, xh.x, bt.x), fmaf(gm.y, xh.y, bt.y));\n"
                          "              }\n");
        }
    } else if (n->op == OP_ROPE) {
        int hd = n->head_dim > 0 ? n->head_dim : (pg_C <= 128 ? pg_C : 64);
        int hd2 = hd / 2 > 0 ? hd / 2 : 1;
        int rseq = (n->H * n->W > 0) ? (n->H * n->W) : 1;
        sb_printf(sb, "              if (active) {\n");
        sb_printf(sb, "                int lane = tid %% %d;\n", hd2);
        emit_compute_rope_pos(sb, n, slot, rseq, hd, "                ");
        emit_rope_rotation(sb, n, hd, "v", "v", 0);
        sb_printf(sb, "              }\n");
    } else if (n->op == OP_MUL && n->in1 >= 0) {
        sb_printf(sb, "              if (active) {\n"
                      "                float2 sk = __half22float2(__ldg(&branch_in[idx2]));\n"
                      "                v.x *= sk.x; v.y *= sk.y;\n              }\n");
    } else if (spec->fwd_expr) {
        sb_printf(sb, "              if (active) {\n");
        if (f & RES_PARAM_WEIGHT) {
            sb_printf(sb, "                float2 w = w_vec[tid];\n");
        }
        if (spec->num_inputs >= 2 && n->in1 >= 0) {
            sb_printf(sb, "                float2 sk1 = __half22float2(__ldg(&branch_in[idx2]));\n");
            if (spec->num_inputs >= 3 && n->in2 >= 0) {
                sb_printf(sb, "                float2 sk2 = __half22float2(__ldg(&branch2_in[idx2]));\n");
            }
            emit_multivar_pair_fwd(sb, spec, "v", "v", "sk1",
                                   (spec->num_inputs >= 3 && n->in2 >= 0) ? "sk2" : NULL,
                                   (f & RES_PARAM_WEIGHT) ? "w" : NULL, "                ");
        } else if (needs_named_input(spec)) {
            emit_multivar_pair_fwd(sb, spec, "v", "v", NULL, NULL,
                                   (f & RES_PARAM_WEIGHT) ? "w" : NULL, "                ");
        } else {
            const char *wx = (f & RES_PARAM_WEIGHT) ? "w.x" : NULL;
            const char *wy = (f & RES_PARAM_WEIGHT) ? "w.y" : NULL;
            char *cx = tkm_formula_emit_cuda_cse(spec->fwd_expr, "v.x", "=", "v.x", wx, "                ");
            char *cy = tkm_formula_emit_cuda_cse(spec->fwd_expr, "v.y", "=", "v.y", wy, "                ");
            if (cx && cy) {
                sb_printf(sb, "%s\n%s\n", cx, cy);
            } else {
                sb_printf(sb, "                ");
                emit_math_pair(sb, spec->fwd_expr, "v", "v.x", "v.y", wx, wy, "=");
                sb_printf(sb, "\n");
            }
            free(cx); free(cy);
        }
        sb_printf(sb, "              }\n");
    } else {
        sb_printf(sb, "              if (active) {\n                %s\n              }\n", spec->fwd_cuda);
    }
    sb_printf(sb, "              %s = v;\n            }\n", var_name);
}

static void emit_node_bwd_acc_decl(const TkmGraph *g, StrBuf *sb, const TkmNode *n, int slot, int k_vec) {
    const TkmOpSpec *spec = tkm_find_spec_for_node(g, n);
    if (!spec) return;
    uint32_t f = spec->res_flags;
    if (k_vec > 1) {
        if (f & RES_PARAM_WEIGHT) {
            sb_printf(sb, "        float2 acc_dw_s%d[%d]; for (int k=0;k<%d;k++) acc_dw_s%d[k]=make_float2(0.f,0.f);\n", slot, k_vec, k_vec, slot);
        }
        if (f & RES_PARAM_BETA) {
            sb_printf(sb, "        float2 acc_dbeta_s%d[%d]; for (int k=0;k<%d;k++) acc_dbeta_s%d[k]=make_float2(0.f,0.f);\n", slot, k_vec, k_vec, slot);
        }
        if (f & RES_PARAM_BIAS) {
            sb_printf(sb, "        float2 acc_db_s%d[%d]; for (int k=0;k<%d;k++) acc_db_s%d[k]=make_float2(0.f,0.f);\n", slot, k_vec, k_vec, slot);
        }
    } else {
        if (f & RES_PARAM_WEIGHT) sb_printf(sb, "        float2 acc_dw_s%d = make_float2(0.f, 0.f);\n", slot);
        if (f & RES_PARAM_BETA)   sb_printf(sb, "        float2 acc_dbeta_s%d = make_float2(0.f, 0.f);\n", slot);
        if (f & RES_PARAM_BIAS)   sb_printf(sb, "        float2 acc_db_s%d = make_float2(0.f, 0.f);\n", slot);
    }
}

static void emit_node_bwd_acc_flush(const TkmGraph *g, StrBuf *sb, const TkmNode *n, int slot, int subwarp_mode, int cta_norm_mode, int C2, int k_vec) {
    const TkmOpSpec *spec = tkm_find_spec_for_node(g, n);
    if (!spec) return;
    uint32_t f = spec->res_flags;
    if (!(f & (RES_PARAM_WEIGHT | RES_PARAM_BETA | RES_PARAM_BIAS))) return;

    if (subwarp_mode) {
        int rows_per_blk = 256 / C2;
        if (f & RES_PARAM_WEIGHT) {
            sb_printf(sb, "        { __shared__ float2 s_dw[256]; s_dw[threadIdx.x] = acc_dw_s%d; __syncthreads();\n"
                          "          if (threadIdx.x < %d) {\n"
                          "              float2 s = make_float2(0.f, 0.f);\n"
                          "              for (int r = 0; r < %d; r++) { s.x += s_dw[r*%d+threadIdx.x].x; s.y += s_dw[r*%d+threadIdx.x].y; }\n"
                          "              atomicAdd(&dw_vec_s%d[threadIdx.x*2+0], s.x); atomicAdd(&dw_vec_s%d[threadIdx.x*2+1], s.y);\n"
                          "          } __syncthreads(); }\n", slot, C2, rows_per_blk, C2, C2, slot, slot);
        }
        if (f & RES_PARAM_BETA) {
            sb_printf(sb, "        { __shared__ float2 s_db[256]; s_db[threadIdx.x] = acc_dbeta_s%d; __syncthreads();\n"
                          "          if (threadIdx.x < %d) {\n"
                          "              float2 s = make_float2(0.f, 0.f);\n"
                          "              for (int r = 0; r < %d; r++) { s.x += s_db[r*%d+threadIdx.x].x; s.y += s_db[r*%d+threadIdx.x].y; }\n"
                          "              atomicAdd(&dbeta_vec_s%d[threadIdx.x*2+0], s.x); atomicAdd(&dbeta_vec_s%d[threadIdx.x*2+1], s.y);\n"
                          "          } __syncthreads(); }\n", slot, C2, rows_per_blk, C2, C2, slot, slot);
        }
        if (f & RES_PARAM_BIAS) {
            sb_printf(sb, "        { __shared__ float2 s_b[256]; s_b[threadIdx.x] = acc_db_s%d; __syncthreads();\n"
                          "          if (threadIdx.x < %d) {\n"
                          "              float2 s = make_float2(0.f, 0.f);\n"
                          "              for (int r = 0; r < %d; r++) { s.x += s_b[r*%d+threadIdx.x].x; s.y += s_b[r*%d+threadIdx.x].y; }\n"
                          "              atomicAdd(&db_vec_s%d[threadIdx.x*2+0], s.x); atomicAdd(&db_vec_s%d[threadIdx.x*2+1], s.y);\n"
                          "          } __syncthreads(); }\n", slot, C2, rows_per_blk, C2, C2, slot, slot);
        }
    } else if (cta_norm_mode) {
        if (k_vec > 1) {
            sb_printf(sb, "        for (int k = 0; k < %d; k++) {\n"
                          "            int tid = k * 256 + threadIdx.x;\n"
                          "            if (tid < %d) {\n", k_vec, C2);
            if (f & RES_PARAM_WEIGHT)
                sb_printf(sb, "                atomicAdd(&dw_vec_s%d[tid*2+0], acc_dw_s%d[k].x); atomicAdd(&dw_vec_s%d[tid*2+1], acc_dw_s%d[k].y);\n", slot, slot, slot, slot);
            if (f & RES_PARAM_BETA)
                sb_printf(sb, "                atomicAdd(&dbeta_vec_s%d[tid*2+0], acc_dbeta_s%d[k].x); atomicAdd(&dbeta_vec_s%d[tid*2+1], acc_dbeta_s%d[k].y);\n", slot, slot, slot, slot);
            if (f & RES_PARAM_BIAS)
                sb_printf(sb, "                atomicAdd(&db_vec_s%d[tid*2+0], acc_db_s%d[k].x); atomicAdd(&db_vec_s%d[tid*2+1], acc_db_s%d[k].y);\n", slot, slot, slot, slot);
            sb_printf(sb, "            }\n        }\n");
        } else {
            sb_printf(sb, "        if (threadIdx.x < %d) {\n", C2);
            if (f & RES_PARAM_WEIGHT)
                sb_printf(sb, "            atomicAdd(&dw_vec_s%d[threadIdx.x*2+0], acc_dw_s%d.x); atomicAdd(&dw_vec_s%d[threadIdx.x*2+1], acc_dw_s%d.y);\n", slot, slot, slot, slot);
            if (f & RES_PARAM_BETA)
                sb_printf(sb, "            atomicAdd(&dbeta_vec_s%d[threadIdx.x*2+0], acc_dbeta_s%d.x); atomicAdd(&dbeta_vec_s%d[threadIdx.x*2+1], acc_dbeta_s%d.y);\n", slot, slot, slot, slot);
            if (f & RES_PARAM_BIAS)
                sb_printf(sb, "            atomicAdd(&db_vec_s%d[threadIdx.x*2+0], acc_db_s%d.x); atomicAdd(&db_vec_s%d[threadIdx.x*2+1], acc_db_s%d.y);\n", slot, slot, slot, slot);
            sb_printf(sb, "        }\n");
        }
    } else {
        sb_printf(sb, "        if (tid < %d) {\n", C2);
        if (f & RES_PARAM_WEIGHT)
            sb_printf(sb, "            atomicAdd(&dw_vec_s%d[tid*2+0], acc_dw_s%d.x); atomicAdd(&dw_vec_s%d[tid*2+1], acc_dw_s%d.y);\n", slot, slot, slot, slot);
        if (f & RES_PARAM_BETA)
            sb_printf(sb, "            atomicAdd(&dbeta_vec_s%d[tid*2+0], acc_dbeta_s%d.x); atomicAdd(&dbeta_vec_s%d[tid*2+1], acc_dbeta_s%d.y);\n", slot, slot, slot, slot);
        if (f & RES_PARAM_BIAS)
            sb_printf(sb, "            atomicAdd(&db_vec_s%d[tid*2+0], acc_db_s%d.x); atomicAdd(&db_vec_s%d[tid*2+1], acc_db_s%d.y);\n", slot, slot, slot, slot);
        sb_printf(sb, "        }\n");
    }
}

static void emit_node_bwd_pointwise_or_subwarp(const TkmGraph *g, StrBuf *sb, const TkmNode *n, int slot, int pg_C,
                                               const char *grad_var, const char *pre_var, const char *acc_suffix) {
    const TkmOpSpec *spec = tkm_find_spec_for_node(g, n);
    if (!spec) return;
    if (n->op != OP_ROPE && !(n->op == OP_MUL && n->in1 >= 0) && !spec->bwd_cuda && !spec->bwd_expr) return;
    uint32_t f = spec->res_flags;

    sb_printf(sb, "            { // [Bwd Op s%d: %s]\n", slot, spec->dsl_name);
    sb_printf(sb, "              float2 dy = %s, pre = %s; const float fval = %.9ef; (void)pre; (void)fval;\n", grad_var, pre_var, n->fval);
    if (f & RES_PARAM_BIAS)   sb_printf(sb, "              float2 acc_db = acc_db_s%d%s;\n", slot, acc_suffix);
    if (f & RES_PARAM_WEIGHT) sb_printf(sb, "              const float2* w_vec = w_vec_s%d; float2 acc_dw = acc_dw_s%d%s;\n", slot, slot, acc_suffix);
    if (f & RES_PARAM_BETA)   sb_printf(sb, "              const float2* beta_vec = beta_vec_s%d; float2 acc_dbeta = acc_dbeta_s%d%s; (void)beta_vec;\n", slot, slot, acc_suffix);
    if (f & RES_SAVE_ISTD)    sb_printf(sb, "              const float* save_istd = save_istd_s%d;\n", slot);
    if (f & RES_SAVE_XHAT)    sb_printf(sb, "              const __half2* save_xhat = save_xhat_s%d;\n", slot);
    if (f & RES_SAVE_MASK)    sb_printf(sb, "              const uint16_t* save_mask = save_mask_s%d;\n", slot);
    if ((f & RES_BRANCH_IN) && n->in1 >= 0) {
        sb_printf(sb, "              const __half2* branch_in = branch_in_s%d; (void)branch_in;\n", slot);
        sb_printf(sb, "              __half2* dbranch_out = dbranch_out_s%d;\n", slot);
    }
    if ((f & RES_BRANCH_IN) && n->in2 >= 0) {
        sb_printf(sb, "              const __half2* branch2_in = branch2_in_s%d; (void)branch2_in;\n", slot);
        sb_printf(sb, "              __half2* dbranch2_out = dbranch2_out_s%d;\n", slot);
    }

    if (n->cat == CAT_NORM) {
        sb_printf(sb, "              float2 xh = active ? __half22float2(__ldg(&save_xhat[idx2])) : make_float2(0.f, 0.f);\n");
        if (f & RES_PARAM_WEIGHT) {
            sb_printf(sb, "              float2 gm = active ? w_vec[tid] : make_float2(0.f, 0.f);\n"
                          "              if (active) { acc_dw.x += dy.x * xh.x; acc_dw.y += dy.y * xh.y; }\n");
        } else {
            sb_printf(sb, "              float2 gm = make_float2(1.f, 1.f);\n");
        }
        if (f & RES_PARAM_BETA) {
            sb_printf(sb, "              if (active) { acc_dbeta.x += dy.x; acc_dbeta.y += dy.y; }\n");
        }
        sb_printf(sb, "              float2 dxh = make_float2(dy.x * gm.x, dy.y * gm.y);\n");
        if (n->op == OP_RMSNORM || n->op == OP_L2NORM) {
            sb_printf(sb, "              float m2 = row_reduce_sum(dxh.x * xh.x + dxh.y * xh.y) * inv_C;\n"
                          "              if (active) {\n"
                          "                  float istd = save_istd[row];\n"
                          "                  dy = make_float2(istd * (dxh.x - xh.x * m2), istd * (dxh.y - xh.y * m2));\n"
                          "              }\n");
        } else {
            sb_printf(sb, "              float m1 = row_reduce_sum(dxh.x + dxh.y) * inv_C;\n"
                          "              float m2 = row_reduce_sum(dxh.x * xh.x + dxh.y * xh.y) * inv_C;\n"
                          "              if (active) {\n"
                          "                  float istd = save_istd[row];\n"
                          "                  dy = make_float2(istd * (dxh.x - m1 - xh.x * m2), istd * (dxh.y - m1 - xh.y * m2));\n"
                          "              }\n");
        }
    } else if (n->op == OP_ADD) {
        sb_printf(sb, "              if (active) {\n"
                      "                  float2 p_br = __half22float2(dbranch_out[idx2]);\n"
                      "                  dbranch_out[idx2] = __floats2half2_rn(p_br.x + dy.x, p_br.y + dy.y);\n              }\n");
    } else if (n->op == OP_MUL && n->in1 >= 0) {
        sb_printf(sb, "              if (active) {\n"
                      "                  float2 sk = __half22float2(__ldg(&branch_in[idx2]));\n"
                      "                  float2 p_br = __half22float2(dbranch_out[idx2]);\n"
                      "                  dbranch_out[idx2] = __floats2half2_rn(p_br.x + dy.x * pre.x, p_br.y + dy.y * pre.y);\n"
                      "                  dy.x *= sk.x; dy.y *= sk.y;\n              }\n");
    } else if (n->op == OP_ROPE) {
        int hd = n->head_dim > 0 ? n->head_dim : (pg_C <= 128 ? pg_C : 64);
        int hd2 = hd / 2 > 0 ? hd / 2 : 1;
        int rseq = (n->H * n->W > 0) ? (n->H * n->W) : 1;
        sb_printf(sb, "              if (active) {\n");
        sb_printf(sb, "                int lane = tid %% %d;\n", hd2);
        emit_compute_rope_pos(sb, n, slot, rseq, hd, "                ");
        emit_rope_rotation(sb, n, hd, "dy", "dy", 1);
        sb_printf(sb, "              }\n");
    } else if (spec->bwd_expr) {
        sb_printf(sb, "              if (active) {\n");
        if (spec->num_inputs >= 2 && n->in1 >= 0) {
            sb_printf(sb, "                float2 sk1 = __half22float2(__ldg(&branch_in[idx2]));\n");
            sb_printf(sb, "                float2 db1 = make_float2(0.f, 0.f);\n");
            if (spec->num_inputs >= 3 && n->in2 >= 0) {
                sb_printf(sb, "                float2 sk2 = __half22float2(__ldg(&branch2_in[idx2]));\n");
                sb_printf(sb, "                float2 db2 = make_float2(0.f, 0.f);\n");
            }
            if (f & RES_PARAM_WEIGHT) sb_printf(sb, "                float2 w = w_vec[tid];\n");
            emit_multivar_pair_bwd(sb, spec, "dy", "pre", "sk1",
                                   (spec->num_inputs >= 3 && n->in2 >= 0) ? "sk2" : NULL,
                                   "dy", "db1",
                                   (spec->num_inputs >= 3 && n->in2 >= 0) ? "db2" : NULL,
                                   (f & RES_PARAM_WEIGHT) ? "w" : NULL,
                                   (f & RES_PARAM_WEIGHT) ? "acc_dw" : NULL,
                                   "                ");
            sb_printf(sb, "                float2 p_br1 = __half22float2(dbranch_out[idx2]);\n"
                          "                dbranch_out[idx2] = __floats2half2_rn(p_br1.x + db1.x, p_br1.y + db1.y);\n");
            if (spec->num_inputs >= 3 && n->in2 >= 0) {
                sb_printf(sb, "                float2 p_br2 = __half22float2(dbranch2_out[idx2]);\n"
                              "                dbranch2_out[idx2] = __floats2half2_rn(p_br2.x + db2.x, p_br2.y + db2.y);\n");
            }
        } else if (needs_named_input(spec)) {
            int weighted = (f & RES_PARAM_WEIGHT) != 0;
            if (weighted) sb_printf(sb, "                float2 w = w_vec[tid];\n");
            emit_multivar_pair_bwd(sb, spec, "dy", "pre", NULL, NULL,
                                   "dy", NULL, NULL, weighted ? "w" : NULL,
                                   weighted ? "acc_dw" : NULL, "                ");
        } else if (f & RES_PARAM_WEIGHT) {
            sb_printf(sb, "                float2 w = w_vec[tid];\n");
            char *cx = tkm_formula_emit_cuda_joint_cse(
                spec->bwd_w_expr, "acc_dw.x", "+= dy.x *",
                spec->bwd_expr,   "dy.x",     "*=",
                "pre.x", "w.x", "                ");
            char *cy = tkm_formula_emit_cuda_joint_cse(
                spec->bwd_w_expr, "acc_dw.y", "+= dy.y *",
                spec->bwd_expr,   "dy.y",     "*=",
                "pre.y", "w.y", "                ");
            if (cx && cy) {
                sb_printf(sb, "%s\n%s\n", cx, cy);
            } else {
                if (spec->bwd_w_expr) {
                    sb_printf(sb, "                acc_dw.x += dy.x * ("); emit_math_expr(sb, spec->bwd_w_expr, "pre.x", "w.x"); sb_printf(sb, ");\n");
                    sb_printf(sb, "                acc_dw.y += dy.y * ("); emit_math_expr(sb, spec->bwd_w_expr, "pre.y", "w.y"); sb_printf(sb, ");\n");
                }
                sb_printf(sb, "                ");
                emit_math_pair(sb, spec->bwd_expr, "dy", "pre.x", "pre.y", "w.x", "w.y", "*=");
                sb_printf(sb, "\n");
            }
            free(cx); free(cy);
        } else {
            char *cx = tkm_formula_emit_cuda_cse(spec->bwd_expr, "dy.x", "*=", "pre.x", NULL, "                ");
            char *cy = tkm_formula_emit_cuda_cse(spec->bwd_expr, "dy.y", "*=", "pre.y", NULL, "                ");
            if (cx && cy) {
                sb_printf(sb, "%s\n%s\n", cx, cy);
            } else {
                sb_printf(sb, "                ");
                emit_math_pair(sb, spec->bwd_expr, "dy", "pre.x", "pre.y", NULL, NULL, "*=");
                sb_printf(sb, "\n");
            }
            free(cx); free(cy);
        }
        sb_printf(sb, "              }\n");
    } else {
        sb_printf(sb, "              if (active) {\n                %s\n              }\n", spec->bwd_cuda);
    }

    if (f & RES_PARAM_BIAS)   sb_printf(sb, "              acc_db_s%d%s = acc_db;\n", slot, acc_suffix);
    if (f & RES_PARAM_WEIGHT) sb_printf(sb, "              acc_dw_s%d%s = acc_dw;\n", slot, acc_suffix);
    if (f & RES_PARAM_BETA)   sb_printf(sb, "              acc_dbeta_s%d%s = acc_dbeta;\n", slot, acc_suffix);
    sb_printf(sb, "              %s = dy;\n            }\n", grad_var);
}

static void emit_replay_step(const TkmGraph *g, StrBuf *sb, const TkmNode *n, int slot, int pg_C, const char *vn) {
    const TkmOpSpec *spec = tkm_find_spec_for_node(g, n);
    if (!spec) return;
    if (spec->res_flags & RES_SAVE_XHAT) {
        sb_printf(sb, "            if (active) { float2 xh = __half22float2(__ldg(&save_xhat_s%d[idx2]));\n", slot);
        if (spec->res_flags & RES_PARAM_BETA) {
            sb_printf(sb, "              float2 gm = w_vec_s%d[tid], bt = beta_vec_s%d[tid];\n"
                          "              %s = make_float2(fmaf(gm.x, xh.x, bt.x), fmaf(gm.y, xh.y, bt.y)); }\n",
                      slot, slot, vn);
        } else if (spec->res_flags & RES_PARAM_WEIGHT) {
            sb_printf(sb, "              float2 gm = w_vec_s%d[tid];\n"
                          "              %s = make_float2(gm.x * xh.x, gm.y * xh.y); }\n", slot, vn);
        } else {
            sb_printf(sb, "              %s = xh; }\n", vn);
        }
    } else if (n->op == OP_DROP) {
        sb_printf(sb, "            if (active) {\n"
                      "              uint16_t m = save_mask_s%d[idx2]; float ikp = 1.0f / (1.0f - %.9ef);\n"
                      "              %s.x = (m & 0xFF) ? (%s.x * ikp) : 0.0f;\n"
                      "              %s.y = (m >> 8)   ? (%s.y * ikp) : 0.0f;\n            }\n",
                  slot, n->fval, vn, vn, vn, vn);
    } else if (n->op == OP_ADD && n->in1 >= 0) {
        sb_printf(sb, "            if (active) {\n"
                      "              float2 sk = __half22float2(__ldg(&branch_in_s%d[idx2]));\n"
                      "              %s.x += sk.x; %s.y += sk.y;\n            }\n",
                  slot, vn, vn);
    } else if (n->op == OP_MUL && n->in1 >= 0) {
        sb_printf(sb, "            if (active) {\n"
                      "              float2 sk = __half22float2(__ldg(&branch_in_s%d[idx2]));\n"
                      "              %s.x *= sk.x; %s.y *= sk.y;\n            }\n",
                  slot, vn, vn);
    } else {
        emit_node_fwd_pointwise_or_subwarp(g, sb, n, slot, pg_C, vn);
    }
}

static void emit_warp_norm_vec4_plasma_group(const TkmGraph *g, const PlasmaGroup *pg, StrBuf *sb, int include_backward) {
    const TkmNode *n = &g->nodes[pg->node_ids[0]];
    const TkmOpSpec *spec = tkm_find_spec_for_node(g, n);
    uint32_t f = spec ? spec->res_flags : 0;
    int rows = g->batch_size * pg->H * pg->W;
    int C = pg->C, C8 = C / 8;
    int k_w = (C8 + 31) / 32;
    if (k_w < 1) k_w = 1;
    int exact_warp = ((C8 % 32) == 0);
    int is_rms = (n->op == OP_RMSNORM || n->op == OP_L2NORM) ? 1 : 0;

    /* --- Forward Kernel: 1 Warp = 1 Row (8 rows/CTA, 128-bit uint4/float4, zero __syncthreads()) --- */
    emit_sig(sb, &pg->fwd_sig);
    sb_printf(sb, "    const float inv_C = %.9ef;\n", 1.0f / (float)C);
    sb_printf(sb, "    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;\n");
    sb_printf(sb, "    int row = blockIdx.x * 8 + wid;\n");
    sb_printf(sb, "    if (row >= %d) return;\n", rows);
    sb_printf(sb, "    const uint4* in_v4 = (const uint4*)in_0;\n");
    sb_printf(sb, "    uint4* out_v4 = (uint4*)out_0;\n");
    sb_printf(sb, "    uint4* xhat_v4 = (uint4*)save_xhat_s0;\n");
    if (f & RES_PARAM_WEIGHT) sb_printf(sb, "    const float4* w_v4 = (const float4*)w_vec_s0;\n");
    if (f & RES_PARAM_BETA)   sb_printf(sb, "    const float4* b_v4 = (const float4*)beta_vec_s0;\n");
    sb_printf(sb, "    float2 v0[%d], v1[%d], v2[%d], v3[%d];\n", k_w, k_w, k_w, k_w);
    sb_printf(sb, "    float loc_s = 0.0f, loc_sq = 0.0f; (void)loc_s; (void)loc_sq;\n");
    sb_printf(sb, "    #pragma unroll\n    for (int k = 0; k < %d; k++) {\n"
                  "        int tid4 = k * 32 + lane;\n", k_w);
    if (!exact_warp) sb_printf(sb, "        if (tid4 < %d) {\n", C8);
    sb_printf(sb, "            union { uint4 u; __half2 h[4]; } pk;\n"
                  "            pk.u = __ldg(&in_v4[row * %d + tid4]);\n"
                  "            v0[k] = __half22float2(pk.h[0]); v1[k] = __half22float2(pk.h[1]);\n"
                  "            v2[k] = __half22float2(pk.h[2]); v3[k] = __half22float2(pk.h[3]);\n", C8);
    if (is_rms) {
        sb_printf(sb, "            loc_sq += v0[k].x*v0[k].x + v0[k].y*v0[k].y + v1[k].x*v1[k].x + v1[k].y*v1[k].y\n"
                      "                    + v2[k].x*v2[k].x + v2[k].y*v2[k].y + v3[k].x*v3[k].x + v3[k].y*v3[k].y;\n");
    } else {
        sb_printf(sb, "            loc_s  += v0[k].x + v0[k].y + v1[k].x + v1[k].y + v2[k].x + v2[k].y + v3[k].x + v3[k].y;\n");
    }
    if (!exact_warp) sb_printf(sb, "        }\n");
    sb_printf(sb, "    }\n");

    if (is_rms) {
        sb_printf(sb, "    float sq = subwarp_reduce_sum(loc_sq, 16);\n"
                      "    float istd = rsqrtf(sq * inv_C + %.9ef);\n"
                      "    if (lane == 0) save_istd_s0[row] = istd;\n", n->fval);
    } else {
        sb_printf(sb, "    float m = subwarp_reduce_sum(loc_s, 16) * inv_C;\n"
                      "    float loc_vr = 0.0f;\n"
                      "    #pragma unroll\n    for (int k = 0; k < %d; k++) {\n"
                      "        int tid4 = k * 32 + lane;\n", k_w);
        if (!exact_warp) sb_printf(sb, "        if (tid4 < %d) {\n", C8);
        sb_printf(sb, "            v0[k].x -= m; v0[k].y -= m; v1[k].x -= m; v1[k].y -= m;\n"
                      "            v2[k].x -= m; v2[k].y -= m; v3[k].x -= m; v3[k].y -= m;\n"
                      "            loc_vr += v0[k].x*v0[k].x + v0[k].y*v0[k].y + v1[k].x*v1[k].x + v1[k].y*v1[k].y\n"
                      "                    + v2[k].x*v2[k].x + v2[k].y*v2[k].y + v3[k].x*v3[k].x + v3[k].y*v3[k].y;\n");
        if (!exact_warp) sb_printf(sb, "        }\n");
        sb_printf(sb, "    }\n"
                      "    float vr = subwarp_reduce_sum(loc_vr, 16) * inv_C;\n"
                      "    float istd = rsqrtf(vr + %.9ef);\n"
                      "    if (lane == 0) save_istd_s0[row] = istd;\n", n->fval);
    }

    sb_printf(sb, "    #pragma unroll\n    for (int k = 0; k < %d; k++) {\n"
                  "        int tid4 = k * 32 + lane;\n", k_w);
    if (!exact_warp) sb_printf(sb, "        if (tid4 < %d) {\n", C8);
    sb_printf(sb, "            int idx4 = row * %d + tid4;\n"
                  "            float2 xh0 = make_float2(v0[k].x * istd, v0[k].y * istd);\n"
                  "            float2 xh1 = make_float2(v1[k].x * istd, v1[k].y * istd);\n"
                  "            float2 xh2 = make_float2(v2[k].x * istd, v2[k].y * istd);\n"
                  "            float2 xh3 = make_float2(v3[k].x * istd, v3[k].y * istd);\n"
                  "            union { uint4 u; __half2 h[4]; } xpk, opk;\n"
                  "            xpk.h[0] = __float22half2_rn(xh0); xpk.h[1] = __float22half2_rn(xh1);\n"
                  "            xpk.h[2] = __float22half2_rn(xh2); xpk.h[3] = __float22half2_rn(xh3);\n"
                  "            xhat_v4[idx4] = xpk.u;\n", C8);
    if ((f & RES_PARAM_WEIGHT) && (f & RES_PARAM_BETA)) {
        sb_printf(sb, "            float4 g0 = __ldg(&w_v4[tid4 * 2 + 0]), g1 = __ldg(&w_v4[tid4 * 2 + 1]);\n"
                      "            float4 b0 = __ldg(&b_v4[tid4 * 2 + 0]), b1 = __ldg(&b_v4[tid4 * 2 + 1]);\n"
                      "            opk.h[0] = __floats2half2_rn(fmaf(g0.x, xh0.x, b0.x), fmaf(g0.y, xh0.y, b0.y));\n"
                      "            opk.h[1] = __floats2half2_rn(fmaf(g0.z, xh1.x, b0.z), fmaf(g0.w, xh1.y, b0.w));\n"
                      "            opk.h[2] = __floats2half2_rn(fmaf(g1.x, xh2.x, b1.x), fmaf(g1.y, xh2.y, b1.y));\n"
                      "            opk.h[3] = __floats2half2_rn(fmaf(g1.z, xh3.x, b1.z), fmaf(g1.w, xh3.y, b1.w));\n"
                      "            out_v4[idx4] = opk.u;\n");
    } else if (f & RES_PARAM_WEIGHT) {
        sb_printf(sb, "            float4 g0 = __ldg(&w_v4[tid4 * 2 + 0]), g1 = __ldg(&w_v4[tid4 * 2 + 1]);\n"
                      "            opk.h[0] = __floats2half2_rn(xh0.x * g0.x, xh0.y * g0.y);\n"
                      "            opk.h[1] = __floats2half2_rn(xh1.x * g0.z, xh1.y * g0.w);\n"
                      "            opk.h[2] = __floats2half2_rn(xh2.x * g1.x, xh2.y * g1.y);\n"
                      "            opk.h[3] = __floats2half2_rn(xh3.x * g1.z, xh3.y * g1.w);\n"
                      "            out_v4[idx4] = opk.u;\n");
    } else {
        sb_printf(sb, "            out_v4[idx4] = xpk.u;\n");
    }
    if (!exact_warp) sb_printf(sb, "        }\n");
    sb_printf(sb, "    }\n}\n\n");

    if (!include_backward) return;
    sb_printf(sb, "#ifndef TKM_INFER_ONLY\n");
    /* --- Backward Kernel: 1 Warp = 1 Row (8 warps/CTA, hoisted weights, zero inner __syncthreads(), SMEM epilogue) --- */
    emit_sig_bounds(sb, &pg->bwd_sig, (k_w >= 2) ? 2 : 4);
    if (f & (RES_PARAM_WEIGHT | RES_PARAM_BETA)) {
        sb_printf(sb, "    __shared__ float s_acc[8][4][32];\n"); /* smem-row-only */
    }
    sb_printf(sb, "    const float inv_C = %.9ef; (void)replay_in_0;\n", 1.0f / (float)C);
    sb_printf(sb, "    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;\n");
    sb_printf(sb, "    const uint4* dout_v4 = (const uint4*)dout_0;\n");
    sb_printf(sb, "    const uint4* xhat_v4 = (const uint4*)save_xhat_s0;\n");
    sb_printf(sb, "    uint4* din_v4 = (uint4*)din_0;\n");
    if (f & RES_PARAM_WEIGHT) {
        sb_printf(sb, "    const float4* w_v4 = (const float4*)w_vec_s0;\n");
        sb_printf(sb, "    float4 gw0[%d], gw1[%d], acc_dw0[%d], acc_dw1[%d];\n", k_w, k_w, k_w, k_w);
        sb_printf(sb, "    #pragma unroll\n    for (int k = 0; k < %d; k++) {\n"
                      "        int tid4 = k * 32 + lane;\n"
                      "        acc_dw0[k] = make_float4(0.f,0.f,0.f,0.f); acc_dw1[k] = make_float4(0.f,0.f,0.f,0.f);\n", k_w);
        if (!exact_warp) {
            sb_printf(sb, "        if (tid4 < %d) { gw0[k] = __ldg(&w_v4[tid4 * 2 + 0]); gw1[k] = __ldg(&w_v4[tid4 * 2 + 1]); }\n"
                          "        else { gw0[k] = make_float4(0.f,0.f,0.f,0.f); gw1[k] = make_float4(0.f,0.f,0.f,0.f); }\n", C8);
        } else {
            sb_printf(sb, "        gw0[k] = __ldg(&w_v4[tid4 * 2 + 0]); gw1[k] = __ldg(&w_v4[tid4 * 2 + 1]);\n");
        }
        sb_printf(sb, "    }\n");
    }
    if (f & RES_PARAM_BETA) {
        sb_printf(sb, "    float4 acc_db0[%d], acc_db1[%d];\n", k_w, k_w);
        sb_printf(sb, "    #pragma unroll\n    for (int k = 0; k < %d; k++) { acc_db0[k] = make_float4(0.f,0.f,0.f,0.f); acc_db1[k] = make_float4(0.f,0.f,0.f,0.f); }\n", k_w);
    }

    sb_printf(sb, "    for (int row = blockIdx.x * 8 + wid; row < %d; row += gridDim.x * 8) {\n", rows);
    sb_printf(sb, "        float2 xh0[%d], xh1[%d], xh2[%d], xh3[%d];\n", k_w, k_w, k_w, k_w);
    sb_printf(sb, "        float2 dxh0[%d], dxh1[%d], dxh2[%d], dxh3[%d];\n", k_w, k_w, k_w, k_w);
    if (!is_rms) sb_printf(sb, "        float loc_m1 = 0.0f;\n");
    sb_printf(sb, "        float loc_m2 = 0.0f;\n");
    sb_printf(sb, "        #pragma unroll\n        for (int k = 0; k < %d; k++) {\n"
                  "            int tid4 = k * 32 + lane;\n", k_w);
    if (!exact_warp) sb_printf(sb, "            if (tid4 < %d) {\n", C8);
    sb_printf(sb, "                int idx4 = row * %d + tid4;\n"
                  "                union { uint4 u; __half2 h[4]; } dpk, xpk;\n"
                  "                dpk.u = __ldg(&dout_v4[idx4]);\n"
                  "                xpk.u = __ldg(&xhat_v4[idx4]);\n"
                  "                float2 dy0 = __half22float2(dpk.h[0]), dy1 = __half22float2(dpk.h[1]);\n"
                  "                float2 dy2 = __half22float2(dpk.h[2]), dy3 = __half22float2(dpk.h[3]);\n"
                  "                xh0[k] = __half22float2(xpk.h[0]); xh1[k] = __half22float2(xpk.h[1]);\n"
                  "                xh2[k] = __half22float2(xpk.h[2]); xh3[k] = __half22float2(xpk.h[3]);\n", C8);
    if (f & RES_PARAM_WEIGHT) {
        sb_printf(sb, "                acc_dw0[k].x += dy0.x * xh0[k].x; acc_dw0[k].y += dy0.y * xh0[k].y;\n"
                      "                acc_dw0[k].z += dy1.x * xh1[k].x; acc_dw0[k].w += dy1.y * xh1[k].y;\n"
                      "                acc_dw1[k].x += dy2.x * xh2[k].x; acc_dw1[k].y += dy2.y * xh2[k].y;\n"
                      "                acc_dw1[k].z += dy3.x * xh3[k].x; acc_dw1[k].w += dy3.y * xh3[k].y;\n"
                      "                dxh0[k] = make_float2(dy0.x * gw0[k].x, dy0.y * gw0[k].y);\n"
                      "                dxh1[k] = make_float2(dy1.x * gw0[k].z, dy1.y * gw0[k].w);\n"
                      "                dxh2[k] = make_float2(dy2.x * gw1[k].x, dy2.y * gw1[k].y);\n"
                      "                dxh3[k] = make_float2(dy3.x * gw1[k].z, dy3.y * gw1[k].w);\n");
    } else {
        sb_printf(sb, "                dxh0[k] = dy0; dxh1[k] = dy1; dxh2[k] = dy2; dxh3[k] = dy3;\n");
    }
    if (f & RES_PARAM_BETA) {
        sb_printf(sb, "                acc_db0[k].x += dy0.x; acc_db0[k].y += dy0.y; acc_db0[k].z += dy1.x; acc_db0[k].w += dy1.y;\n"
                      "                acc_db1[k].x += dy2.x; acc_db1[k].y += dy2.y; acc_db1[k].z += dy3.x; acc_db1[k].w += dy3.y;\n");
    }
    if (!is_rms) {
        sb_printf(sb, "                loc_m1 += dxh0[k].x + dxh0[k].y + dxh1[k].x + dxh1[k].y + dxh2[k].x + dxh2[k].y + dxh3[k].x + dxh3[k].y;\n");
    }
    sb_printf(sb, "                loc_m2 += dxh0[k].x*xh0[k].x + dxh0[k].y*xh0[k].y + dxh1[k].x*xh1[k].x + dxh1[k].y*xh1[k].y\n"
                  "                        + dxh2[k].x*xh2[k].x + dxh2[k].y*xh2[k].y + dxh3[k].x*xh3[k].x + dxh3[k].y*xh3[k].y;\n");
    if (!exact_warp) sb_printf(sb, "            }\n");
    sb_printf(sb, "        }\n");

    if (is_rms) {
        sb_printf(sb, "        float m2 = subwarp_reduce_sum(loc_m2, 16) * inv_C;\n"
                      "        float istd = save_istd_s0[row];\n"
                      "        #pragma unroll\n        for (int k = 0; k < %d; k++) {\n"
                      "            int tid4 = k * 32 + lane;\n", k_w);
        if (!exact_warp) sb_printf(sb, "            if (tid4 < %d) {\n", C8);
        sb_printf(sb, "                int idx4 = row * %d + tid4;\n"
                      "                union { uint4 u; __half2 h[4]; } prev, out;\n"
                      "                prev.u = din_v4[idx4];\n"
                      "                float2 p0 = __half22float2(prev.h[0]), p1 = __half22float2(prev.h[1]);\n"
                      "                float2 p2 = __half22float2(prev.h[2]), p3 = __half22float2(prev.h[3]);\n"
                      "                out.h[0] = __floats2half2_rn(p0.x + istd*(dxh0[k].x - xh0[k].x*m2), p0.y + istd*(dxh0[k].y - xh0[k].y*m2));\n"
                      "                out.h[1] = __floats2half2_rn(p1.x + istd*(dxh1[k].x - xh1[k].x*m2), p1.y + istd*(dxh1[k].y - xh1[k].y*m2));\n"
                      "                out.h[2] = __floats2half2_rn(p2.x + istd*(dxh2[k].x - xh2[k].x*m2), p2.y + istd*(dxh2[k].y - xh2[k].y*m2));\n"
                      "                out.h[3] = __floats2half2_rn(p3.x + istd*(dxh3[k].x - xh3[k].x*m2), p3.y + istd*(dxh3[k].y - xh3[k].y*m2));\n"
                      "                din_v4[idx4] = out.u;\n", C8);
        if (!exact_warp) sb_printf(sb, "            }\n");
        sb_printf(sb, "        }\n");
    } else {
        sb_printf(sb, "        float m1 = subwarp_reduce_sum(loc_m1, 16) * inv_C;\n"
                      "        float m2 = subwarp_reduce_sum(loc_m2, 16) * inv_C;\n"
                      "        float istd = save_istd_s0[row];\n"
                      "        #pragma unroll\n        for (int k = 0; k < %d; k++) {\n"
                      "            int tid4 = k * 32 + lane;\n", k_w);
        if (!exact_warp) sb_printf(sb, "            if (tid4 < %d) {\n", C8);
        sb_printf(sb, "                int idx4 = row * %d + tid4;\n"
                      "                union { uint4 u; __half2 h[4]; } prev, out;\n"
                      "                prev.u = din_v4[idx4];\n"
                      "                float2 p0 = __half22float2(prev.h[0]), p1 = __half22float2(prev.h[1]);\n"
                      "                float2 p2 = __half22float2(prev.h[2]), p3 = __half22float2(prev.h[3]);\n"
                      "                out.h[0] = __floats2half2_rn(p0.x + istd*(dxh0[k].x - m1 - xh0[k].x*m2), p0.y + istd*(dxh0[k].y - m1 - xh0[k].y*m2));\n"
                      "                out.h[1] = __floats2half2_rn(p1.x + istd*(dxh1[k].x - m1 - xh1[k].x*m2), p1.y + istd*(dxh1[k].y - m1 - xh1[k].y*m2));\n"
                      "                out.h[2] = __floats2half2_rn(p2.x + istd*(dxh2[k].x - m1 - xh2[k].x*m2), p2.y + istd*(dxh2[k].y - m1 - xh2[k].y*m2));\n"
                      "                out.h[3] = __floats2half2_rn(p3.x + istd*(dxh3[k].x - m1 - xh3[k].x*m2), p3.y + istd*(dxh3[k].y - m1 - xh3[k].y*m2));\n"
                      "                din_v4[idx4] = out.u;\n", C8);
        if (!exact_warp) sb_printf(sb, "            }\n");
        sb_printf(sb, "        }\n");
    }
    sb_printf(sb, "    }\n");

    /* Bank-conflict-free CTA reduction of acc_dw / acc_db across 8 warps before a single atomicAdd per block */
    if (f & RES_PARAM_WEIGHT) {
        sb_printf(sb, "    #pragma unroll\n    for (int k = 0; k < %d; k++) {\n"
                      "        int tid4 = k * 32 + lane;\n"
                      "        s_acc[wid][0][lane] = acc_dw0[k].x; s_acc[wid][1][lane] = acc_dw0[k].y;\n"
                      "        s_acc[wid][2][lane] = acc_dw0[k].z; s_acc[wid][3][lane] = acc_dw0[k].w;\n"
                      "        __syncthreads();\n"
                      "        if (wid == 0 && tid4 < %d) {\n"
                      "            float s0=0.f, s1=0.f, s2=0.f, s3=0.f;\n"
                      "            #pragma unroll\n            for (int w = 0; w < 8; w++) { s0 += s_acc[w][0][lane]; s1 += s_acc[w][1][lane]; s2 += s_acc[w][2][lane]; s3 += s_acc[w][3][lane]; }\n"
                      "            int base = tid4 * 8;\n"
                      "            atomicAdd(&dw_vec_s0[base + 0], s0); atomicAdd(&dw_vec_s0[base + 1], s1);\n"
                      "            atomicAdd(&dw_vec_s0[base + 2], s2); atomicAdd(&dw_vec_s0[base + 3], s3);\n"
                      "        }\n"
                      "        __syncthreads();\n"
                      "        s_acc[wid][0][lane] = acc_dw1[k].x; s_acc[wid][1][lane] = acc_dw1[k].y;\n"
                      "        s_acc[wid][2][lane] = acc_dw1[k].z; s_acc[wid][3][lane] = acc_dw1[k].w;\n"
                      "        __syncthreads();\n"
                      "        if (wid == 0 && tid4 < %d) {\n"
                      "            float s0=0.f, s1=0.f, s2=0.f, s3=0.f;\n"
                      "            #pragma unroll\n            for (int w = 0; w < 8; w++) { s0 += s_acc[w][0][lane]; s1 += s_acc[w][1][lane]; s2 += s_acc[w][2][lane]; s3 += s_acc[w][3][lane]; }\n"
                      "            int base = tid4 * 8;\n"
                      "            atomicAdd(&dw_vec_s0[base + 4], s0); atomicAdd(&dw_vec_s0[base + 5], s1);\n"
                      "            atomicAdd(&dw_vec_s0[base + 6], s2); atomicAdd(&dw_vec_s0[base + 7], s3);\n"
                      "        }\n"
                      "        __syncthreads();\n"
                      "    }\n", k_w, C8, C8);
    }
    if (f & RES_PARAM_BETA) {
        sb_printf(sb, "    #pragma unroll\n    for (int k = 0; k < %d; k++) {\n"
                      "        int tid4 = k * 32 + lane;\n"
                      "        s_acc[wid][0][lane] = acc_db0[k].x; s_acc[wid][1][lane] = acc_db0[k].y;\n"
                      "        s_acc[wid][2][lane] = acc_db0[k].z; s_acc[wid][3][lane] = acc_db0[k].w;\n"
                      "        __syncthreads();\n"
                      "        if (wid == 0 && tid4 < %d) {\n"
                      "            float s0=0.f, s1=0.f, s2=0.f, s3=0.f;\n"
                      "            #pragma unroll\n            for (int w = 0; w < 8; w++) { s0 += s_acc[w][0][lane]; s1 += s_acc[w][1][lane]; s2 += s_acc[w][2][lane]; s3 += s_acc[w][3][lane]; }\n"
                      "            int base = tid4 * 8;\n"
                      "            atomicAdd(&dbeta_vec_s0[base + 0], s0); atomicAdd(&dbeta_vec_s0[base + 1], s1);\n"
                      "            atomicAdd(&dbeta_vec_s0[base + 2], s2); atomicAdd(&dbeta_vec_s0[base + 3], s3);\n"
                      "        }\n"
                      "        __syncthreads();\n"
                      "        s_acc[wid][0][lane] = acc_db1[k].x; s_acc[wid][1][lane] = acc_db1[k].y;\n"
                      "        s_acc[wid][2][lane] = acc_db1[k].z; s_acc[wid][3][lane] = acc_db1[k].w;\n"
                      "        __syncthreads();\n"
                      "        if (wid == 0 && tid4 < %d) {\n"
                      "            float s0=0.f, s1=0.f, s2=0.f, s3=0.f;\n"
                      "            #pragma unroll\n            for (int w = 0; w < 8; w++) { s0 += s_acc[w][0][lane]; s1 += s_acc[w][1][lane]; s2 += s_acc[w][2][lane]; s3 += s_acc[w][3][lane]; }\n"
                      "            int base = tid4 * 8;\n"
                      "            atomicAdd(&dbeta_vec_s0[base + 4], s0); atomicAdd(&dbeta_vec_s0[base + 5], s1);\n"
                      "            atomicAdd(&dbeta_vec_s0[base + 6], s2); atomicAdd(&dbeta_vec_s0[base + 7], s3);\n"
                      "        }\n"
                      "        __syncthreads();\n"
                      "    }\n", k_w, C8, C8);
    }
    sb_printf(sb, "}\n#endif\n\n");
}

static void emit_cta_norm_vec4_plasma_group(const TkmGraph *g, const PlasmaGroup *pg, StrBuf *sb, int include_backward) {
    if (pg->C <= 512) {
        emit_warp_norm_vec4_plasma_group(g, pg, sb, include_backward);
        return;
    }
    const TkmNode *n = &g->nodes[pg->node_ids[0]];
    const TkmOpSpec *spec = tkm_find_spec_for_node(g, n);
    uint32_t f = spec ? spec->res_flags : 0;
    int rows = g->batch_size * pg->H * pg->W;
    int C = pg->C, C8 = C / 8;
    int bx = (pg->fwd_sig.block_x == 128) ? 128 : 256;
    const char *red_fn = (bx == 128) ? "block_reduce_sum_128" : "block_reduce_sum_256";
    int k_v4 = (C8 + bx - 1) / bx;
    if (k_v4 < 1) k_v4 = 1;
    int hoist_w = ((f & RES_PARAM_WEIGHT) && k_v4 <= 2) ? 1 : 0;
    int is_rms = (n->op == OP_RMSNORM || n->op == OP_L2NORM) ? 1 : 0;

    /* --- Forward Kernel (128-bit uint4/float4 vectorized, adaptive 128/256-thread CTA) --- */
    emit_sig(sb, &pg->fwd_sig);
    sb_printf(sb, "    __shared__ float s_red[%d];\n", bx / 32);
    sb_printf(sb, "    const float inv_C = %.9ef;\n", 1.0f / (float)C);
    sb_printf(sb, "    int row = blockIdx.x;\n");
    sb_printf(sb, "    if (row >= %d) return;\n", rows);
    sb_printf(sb, "    const uint4* in_v4 = (const uint4*)in_0;\n");
    sb_printf(sb, "    uint4* out_v4 = (uint4*)out_0;\n");
    sb_printf(sb, "    uint4* xhat_v4 = (uint4*)save_xhat_s0;\n");
    if (f & RES_PARAM_WEIGHT) sb_printf(sb, "    const float4* w_v4 = (const float4*)w_vec_s0;\n");
    if (f & RES_PARAM_BETA)   sb_printf(sb, "    const float4* b_v4 = (const float4*)beta_vec_s0;\n");
    sb_printf(sb, "    float2 v0[%d], v1[%d], v2[%d], v3[%d];\n", k_v4, k_v4, k_v4, k_v4);
    sb_printf(sb, "    float loc_s = 0.0f, loc_sq = 0.0f; (void)loc_s; (void)loc_sq;\n");
    sb_printf(sb, "    #pragma unroll\n    for (int k = 0; k < %d; k++) {\n"
                  "        int tid4 = k * %d + threadIdx.x;\n"
                  "        if (tid4 < %d) {\n"
                  "            union { uint4 u; __half2 h[4]; } pk;\n"
                  "            pk.u = __ldg(&in_v4[row * %d + tid4]);\n"
                  "            v0[k] = __half22float2(pk.h[0]); v1[k] = __half22float2(pk.h[1]);\n"
                  "            v2[k] = __half22float2(pk.h[2]); v3[k] = __half22float2(pk.h[3]);\n",
              k_v4, bx, C8, C8);
    if (is_rms) {
        sb_printf(sb, "            loc_sq += v0[k].x*v0[k].x + v0[k].y*v0[k].y + v1[k].x*v1[k].x + v1[k].y*v1[k].y\n"
                      "                    + v2[k].x*v2[k].x + v2[k].y*v2[k].y + v3[k].x*v3[k].x + v3[k].y*v3[k].y;\n");
    } else {
        sb_printf(sb, "            loc_s  += v0[k].x + v0[k].y + v1[k].x + v1[k].y + v2[k].x + v2[k].y + v3[k].x + v3[k].y;\n");
    }
    sb_printf(sb, "        }\n    }\n");

    if (is_rms) {
        sb_printf(sb, "    float sq = %s(loc_sq, s_red);\n"
                      "    float istd = rsqrtf(sq * inv_C + %.9ef);\n"
                      "    if (threadIdx.x == 0) save_istd_s0[row] = istd;\n", red_fn, n->fval);
    } else {
        sb_printf(sb, "    float m = %s(loc_s, s_red) * inv_C;\n"
                      "    float loc_vr = 0.0f;\n"
                      "    #pragma unroll\n    for (int k = 0; k < %d; k++) {\n"
                      "        int tid4 = k * %d + threadIdx.x;\n"
                      "        if (tid4 < %d) {\n"
                      "            v0[k].x -= m; v0[k].y -= m; v1[k].x -= m; v1[k].y -= m;\n"
                      "            v2[k].x -= m; v2[k].y -= m; v3[k].x -= m; v3[k].y -= m;\n"
                      "            loc_vr += v0[k].x*v0[k].x + v0[k].y*v0[k].y + v1[k].x*v1[k].x + v1[k].y*v1[k].y\n"
                      "                    + v2[k].x*v2[k].x + v2[k].y*v2[k].y + v3[k].x*v3[k].x + v3[k].y*v3[k].y;\n"
                      "        }\n    }\n"
                      "    float vr = %s(loc_vr, s_red) * inv_C;\n"
                      "    float istd = rsqrtf(vr + %.9ef);\n"
                      "    if (threadIdx.x == 0) save_istd_s0[row] = istd;\n",
                  red_fn, k_v4, bx, C8, red_fn, n->fval);
    }

    sb_printf(sb, "    #pragma unroll\n    for (int k = 0; k < %d; k++) {\n"
                  "        int tid4 = k * %d + threadIdx.x;\n"
                  "        if (tid4 < %d) {\n"
                  "            int idx4 = row * %d + tid4;\n"
                  "            float2 xh0 = make_float2(v0[k].x * istd, v0[k].y * istd);\n"
                  "            float2 xh1 = make_float2(v1[k].x * istd, v1[k].y * istd);\n"
                  "            float2 xh2 = make_float2(v2[k].x * istd, v2[k].y * istd);\n"
                  "            float2 xh3 = make_float2(v3[k].x * istd, v3[k].y * istd);\n"
                  "            union { uint4 u; __half2 h[4]; } xpk, opk;\n"
                  "            xpk.h[0] = __float22half2_rn(xh0); xpk.h[1] = __float22half2_rn(xh1);\n"
                  "            xpk.h[2] = __float22half2_rn(xh2); xpk.h[3] = __float22half2_rn(xh3);\n"
                  "            xhat_v4[idx4] = xpk.u;\n",
              k_v4, bx, C8, C8);
    if ((f & RES_PARAM_WEIGHT) && (f & RES_PARAM_BETA)) {
        sb_printf(sb, "            float4 g0 = __ldg(&w_v4[tid4 * 2 + 0]), g1 = __ldg(&w_v4[tid4 * 2 + 1]);\n"
                      "            float4 b0 = __ldg(&b_v4[tid4 * 2 + 0]), b1 = __ldg(&b_v4[tid4 * 2 + 1]);\n"
                      "            opk.h[0] = __floats2half2_rn(fmaf(g0.x, xh0.x, b0.x), fmaf(g0.y, xh0.y, b0.y));\n"
                      "            opk.h[1] = __floats2half2_rn(fmaf(g0.z, xh1.x, b0.z), fmaf(g0.w, xh1.y, b0.w));\n"
                      "            opk.h[2] = __floats2half2_rn(fmaf(g1.x, xh2.x, b1.x), fmaf(g1.y, xh2.y, b1.y));\n"
                      "            opk.h[3] = __floats2half2_rn(fmaf(g1.z, xh3.x, b1.z), fmaf(g1.w, xh3.y, b1.w));\n"
                      "            out_v4[idx4] = opk.u;\n");
    } else if (f & RES_PARAM_WEIGHT) {
        sb_printf(sb, "            float4 g0 = __ldg(&w_v4[tid4 * 2 + 0]), g1 = __ldg(&w_v4[tid4 * 2 + 1]);\n"
                      "            opk.h[0] = __floats2half2_rn(xh0.x * g0.x, xh0.y * g0.y);\n"
                      "            opk.h[1] = __floats2half2_rn(xh1.x * g0.z, xh1.y * g0.w);\n"
                      "            opk.h[2] = __floats2half2_rn(xh2.x * g1.x, xh2.y * g1.y);\n"
                      "            opk.h[3] = __floats2half2_rn(xh3.x * g1.z, xh3.y * g1.w);\n"
                      "            out_v4[idx4] = opk.u;\n");
    } else {
        sb_printf(sb, "            out_v4[idx4] = xpk.u;\n");
    }
    sb_printf(sb, "        }\n    }\n}\n\n");

    if (!include_backward) return;
    sb_printf(sb, "#ifndef TKM_INFER_ONLY\n");
    /* --- Backward Kernel (128-bit uint4/float4 vectorized, Grid-Stride Over Rows, Hoisted Weights) --- */
    emit_sig_bounds(sb, &pg->bwd_sig, (k_v4 >= 4) ? 1 : ((k_v4 >= 2) ? 2 : 4));
    sb_printf(sb, "    __shared__ float s_red[%d];\n", bx / 32);
    sb_printf(sb, "    const float inv_C = %.9ef; (void)replay_in_0;\n", 1.0f / (float)C);
    sb_printf(sb, "    const uint4* dout_v4 = (const uint4*)dout_0;\n");
    sb_printf(sb, "    const uint4* xhat_v4 = (const uint4*)save_xhat_s0;\n");
    sb_printf(sb, "    uint4* din_v4 = (uint4*)din_0;\n");
    if (f & RES_PARAM_WEIGHT) {
        sb_printf(sb, "    const float4* w_v4 = (const float4*)w_vec_s0;\n");
        sb_printf(sb, "    float4 acc_dw0[%d], acc_dw1[%d];\n", k_v4, k_v4);
        if (hoist_w) {
            sb_printf(sb, "    float4 gw0[%d], gw1[%d];\n", k_v4, k_v4);
            sb_printf(sb, "    #pragma unroll\n    for (int k = 0; k < %d; k++) {\n"
                          "        int tid4 = k * %d + threadIdx.x;\n"
                          "        acc_dw0[k] = make_float4(0.f,0.f,0.f,0.f); acc_dw1[k] = make_float4(0.f,0.f,0.f,0.f);\n"
                          "        if (tid4 < %d) { gw0[k] = __ldg(&w_v4[tid4 * 2 + 0]); gw1[k] = __ldg(&w_v4[tid4 * 2 + 1]); }\n"
                          "        else { gw0[k] = make_float4(0.f,0.f,0.f,0.f); gw1[k] = make_float4(0.f,0.f,0.f,0.f); }\n"
                          "    }\n", k_v4, bx, C8);
        } else {
            sb_printf(sb, "    #pragma unroll\n    for (int k = 0; k < %d; k++) { acc_dw0[k] = make_float4(0.f,0.f,0.f,0.f); acc_dw1[k] = make_float4(0.f,0.f,0.f,0.f); }\n", k_v4);
        }
    }
    if (f & RES_PARAM_BETA) {
        sb_printf(sb, "    float4 acc_db0[%d], acc_db1[%d];\n", k_v4, k_v4);
        sb_printf(sb, "    #pragma unroll\n    for (int k = 0; k < %d; k++) { acc_db0[k] = make_float4(0.f,0.f,0.f,0.f); acc_db1[k] = make_float4(0.f,0.f,0.f,0.f); }\n", k_v4);
    }

    sb_printf(sb, "    for (int row = blockIdx.x; row < %d; row += gridDim.x) {\n", rows);
    sb_printf(sb, "        float2 xh0[%d], xh1[%d], xh2[%d], xh3[%d];\n", k_v4, k_v4, k_v4, k_v4);
    sb_printf(sb, "        float2 dxh0[%d], dxh1[%d], dxh2[%d], dxh3[%d];\n", k_v4, k_v4, k_v4, k_v4);
    if (!is_rms) sb_printf(sb, "        float loc_m1 = 0.0f;\n");
    sb_printf(sb, "        float loc_m2 = 0.0f;\n");
    sb_printf(sb, "        #pragma unroll\n        for (int k = 0; k < %d; k++) {\n"
                  "            int tid4 = k * %d + threadIdx.x;\n"
                  "            if (tid4 < %d) {\n"
                  "                int idx4 = row * %d + tid4;\n"
                  "                union { uint4 u; __half2 h[4]; } dpk, xpk;\n"
                  "                dpk.u = __ldg(&dout_v4[idx4]);\n"
                  "                xpk.u = __ldg(&xhat_v4[idx4]);\n"
                  "                float2 dy0 = __half22float2(dpk.h[0]), dy1 = __half22float2(dpk.h[1]);\n"
                  "                float2 dy2 = __half22float2(dpk.h[2]), dy3 = __half22float2(dpk.h[3]);\n"
                  "                xh0[k] = __half22float2(xpk.h[0]); xh1[k] = __half22float2(xpk.h[1]);\n"
                  "                xh2[k] = __half22float2(xpk.h[2]); xh3[k] = __half22float2(xpk.h[3]);\n",
              k_v4, bx, C8, C8);
    if (f & RES_PARAM_WEIGHT) {
        if (hoist_w) {
            sb_printf(sb, "                float4 g0 = gw0[k], g1 = gw1[k];\n");
        } else {
            sb_printf(sb, "                float4 g0 = __ldg(&w_v4[tid4 * 2 + 0]), g1 = __ldg(&w_v4[tid4 * 2 + 1]);\n");
        }
        sb_printf(sb, "                acc_dw0[k].x += dy0.x * xh0[k].x; acc_dw0[k].y += dy0.y * xh0[k].y;\n"
                      "                acc_dw0[k].z += dy1.x * xh1[k].x; acc_dw0[k].w += dy1.y * xh1[k].y;\n"
                      "                acc_dw1[k].x += dy2.x * xh2[k].x; acc_dw1[k].y += dy2.y * xh2[k].y;\n"
                      "                acc_dw1[k].z += dy3.x * xh3[k].x; acc_dw1[k].w += dy3.y * xh3[k].y;\n"
                      "                dxh0[k] = make_float2(dy0.x * g0.x, dy0.y * g0.y);\n"
                      "                dxh1[k] = make_float2(dy1.x * g0.z, dy1.y * g0.w);\n"
                      "                dxh2[k] = make_float2(dy2.x * g1.x, dy2.y * g1.y);\n"
                      "                dxh3[k] = make_float2(dy3.x * g1.z, dy3.y * g1.w);\n");
    } else {
        sb_printf(sb, "                dxh0[k] = dy0; dxh1[k] = dy1; dxh2[k] = dy2; dxh3[k] = dy3;\n");
    }
    if (f & RES_PARAM_BETA) {
        sb_printf(sb, "                acc_db0[k].x += dy0.x; acc_db0[k].y += dy0.y; acc_db0[k].z += dy1.x; acc_db0[k].w += dy1.y;\n"
                      "                acc_db1[k].x += dy2.x; acc_db1[k].y += dy2.y; acc_db1[k].z += dy3.x; acc_db1[k].w += dy3.y;\n");
    }
    if (!is_rms) {
        sb_printf(sb, "                loc_m1 += dxh0[k].x + dxh0[k].y + dxh1[k].x + dxh1[k].y + dxh2[k].x + dxh2[k].y + dxh3[k].x + dxh3[k].y;\n");
    }
    sb_printf(sb, "                loc_m2 += dxh0[k].x*xh0[k].x + dxh0[k].y*xh0[k].y + dxh1[k].x*xh1[k].x + dxh1[k].y*xh1[k].y\n"
                  "                        + dxh2[k].x*xh2[k].x + dxh2[k].y*xh2[k].y + dxh3[k].x*xh3[k].x + dxh3[k].y*xh3[k].y;\n"
                  "            }\n        }\n");
    if (is_rms) {
        sb_printf(sb, "        float m2 = %s(loc_m2, s_red) * inv_C;\n"
                      "        float istd = save_istd_s0[row];\n"
                      "        #pragma unroll\n        for (int k = 0; k < %d; k++) {\n"
                      "            int tid4 = k * %d + threadIdx.x;\n"
                      "            if (tid4 < %d) {\n"
                      "                int idx4 = row * %d + tid4;\n"
                      "                union { uint4 u; __half2 h[4]; } prev, out;\n"
                      "                prev.u = din_v4[idx4];\n"
                      "                float2 p0 = __half22float2(prev.h[0]), p1 = __half22float2(prev.h[1]);\n"
                      "                float2 p2 = __half22float2(prev.h[2]), p3 = __half22float2(prev.h[3]);\n"
                      "                out.h[0] = __floats2half2_rn(p0.x + istd*(dxh0[k].x - xh0[k].x*m2), p0.y + istd*(dxh0[k].y - xh0[k].y*m2));\n"
                      "                out.h[1] = __floats2half2_rn(p1.x + istd*(dxh1[k].x - xh1[k].x*m2), p1.y + istd*(dxh1[k].y - xh1[k].y*m2));\n"
                      "                out.h[2] = __floats2half2_rn(p2.x + istd*(dxh2[k].x - xh2[k].x*m2), p2.y + istd*(dxh2[k].y - xh2[k].y*m2));\n"
                      "                out.h[3] = __floats2half2_rn(p3.x + istd*(dxh3[k].x - xh3[k].x*m2), p3.y + istd*(dxh3[k].y - xh3[k].y*m2));\n"
                      "                din_v4[idx4] = out.u;\n"
                      "            }\n        }\n",
                  red_fn, k_v4, bx, C8, C8);
    } else {
        sb_printf(sb, "        float m1 = %s(loc_m1, s_red) * inv_C;\n"
                      "        float m2 = %s(loc_m2, s_red) * inv_C;\n"
                      "        float istd = save_istd_s0[row];\n"
                      "        #pragma unroll\n        for (int k = 0; k < %d; k++) {\n"
                      "            int tid4 = k * %d + threadIdx.x;\n"
                      "            if (tid4 < %d) {\n"
                      "                int idx4 = row * %d + tid4;\n"
                      "                union { uint4 u; __half2 h[4]; } prev, out;\n"
                      "                prev.u = din_v4[idx4];\n"
                      "                float2 p0 = __half22float2(prev.h[0]), p1 = __half22float2(prev.h[1]);\n"
                      "                float2 p2 = __half22float2(prev.h[2]), p3 = __half22float2(prev.h[3]);\n"
                      "                out.h[0] = __floats2half2_rn(p0.x + istd*(dxh0[k].x - m1 - xh0[k].x*m2), p0.y + istd*(dxh0[k].y - m1 - xh0[k].y*m2));\n"
                      "                out.h[1] = __floats2half2_rn(p1.x + istd*(dxh1[k].x - m1 - xh1[k].x*m2), p1.y + istd*(dxh1[k].y - m1 - xh1[k].y*m2));\n"
                      "                out.h[2] = __floats2half2_rn(p2.x + istd*(dxh2[k].x - m1 - xh2[k].x*m2), p2.y + istd*(dxh2[k].y - m1 - xh2[k].y*m2));\n"
                      "                out.h[3] = __floats2half2_rn(p3.x + istd*(dxh3[k].x - m1 - xh3[k].x*m2), p3.y + istd*(dxh3[k].y - m1 - xh3[k].y*m2));\n"
                      "                din_v4[idx4] = out.u;\n"
                      "            }\n        }\n",
                  red_fn, red_fn, k_v4, bx, C8, C8);
    }
    sb_printf(sb, "    }\n");

    if (f & RES_PARAM_WEIGHT) {
        sb_printf(sb, "    #pragma unroll\n    for (int k = 0; k < %d; k++) {\n"
                      "        int tid4 = k * %d + threadIdx.x;\n"
                      "        if (tid4 < %d) {\n"
                      "            int base = tid4 * 8;\n"
                      "            atomicAdd(&dw_vec_s0[base + 0], acc_dw0[k].x); atomicAdd(&dw_vec_s0[base + 1], acc_dw0[k].y);\n"
                      "            atomicAdd(&dw_vec_s0[base + 2], acc_dw0[k].z); atomicAdd(&dw_vec_s0[base + 3], acc_dw0[k].w);\n"
                      "            atomicAdd(&dw_vec_s0[base + 4], acc_dw1[k].x); atomicAdd(&dw_vec_s0[base + 5], acc_dw1[k].y);\n"
                      "            atomicAdd(&dw_vec_s0[base + 6], acc_dw1[k].z); atomicAdd(&dw_vec_s0[base + 7], acc_dw1[k].w);\n"
                      "        }\n    }\n", k_v4, bx, C8);
    }
    if (f & RES_PARAM_BETA) {
        sb_printf(sb, "    #pragma unroll\n    for (int k = 0; k < %d; k++) {\n"
                      "        int tid4 = k * %d + threadIdx.x;\n"
                      "        if (tid4 < %d) {\n"
                      "            int base = tid4 * 8;\n"
                      "            atomicAdd(&dbeta_vec_s0[base + 0], acc_db0[k].x); atomicAdd(&dbeta_vec_s0[base + 1], acc_db0[k].y);\n"
                      "            atomicAdd(&dbeta_vec_s0[base + 2], acc_db0[k].z); atomicAdd(&dbeta_vec_s0[base + 3], acc_db0[k].w);\n"
                      "            atomicAdd(&dbeta_vec_s0[base + 4], acc_db1[k].x); atomicAdd(&dbeta_vec_s0[base + 5], acc_db1[k].y);\n"
                      "            atomicAdd(&dbeta_vec_s0[base + 6], acc_db1[k].z); atomicAdd(&dbeta_vec_s0[base + 7], acc_db1[k].w);\n"
                      "        }\n    }\n", k_v4, bx, C8);
    }
    sb_printf(sb, "}\n#endif\n\n");
}

static void emit_cta_norm_plasma_group(const TkmGraph *g, const PlasmaGroup *pg, StrBuf *sb, int include_backward) {
    if (pg->count == 1 && !pg->is_twin_epilogue && pg->C >= 128 && (pg->C % 8) == 0 &&
        g->nodes[pg->node_ids[0]].cat == CAT_NORM) {
        emit_cta_norm_vec4_plasma_group(g, pg, sb, include_backward);
        return;
    }
    int rows = g->batch_size * pg->H * pg->W;
    int seq_len = pg->H * pg->W > 0 ? pg->H * pg->W : 1;
    int C = pg->C, C2 = C / 2;
    int k_vec = (C2 + 255) / 256;
    if (k_vec < 1) k_vec = 1;
    const char *idx_suf = (k_vec > 1) ? "[k]" : "";

    /* --- Forward Kernel (1 CTA = 1 Row, Full Cross-Warp & Cross-Chunk Reduction) --- */
    emit_sig_bounds(sb, &pg->fwd_sig, (k_vec >= 8) ? 2 : 4);
    sb_printf(sb, "    __shared__ float s_red[8];\n");
    sb_printf(sb, "    const float inv_C = %.9ef;\n", 1.0f / (float)C);
    sb_printf(sb, "    int row = blockIdx.x;\n");
    sb_printf(sb, "    if (row >= %d) return;\n", rows);
    (void)seq_len;
    if (k_vec > 1) sb_printf(sb, "    float2 cur_v[%d];\n", k_vec);
    else           sb_printf(sb, "    float2 cur_v;\n");

    sb_printf(sb, "    #pragma unroll\n    for (int k = 0; k < %d; k++) {\n", k_vec);
    sb_printf(sb, "        int tid = k * 256 + threadIdx.x;\n");
    sb_printf(sb, "        int active = (tid < %d);\n", C2);
    sb_printf(sb, "        int idx2 = row * %d + tid; (void)idx2;\n", C2);
    if (pg->is_twin_epilogue) {
        const TkmNode *mul_n = &g->nodes[pg->node_ids[0]];
        const TkmOpSpec *mspec = tkm_find_spec_for_node(g, mul_n);
        sb_printf(sb, "        float2 vl = active ? __half22float2(__ldg(&in_0[row * %d + tid])) : make_float2(0.f, 0.f);\n", C);
        sb_printf(sb, "        float2 vr = active ? __half22float2(__ldg(&in_0[row * %d + %d + tid])) : make_float2(0.f, 0.f);\n", C, C2);
        for (int i = 0; i < mul_n->left_len; i++)  emit_node_fwd_pointwise_or_subwarp(g, sb, &g->nodes[mul_n->left_nodes[i]],  100 + i, C, "vl");
        for (int i = 0; i < mul_n->right_len; i++) emit_node_fwd_pointwise_or_subwarp(g, sb, &g->nodes[mul_n->right_nodes[i]], 200 + i, C, "vr");
        if (mul_n->op == OP_USER_FLUID && mspec && mspec->fwd_expr) {
            char cv_name[24];
            snprintf(cv_name, sizeof(cv_name), "cur_v%s", idx_suf);
            sb_printf(sb, "        cur_v%s = make_float2(0.f, 0.f);\n"
                          "        if (active) {\n"
                          "          const float fval = %.9ef; (void)fval;\n", idx_suf, mul_n->fval);
            if (mspec->res_flags & RES_PARAM_WEIGHT)
                sb_printf(sb, "          float2 w_m0 = w_vec_s0[tid];\n");
            emit_multivar_pair_fwd(sb, mspec, cv_name, "vl", "vr", NULL,
                                   (mspec->res_flags & RES_PARAM_WEIGHT) ? "w_m0" : NULL, "          ");
            sb_printf(sb, "        }\n");
        } else {
            sb_printf(sb, "        cur_v%s = make_float2(vl.x * vr.x, vl.y * vr.y);\n", idx_suf);
        }
    } else {
        sb_printf(sb, "        cur_v%s = active ? __half22float2(__ldg(&in_0[idx2])) : make_float2(0.f, 0.f);\n", idx_suf);
    }
    sb_printf(sb, "    }\n");

    int start_op = pg->is_twin_epilogue ? 1 : 0;
    for (int i = start_op; i < pg->count; i++) {
        const TkmNode *n = &g->nodes[pg->node_ids[i]];
        const TkmOpSpec *spec = tkm_find_spec_for_node(g, n);
        if (n->cat == CAT_NORM) {
            uint32_t f = spec ? spec->res_flags : 0;
            if (n->op == OP_RMSNORM || n->op == OP_L2NORM) {
                sb_printf(sb, "    { // [CTA Norm s%d: %s]\n"
                              "        float loc_sq = 0.0f;\n"
                              "        #pragma unroll\n"
                              "        for (int k = 0; k < %d; k++) {\n"
                              "            int tid = k * 256 + threadIdx.x;\n"
                              "            if (tid < %d) loc_sq += cur_v%s.x * cur_v%s.x + cur_v%s.y * cur_v%s.y;\n"
                              "        }\n"
                              "        float sq = block_reduce_sum_256(loc_sq, s_red);\n"
                              "        float istd = rsqrtf(sq * inv_C + %.9ef);\n"
                              "        if (threadIdx.x == 0) save_istd_s%d[row] = istd;\n"
                              "        #pragma unroll\n"
                              "        for (int k = 0; k < %d; k++) {\n"
                              "            int tid = k * 256 + threadIdx.x;\n"
                              "            if (tid < %d) {\n"
                              "                int idx2 = row * %d + tid;\n"
                              "                float2 xh = make_float2(cur_v%s.x * istd, cur_v%s.y * istd);\n"
                              "                save_xhat_s%d[idx2] = __float22half2_rn(xh);\n",
                          i, spec->dsl_name, k_vec, C2, idx_suf, idx_suf, idx_suf, idx_suf,
                          n->fval, i, k_vec, C2, C2, idx_suf, idx_suf, i);
                if (f & RES_PARAM_WEIGHT)
                    sb_printf(sb, "                float2 gm = w_vec_s%d[tid]; cur_v%s = make_float2(xh.x * gm.x, xh.y * gm.y);\n", i, idx_suf);
                else
                    sb_printf(sb, "                cur_v%s = xh;\n", idx_suf);
                sb_printf(sb, "            }\n        }\n    }\n");
            } else {
                sb_printf(sb, "    { // [CTA Norm s%d: %s (Centered 2-Pass)]\n"
                              "        float loc_s = 0.0f;\n"
                              "        #pragma unroll\n"
                              "        for (int k = 0; k < %d; k++) {\n"
                              "            int tid = k * 256 + threadIdx.x;\n"
                              "            if (tid < %d) loc_s += cur_v%s.x + cur_v%s.y;\n"
                              "        }\n"
                              "        float m = block_reduce_sum_256(loc_s, s_red) * inv_C;\n"
                              "        float loc_vr = 0.0f;\n"
                              "        #pragma unroll\n"
                              "        for (int k = 0; k < %d; k++) {\n"
                              "            int tid = k * 256 + threadIdx.x;\n"
                              "            if (tid < %d) {\n"
                              "                float d0 = cur_v%s.x - m, d1 = cur_v%s.y - m;\n"
                              "                loc_vr += d0 * d0 + d1 * d1;\n"
                              "            }\n"
                              "        }\n"
                              "        float vr = block_reduce_sum_256(loc_vr, s_red) * inv_C;\n"
                              "        float istd = rsqrtf(vr + %.9ef);\n"
                              "        if (threadIdx.x == 0) save_istd_s%d[row] = istd;\n"
                              "        #pragma unroll\n"
                              "        for (int k = 0; k < %d; k++) {\n"
                              "            int tid = k * 256 + threadIdx.x;\n"
                              "            if (tid < %d) {\n"
                              "                int idx2 = row * %d + tid;\n"
                              "                float2 xh = make_float2((cur_v%s.x - m) * istd, (cur_v%s.y - m) * istd);\n"
                              "                save_xhat_s%d[idx2] = __float22half2_rn(xh);\n"
                              "                float2 gm = w_vec_s%d[tid], bt = beta_vec_s%d[tid];\n"
                              "                cur_v%s = make_float2(fmaf(gm.x, xh.x, bt.x), fmaf(gm.y, xh.y, bt.y));\n"
                              "            }\n        }\n    }\n",
                          i, spec->dsl_name, k_vec, C2, idx_suf, idx_suf,
                          k_vec, C2, idx_suf, idx_suf, n->fval, i,
                          k_vec, C2, C2, idx_suf, idx_suf, i, i, i, idx_suf);
            }
        } else {
            char vname[16];
            snprintf(vname, sizeof(vname), "cur_v%s", idx_suf);
            sb_printf(sb, "    #pragma unroll\n    for (int k = 0; k < %d; k++) {\n"
                          "        int tid = k * 256 + threadIdx.x;\n"
                          "        int active = (tid < %d);\n"
                          "        int idx2 = row * %d + tid; (void)idx2;\n",
                      k_vec, C2, C2);
            emit_node_fwd_pointwise_or_subwarp(g, sb, n, i, C, vname);
            sb_printf(sb, "    }\n");
        }
    }

    sb_printf(sb, "    #pragma unroll\n    for (int k = 0; k < %d; k++) {\n"
                  "        int tid = k * 256 + threadIdx.x;\n"
                  "        if (tid < %d) out_0[row * %d + tid] = __float22half2_rn(cur_v%s);\n"
                  "    }\n}\n\n", k_vec, C2, C2, idx_suf);

    if (!include_backward) return;
    sb_printf(sb, "#ifndef TKM_INFER_ONLY\n");
    /* --- Backward Kernel (Grid-Stride Over Rows, 1 CTA = 1 Row per Iteration) --- */
    emit_sig_bounds(sb, &pg->bwd_sig, (k_vec >= 8) ? 1 : ((k_vec >= 4) ? 2 : 4));
    sb_printf(sb, "    __shared__ float s_red[8];\n");
    sb_printf(sb, "    const float inv_C = %.9ef; (void)replay_in_0;\n", 1.0f / (float)C);
    for (int i = 0; i < pg->bwd_sig.num_args; i++) {
        if (pg->bwd_sig.args[i].kind == KARG_BIAS) sb_printf(sb, "    (void)%s;\n", pg->bwd_sig.args[i].c_name);
    }
    sb_printf(sb, "    {\n");
    if (pg->is_twin_epilogue) {
        const TkmNode *mul_n = &g->nodes[pg->node_ids[0]];
        for (int i = 0; i < mul_n->left_len; i++)  emit_node_bwd_acc_decl(g, sb, &g->nodes[mul_n->left_nodes[i]],  100 + i, k_vec);
        for (int i = 0; i < mul_n->right_len; i++) emit_node_bwd_acc_decl(g, sb, &g->nodes[mul_n->right_nodes[i]], 200 + i, k_vec);
    }
    for (int i = 0; i < pg->count; i++) emit_node_bwd_acc_decl(g, sb, &g->nodes[pg->node_ids[i]], i, k_vec);

    sb_printf(sb, "        for (int row = blockIdx.x; row < %d; row += gridDim.x) {\n", rows);
    if (k_vec > 1) sb_printf(sb, "            float2 cur_dy[%d];\n", k_vec);
    else           sb_printf(sb, "            float2 cur_dy;\n");
    sb_printf(sb, "            #pragma unroll\n            for (int k = 0; k < %d; k++) {\n"
                  "                int tid = k * 256 + threadIdx.x;\n"
                  "                cur_dy%s = (tid < %d) ? __half22float2(__ldg(&dout_0[row * %d + tid])) : make_float2(0.f, 0.f);\n"
                  "            }\n", k_vec, idx_suf, C2, C2);

    if (pg->is_twin_epilogue) {
        const TkmNode *mul_n = &g->nodes[pg->node_ids[0]];
        if (k_vec > 1) {
            sb_printf(sb, "            float2 vl_end[%d], vr_end[%d], vp_0[%d]; (void)vp_0;\n", k_vec, k_vec, k_vec);
        } else {
            sb_printf(sb, "            float2 vl_end, vr_end, vp_0; (void)vp_0;\n");
        }
        sb_printf(sb, "            #pragma unroll\n            for (int k = 0; k < %d; k++) {\n"
                      "                int tid = k * 256 + threadIdx.x; int active = (tid < %d); int idx2 = row * %d + tid; (void)idx2;\n"
                      "                float2 vl = active ? __half22float2(__ldg(&replay_in_0[row * %d + tid])) : make_float2(0.f, 0.f);\n"
                      "                float2 vr = active ? __half22float2(__ldg(&replay_in_0[row * %d + %d + tid])) : make_float2(0.f, 0.f);\n",
                  k_vec, C2, C2, C, C, C2);
        for (int i = 0; i < mul_n->left_len; i++)  emit_replay_step(g, sb, &g->nodes[mul_n->left_nodes[i]],  100 + i, C, "vl");
        for (int i = 0; i < mul_n->right_len; i++) emit_replay_step(g, sb, &g->nodes[mul_n->right_nodes[i]], 200 + i, C, "vr");
        sb_printf(sb, "                vl_end%s = vl; vr_end%s = vr;\n", idx_suf, idx_suf);
        {
            const TkmOpSpec *mspec = tkm_find_spec_for_node(g, mul_n);
            if (mul_n->op == OP_USER_FLUID && mspec && mspec->fwd_expr) {
                char vp_name[24];
                snprintf(vp_name, sizeof(vp_name), "vp_0%s", idx_suf);
                sb_printf(sb, "                vp_0%s = make_float2(0.f, 0.f);\n"
                              "                if (active) {\n"
                              "                  const float fval = %.9ef; (void)fval;\n", idx_suf, mul_n->fval);
                if (mspec->res_flags & RES_PARAM_WEIGHT)
                    sb_printf(sb, "                  float2 w_m0 = w_vec_s0[tid];\n");
                emit_multivar_pair_fwd(sb, mspec, vp_name, "vl", "vr", NULL,
                                       (mspec->res_flags & RES_PARAM_WEIGHT) ? "w_m0" : NULL, "                  ");
                sb_printf(sb, "                }\n            }\n");
            } else {
                sb_printf(sb, "                vp_0%s = make_float2(vl.x * vr.x, vl.y * vr.y);\n            }\n", idx_suf);
            }
        }

        for (int i = 1; i < pg->count; i++) {
            if (k_vec > 1) {
                sb_printf(sb, "            float2 vp_%d[%d]; (void)vp_%d;\n", i, k_vec, i);
            } else {
                sb_printf(sb, "            float2 vp_%d; (void)vp_%d;\n", i, i);
            }
            char vn[24]; snprintf(vn, sizeof(vn), "vp_%d%s", i, idx_suf);
            sb_printf(sb, "            #pragma unroll\n            for (int k = 0; k < %d; k++) {\n"
                          "                int tid = k * 256 + threadIdx.x; int active = (tid < %d); int idx2 = row * %d + tid; (void)idx2;\n"
                          "                vp_%d%s = vp_%d%s;\n",
                      k_vec, C2, C2, i, idx_suf, i - 1, idx_suf);
            emit_replay_step(g, sb, &g->nodes[pg->node_ids[i]], i, C, vn);
            sb_printf(sb, "            }\n");
        }
    } else {
        if (k_vec > 1) sb_printf(sb, "            float2 v_0[%d]; (void)v_0;\n", k_vec);
        else           sb_printf(sb, "            float2 v_0; (void)v_0;\n");
        sb_printf(sb, "            #pragma unroll\n            for (int k = 0; k < %d; k++) {\n"
                      "                int tid = k * 256 + threadIdx.x;\n"
                      "                v_0%s = (tid < %d) ? __half22float2(__ldg(&replay_in_0[row * %d + tid])) : make_float2(0.f, 0.f);\n"
                      "            }\n", k_vec, idx_suf, C2, C2);
        for (int i = 0; i < pg->count; i++) {
            if (k_vec > 1) sb_printf(sb, "            float2 v_%d[%d]; (void)v_%d;\n", i + 1, k_vec, i + 1);
            else           sb_printf(sb, "            float2 v_%d; (void)v_%d;\n", i + 1, i + 1);
            char vn[24]; snprintf(vn, sizeof(vn), "v_%d%s", i + 1, idx_suf);
            sb_printf(sb, "            #pragma unroll\n            for (int k = 0; k < %d; k++) {\n"
                          "                int tid = k * 256 + threadIdx.x; int active = (tid < %d); int idx2 = row * %d + tid; (void)idx2;\n"
                          "                v_%d%s = v_%d%s;\n",
                      k_vec, C2, C2, i + 1, idx_suf, i, idx_suf);
            emit_replay_step(g, sb, &g->nodes[pg->node_ids[i]], i, C, vn);
            sb_printf(sb, "            }\n");
        }
    }

    for (int i = pg->count - 1; i >= start_op; i--) {
        const TkmNode *n = &g->nodes[pg->node_ids[i]];
        const TkmOpSpec *spec = tkm_find_spec_for_node(g, n);
        if (n->cat == CAT_NORM) {
            uint32_t f = spec ? spec->res_flags : 0;
            sb_printf(sb, "            { // [Bwd CTA Norm s%d: %s]\n", i, spec->dsl_name);
            if (k_vec > 1) sb_printf(sb, "                float2 xh[%d], dxh[%d];\n", k_vec, k_vec);
            else           sb_printf(sb, "                float2 xh, dxh;\n");
            sb_printf(sb, "                float loc_m1 = 0.0f, loc_m2 = 0.0f; (void)loc_m1;\n"
                          "                #pragma unroll\n"
                          "                for (int k = 0; k < %d; k++) {\n"
                          "                    int tid = k * 256 + threadIdx.x;\n"
                          "                    if (tid < %d) {\n"
                          "                        int idx2 = row * %d + tid;\n"
                          "                        xh%s = __half22float2(__ldg(&save_xhat_s%d[idx2]));\n",
                      k_vec, C2, C2, idx_suf, i);
            if (f & RES_PARAM_WEIGHT) {
                sb_printf(sb, "                        float2 gm = w_vec_s%d[tid];\n"
                              "                        acc_dw_s%d%s.x += cur_dy%s.x * xh%s.x; acc_dw_s%d%s.y += cur_dy%s.y * xh%s.y;\n"
                              "                        dxh%s = make_float2(cur_dy%s.x * gm.x, cur_dy%s.y * gm.y);\n",
                          i, i, idx_suf, idx_suf, idx_suf, i, idx_suf, idx_suf, idx_suf, idx_suf, idx_suf, idx_suf);
            } else {
                sb_printf(sb, "                        dxh%s = cur_dy%s;\n", idx_suf, idx_suf);
            }
            if (f & RES_PARAM_BETA) {
                sb_printf(sb, "                        acc_dbeta_s%d%s.x += cur_dy%s.x; acc_dbeta_s%d%s.y += cur_dy%s.y;\n",
                          i, idx_suf, idx_suf, i, idx_suf, idx_suf);
            }
            sb_printf(sb, "                        loc_m1 += dxh%s.x + dxh%s.y;\n"
                          "                        loc_m2 += dxh%s.x * xh%s.x + dxh%s.y * xh%s.y;\n"
                          "                    }\n                }\n",
                      idx_suf, idx_suf, idx_suf, idx_suf, idx_suf, idx_suf);
            if (n->op == OP_RMSNORM || n->op == OP_L2NORM) {
                sb_printf(sb, "                float m2 = block_reduce_sum_256(loc_m2, s_red) * inv_C;\n"
                              "                float istd = save_istd_s%d[row];\n"
                              "                #pragma unroll\n"
                              "                for (int k = 0; k < %d; k++) {\n"
                              "                    int tid = k * 256 + threadIdx.x;\n"
                              "                    if (tid < %d) cur_dy%s = make_float2(istd * (dxh%s.x - xh%s.x * m2), istd * (dxh%s.y - xh%s.y * m2));\n"
                              "                }\n            }\n",
                          i, k_vec, C2, idx_suf, idx_suf, idx_suf, idx_suf, idx_suf);
            } else {
                sb_printf(sb, "                float m1 = block_reduce_sum_256(loc_m1, s_red) * inv_C;\n"
                              "                float m2 = block_reduce_sum_256(loc_m2, s_red) * inv_C;\n"
                              "                float istd = save_istd_s%d[row];\n"
                              "                #pragma unroll\n"
                              "                for (int k = 0; k < %d; k++) {\n"
                              "                    int tid = k * 256 + threadIdx.x;\n"
                              "                    if (tid < %d) cur_dy%s = make_float2(istd * (dxh%s.x - m1 - xh%s.x * m2), istd * (dxh%s.y - m1 - xh%s.y * m2));\n"
                              "                }\n            }\n",
                          i, k_vec, C2, idx_suf, idx_suf, idx_suf, idx_suf, idx_suf);
            }
        } else {
            char pv[24], gv[24];
            if (pg->is_twin_epilogue) snprintf(pv, sizeof(pv), "vp_%d%s", i - 1, idx_suf);
            else                      snprintf(pv, sizeof(pv), "v_%d%s",  i,     idx_suf);
            snprintf(gv, sizeof(gv), "cur_dy%s", idx_suf);
            sb_printf(sb, "            #pragma unroll\n            for (int k = 0; k < %d; k++) {\n"
                          "                int tid = k * 256 + threadIdx.x; int active = (tid < %d); int idx2 = row * %d + tid; (void)idx2;\n",
                      k_vec, C2, C2);
            emit_node_bwd_pointwise_or_subwarp(g, sb, n, i, C, gv, pv, idx_suf);
            sb_printf(sb, "            }\n");
        }
    }

    if (pg->is_twin_epilogue) {
        const TkmNode *mul_n = &g->nodes[pg->node_ids[0]];
        sb_printf(sb, "            #pragma unroll\n            for (int k = 0; k < %d; k++) {\n"
                      "                int tid = k * 256 + threadIdx.x; int active = (tid < %d); int idx2 = row * %d + tid; (void)idx2;\n"
                      "                float2 vl_0 = active ? __half22float2(__ldg(&replay_in_0[row * %d + tid])) : make_float2(0.f, 0.f);\n",
                  k_vec, C2, C2, C);
        for (int i = 0; i < mul_n->left_len; i++) {
            sb_printf(sb, "                float2 vl_%d = vl_%d; (void)vl_%d;\n", i + 1, i, i + 1);
            char vn[16]; snprintf(vn, sizeof(vn), "vl_%d", i + 1);
            emit_replay_step(g, sb, &g->nodes[mul_n->left_nodes[i]], 100 + i, C, vn);
        }
        sb_printf(sb, "                float2 vr_0 = active ? __half22float2(__ldg(&replay_in_0[row * %d + %d + tid])) : make_float2(0.f, 0.f);\n", C, C2);
        for (int i = 0; i < mul_n->right_len; i++) {
            sb_printf(sb, "                float2 vr_%d = vr_%d; (void)vr_%d;\n", i + 1, i, i + 1);
            char vn[16]; snprintf(vn, sizeof(vn), "vr_%d", i + 1);
            emit_replay_step(g, sb, &g->nodes[mul_n->right_nodes[i]], 200 + i, C, vn);
        }
        {
            const TkmOpSpec *mspec = tkm_find_spec_for_node(g, mul_n);
            if (mul_n->op == OP_USER_FLUID && mspec && mspec->fwd_expr) {
                char cdy_name[24], vl_name[24], vr_name[24], dw_name[24];
                snprintf(cdy_name, sizeof(cdy_name), "cur_dy%s", idx_suf);
                snprintf(vl_name, sizeof(vl_name), "vl_end%s", idx_suf);
                snprintf(vr_name, sizeof(vr_name), "vr_end%s", idx_suf);
                snprintf(dw_name, sizeof(dw_name), "acc_dw_s0%s", idx_suf);
                sb_printf(sb, "                float2 dvl = make_float2(0.f, 0.f), dvr = make_float2(0.f, 0.f);\n"
                              "                if (active) {\n"
                              "                  const float fval = %.9ef; (void)fval;\n", mul_n->fval);
                if (mspec->res_flags & RES_PARAM_WEIGHT)
                    sb_printf(sb, "                  float2 w_m0 = w_vec_s0[tid];\n");
                emit_multivar_pair_bwd(sb, mspec, cdy_name, vl_name, vr_name, NULL,
                                       "dvl", "dvr", NULL,
                                       (mspec->res_flags & RES_PARAM_WEIGHT) ? "w_m0" : NULL,
                                       (mspec->res_flags & RES_PARAM_WEIGHT) ? dw_name : NULL,
                                       "                  ");
                sb_printf(sb, "                }\n");
            } else {
                sb_printf(sb, "                float2 dvl = make_float2(cur_dy%s.x * vr_end%s.x, cur_dy%s.y * vr_end%s.y);\n"
                              "                float2 dvr = make_float2(cur_dy%s.x * vl_end%s.x, cur_dy%s.y * vl_end%s.y);\n",
                          idx_suf, idx_suf, idx_suf, idx_suf, idx_suf, idx_suf, idx_suf, idx_suf);
            }
        }
        for (int i = mul_n->left_len - 1; i >= 0; i--) {
            char pv[16]; snprintf(pv, sizeof(pv), "vl_%d", i);
            emit_node_bwd_pointwise_or_subwarp(g, sb, &g->nodes[mul_n->left_nodes[i]], 100 + i, C, "dvl", pv, idx_suf);
        }
        for (int i = mul_n->right_len - 1; i >= 0; i--) {
            char pv[16]; snprintf(pv, sizeof(pv), "vr_%d", i);
            emit_node_bwd_pointwise_or_subwarp(g, sb, &g->nodes[mul_n->right_nodes[i]], 200 + i, C, "dvr", pv, idx_suf);
        }
        sb_printf(sb, "                if (active) {\n"
                      "                    float2 pl = __half22float2(din_0[row * %d + tid]);\n"
                      "                    float2 pr = __half22float2(din_0[row * %d + %d + tid]);\n"
                      "                    din_0[row * %d + tid]       = __floats2half2_rn(pl.x + dvl.x, pl.y + dvl.y);\n"
                      "                    din_0[row * %d + %d + tid]  = __floats2half2_rn(pr.x + dvr.x, pr.y + dvr.y);\n"
                      "                }\n            }\n", C, C, C2, C, C, C2);
    } else {
        sb_printf(sb, "            #pragma unroll\n            for (int k = 0; k < %d; k++) {\n"
                      "                int tid = k * 256 + threadIdx.x;\n"
                      "                if (tid < %d) {\n"
                      "                    int idx2 = row * %d + tid;\n"
                      "                    float2 prev_d = __half22float2(din_0[idx2]);\n"
                      "                    din_0[idx2] = __floats2half2_rn(prev_d.x + cur_dy%s.x, prev_d.y + cur_dy%s.y);\n"
                      "                }\n            }\n",
                  k_vec, C2, C2, idx_suf, idx_suf);
    }
    sb_printf(sb, "        }\n");

    if (pg->is_twin_epilogue) {
        const TkmNode *mul_n = &g->nodes[pg->node_ids[0]];
        for (int i = 0; i < mul_n->left_len; i++)  emit_node_bwd_acc_flush(g, sb, &g->nodes[mul_n->left_nodes[i]],  100 + i, 0, 1, C2, k_vec);
        for (int i = 0; i < mul_n->right_len; i++) emit_node_bwd_acc_flush(g, sb, &g->nodes[mul_n->right_nodes[i]], 200 + i, 0, 1, C2, k_vec);
    }
    for (int i = 0; i < pg->count; i++) emit_node_bwd_acc_flush(g, sb, &g->nodes[pg->node_ids[i]], i, 0, 1, C2, k_vec);
    sb_printf(sb, "    }\n}\n#endif\n\n");
}

static void emit_plasma_group(const TkmGraph *g, const PlasmaGroup *pg, StrBuf *sb, int include_backward) {
    if (pg->is_coord_group) { emit_coord_plasma_group(g, pg, sb, include_backward); return; }
    if (pg->is_qkv_prep)    { emit_qkv_prep_plasma_group(g, pg, sb, include_backward); return; }

    int rows = g->batch_size * pg->H * pg->W;
    int seq_len = pg->H * pg->W > 0 ? pg->H * pg->W : 1;
    int C = pg->C, C2 = C / 2;
    int subwarp_mode = (C2 > 0 && C2 <= 32 && (256 % C2 == 0));
    if (!subwarp_mode && pg->has_norm) {
        emit_cta_norm_plasma_group(g, pg, sb, include_backward);
        return;
    }

    int shfl_span = subwarp_mode ? (C2 / 2) : 16;
    int aligned_c2 = ((C2 + 255) / 256) * 256;

    emit_sig(sb, &pg->fwd_sig);
    sb_printf(sb, "    const float inv_C = %.9ef; (void)inv_C;\n", 1.0f / (float)C);
    sb_printf(sb, "    #define row_reduce_sum(val) subwarp_reduce_sum((val), %d)\n", shfl_span);
    (void)seq_len;

    if (pg->is_vec4_pointwise) {
        /* 128-bit uint4 (4 x __half2 = 8 x FP16/BF16) vectorized pointwise forward path.
         * Precondition (verified in build_group_abi): in_0 and out_0 are 256B-aligned dense
         * [rows, C] arena buffers with contiguous row stride == C (C % 8 == 0, no view offset). */
        int C8 = C / 8;
        sb_printf(sb, "    const uint4* __restrict__ in_u4 = (const uint4*)in_0;\n");
        sb_printf(sb, "    uint4* __restrict__ out_u4 = (uint4*)out_0;\n");
        sb_printf(sb, "    int base_row = blockIdx.x * %d;\n", TKM_ROWS_PER_CTA);
        sb_printf(sb, "    for (int tid4 = threadIdx.x; tid4 < %d; tid4 += 256) {\n", C8);
        sb_printf(sb, "        for (int r = 0; r < %d; r++) {\n", TKM_ROWS_PER_CTA);
        sb_printf(sb, "            int row = base_row + r;\n");
        sb_printf(sb, "            if (row >= %d) break;\n", rows);
        sb_printf(sb, "            int idx4 = row * %d + tid4;\n", C8);
        sb_printf(sb, "            uint4 raw_in = __ldg_u4(&in_u4[idx4]);\n");
        sb_printf(sb, "            __half2 h_in[4];\n");
        sb_printf(sb, "            h_in[0] = __u32_as_h2(raw_in.x); h_in[1] = __u32_as_h2(raw_in.y);\n");
        sb_printf(sb, "            h_in[2] = __u32_as_h2(raw_in.z); h_in[3] = __u32_as_h2(raw_in.w);\n");
        sb_printf(sb, "            uint4 raw_out;\n");
        sb_printf(sb, "            #pragma unroll\n");
        sb_printf(sb, "            for (int u = 0; u < 4; u++) {\n");
        sb_printf(sb, "                int tid = tid4 * 4 + u;\n");
        sb_printf(sb, "                int idx2 = row * %d + tid;\n", C2);
        sb_printf(sb, "                int active = 1;\n");
        sb_printf(sb, "                float2 cur_v = __half22float2(h_in[u]);\n");
        for (int i = 0; i < pg->count; i++) emit_node_fwd_pointwise_or_subwarp(g, sb, &g->nodes[pg->node_ids[i]], i, C, "cur_v");
        sb_printf(sb, "                __half2 ho = __float22half2_rn(cur_v);\n");
        sb_printf(sb, "                if (u == 0) raw_out.x = __h2_as_u32(ho);\n");
        sb_printf(sb, "                else if (u == 1) raw_out.y = __h2_as_u32(ho);\n");
        sb_printf(sb, "                else if (u == 2) raw_out.z = __h2_as_u32(ho);\n");
        sb_printf(sb, "                else raw_out.w = __h2_as_u32(ho);\n");
        sb_printf(sb, "            }\n");
        sb_printf(sb, "            out_u4[idx4] = raw_out;\n");
        sb_printf(sb, "        }\n    }\n    #undef row_reduce_sum\n}\n\n");
    } else {
        if (subwarp_mode) {
            int rows_per_blk = 256 / C2;
            sb_printf(sb, "    int row = blockIdx.x * %d + (threadIdx.x / %d);\n", rows_per_blk, C2);
            sb_printf(sb, "    int tid = threadIdx.x %% %d;\n", C2);
            sb_printf(sb, "    int active = (row < %d);\n    {\n        {\n", rows);
        } else {
            sb_printf(sb, "    int base_row = blockIdx.x * %d;\n", TKM_ROWS_PER_CTA);
            sb_printf(sb, "    for (int tid = threadIdx.x; tid < %d; tid += 256) {\n", aligned_c2);
            sb_printf(sb, "        for (int r = 0; r < %d; r++) {\n", TKM_ROWS_PER_CTA);
            sb_printf(sb, "            int row = base_row + r;\n");
            sb_printf(sb, "            int active = (row < %d) && (tid < %d);\n", rows, C2);
        }
        sb_printf(sb, "            int idx2 = row * %d + tid;\n", C2);

        if (pg->is_twin_epilogue) {
            const TkmNode *mul_n = &g->nodes[pg->node_ids[0]];
            const TkmOpSpec *mspec = tkm_find_spec_for_node(g, mul_n);
            sb_printf(sb, "            float2 vl = active ? __half22float2(__ldg(&in_0[row * %d + tid])) : make_float2(0.f, 0.f);\n", C);
            sb_printf(sb, "            float2 vr = active ? __half22float2(__ldg(&in_0[row * %d + %d + tid])) : make_float2(0.f, 0.f);\n", C, C2);
            for (int i = 0; i < mul_n->left_len; i++)  emit_node_fwd_pointwise_or_subwarp(g, sb, &g->nodes[mul_n->left_nodes[i]],  100 + i, C, "vl");
            for (int i = 0; i < mul_n->right_len; i++) emit_node_fwd_pointwise_or_subwarp(g, sb, &g->nodes[mul_n->right_nodes[i]], 200 + i, C, "vr");
            if (mul_n->op == OP_USER_FLUID && mspec && mspec->fwd_expr) {
                sb_printf(sb, "            float2 cur_v = make_float2(0.f, 0.f);\n"
                              "            if (active) {\n"
                              "              const float fval = %.9ef; (void)fval;\n", mul_n->fval);
                if (mspec->res_flags & RES_PARAM_WEIGHT)
                    sb_printf(sb, "              float2 w_m0 = w_vec_s0[tid];\n");
                emit_multivar_pair_fwd(sb, mspec, "cur_v", "vl", "vr", NULL,
                                       (mspec->res_flags & RES_PARAM_WEIGHT) ? "w_m0" : NULL, "              ");
                sb_printf(sb, "            }\n");
            } else {
                sb_printf(sb, "            float2 cur_v = make_float2(vl.x * vr.x, vl.y * vr.y);\n");
            }
            for (int i = 1; i < pg->count; i++) emit_node_fwd_pointwise_or_subwarp(g, sb, &g->nodes[pg->node_ids[i]], i, C, "cur_v");
        } else {
            sb_printf(sb, "            float2 cur_v = active ? __half22float2(__ldg(&in_0[idx2])) : make_float2(0.f, 0.f);\n");
            for (int i = 0; i < pg->count; i++) emit_node_fwd_pointwise_or_subwarp(g, sb, &g->nodes[pg->node_ids[i]], i, C, "cur_v");
        }
        sb_printf(sb, "            if (active) out_0[idx2] = __float22half2_rn(cur_v);\n        }\n    }\n    #undef row_reduce_sum\n}\n\n");
    }

    if (!include_backward) return;
    sb_printf(sb, "#ifndef TKM_INFER_ONLY\n");
    emit_sig(sb, &pg->bwd_sig);
    sb_printf(sb, "    const float inv_C = %.9ef; (void)inv_C; (void)replay_in_0;\n", 1.0f / (float)C);
    sb_printf(sb, "    #define row_reduce_sum(val) subwarp_reduce_sum((val), %d)\n", shfl_span);
    for (int i = 0; i < pg->bwd_sig.num_args; i++) {
        if (pg->bwd_sig.args[i].kind == KARG_BIAS) sb_printf(sb, "    (void)%s;\n", pg->bwd_sig.args[i].c_name);
    }

    if (subwarp_mode) {
        sb_printf(sb, "    int tid = threadIdx.x %% %d;\n", C2);
        sb_printf(sb, "    {\n");
    } else {
        sb_printf(sb, "    int base_row = blockIdx.x * %d;\n", TKM_ROWS_PER_CTA);
        sb_printf(sb, "    for (int tid = threadIdx.x; tid < %d; tid += 256) {\n", aligned_c2);
    }

    if (pg->is_twin_epilogue) {
        const TkmNode *mul_n = &g->nodes[pg->node_ids[0]];
        for (int i = 0; i < mul_n->left_len; i++)  emit_node_bwd_acc_decl(g, sb, &g->nodes[mul_n->left_nodes[i]],  100 + i, 1);
        for (int i = 0; i < mul_n->right_len; i++) emit_node_bwd_acc_decl(g, sb, &g->nodes[mul_n->right_nodes[i]], 200 + i, 1);
    }
    for (int i = 0; i < pg->count; i++) emit_node_bwd_acc_decl(g, sb, &g->nodes[pg->node_ids[i]], i, 1);

    if (subwarp_mode) {
        int rows_per_blk = 256 / C2;
        sb_printf(sb, "    for (int blk = blockIdx.x; blk < %d; blk += gridDim.x) {\n", (rows + rows_per_blk - 1) / rows_per_blk);
        sb_printf(sb, "        int row = blk * %d + (threadIdx.x / %d);\n", rows_per_blk, C2);
        sb_printf(sb, "        int active = (row < %d);\n", rows);
    } else {
        sb_printf(sb, "        for (int r = 0; r < %d; r++) {\n", TKM_ROWS_PER_CTA);
        sb_printf(sb, "            int row = base_row + r;\n");
        sb_printf(sb, "            int active = (row < %d) && (tid < %d);\n", rows, C2);
    }
    sb_printf(sb, "            int idx2 = row * %d + tid;\n", C2);
    sb_printf(sb, "            float2 cur_dy = active ? __half22float2(__ldg(&dout_0[idx2])) : make_float2(0.f, 0.f);\n");

    if (pg->is_twin_epilogue) {
        const TkmNode *mul_n = &g->nodes[pg->node_ids[0]];
        sb_printf(sb, "            float2 vl_0 = active ? __half22float2(__ldg(&replay_in_0[row * %d + tid])) : make_float2(0.f, 0.f); (void)vl_0;\n", C);
        for (int i = 0; i < mul_n->left_len; i++) {
            sb_printf(sb, "            float2 vl_%d = vl_%d; (void)vl_%d;\n", i + 1, i, i + 1);
            char vn[16]; snprintf(vn, sizeof(vn), "vl_%d", i + 1);
            emit_replay_step(g, sb, &g->nodes[mul_n->left_nodes[i]], 100 + i, C, vn);
        }
        sb_printf(sb, "            float2 vr_0 = active ? __half22float2(__ldg(&replay_in_0[row * %d + %d + tid])) : make_float2(0.f, 0.f); (void)vr_0;\n", C, C2);
        for (int i = 0; i < mul_n->right_len; i++) {
            sb_printf(sb, "            float2 vr_%d = vr_%d; (void)vr_%d;\n", i + 1, i, i + 1);
            char vn[16]; snprintf(vn, sizeof(vn), "vr_%d", i + 1);
            emit_replay_step(g, sb, &g->nodes[mul_n->right_nodes[i]], 200 + i, C, vn);
        }
        const TkmOpSpec *mspec = tkm_find_spec_for_node(g, mul_n);
        if (mul_n->op == OP_USER_FLUID && mspec && mspec->fwd_expr) {
            char vln[16], vrn[16];
            snprintf(vln, sizeof(vln), "vl_%d", mul_n->left_len);
            snprintf(vrn, sizeof(vrn), "vr_%d", mul_n->right_len);
            sb_printf(sb, "            float2 vp_0 = make_float2(0.f, 0.f); (void)vp_0;\n"
                          "            if (active) {\n"
                          "              const float fval = %.9ef; (void)fval;\n", mul_n->fval);
            if (mspec->res_flags & RES_PARAM_WEIGHT)
                sb_printf(sb, "              float2 w_m0 = w_vec_s0[tid];\n");
            emit_multivar_pair_fwd(sb, mspec, "vp_0", vln, vrn, NULL,
                                   (mspec->res_flags & RES_PARAM_WEIGHT) ? "w_m0" : NULL, "              ");
            sb_printf(sb, "            }\n");
        } else {
            sb_printf(sb, "            float2 vp_0 = make_float2(vl_%d.x * vr_%d.x, vl_%d.y * vr_%d.y); (void)vp_0;\n",
                      mul_n->left_len, mul_n->right_len, mul_n->left_len, mul_n->right_len);
        }
        for (int i = 1; i < pg->count; i++) {
            sb_printf(sb, "            float2 vp_%d = vp_%d; (void)vp_%d;\n", i, i - 1, i);
            char vn[16]; snprintf(vn, sizeof(vn), "vp_%d", i);
            emit_replay_step(g, sb, &g->nodes[pg->node_ids[i]], i, C, vn);
        }
        for (int i = pg->count - 1; i >= 1; i--) {
            char pv[16]; snprintf(pv, sizeof(pv), "vp_%d", i - 1);
            emit_node_bwd_pointwise_or_subwarp(g, sb, &g->nodes[pg->node_ids[i]], i, C, "cur_dy", pv, "");
        }
        if (mul_n->op == OP_USER_FLUID && mspec && mspec->fwd_expr) {
            char vln[16], vrn[16];
            snprintf(vln, sizeof(vln), "vl_%d", mul_n->left_len);
            snprintf(vrn, sizeof(vrn), "vr_%d", mul_n->right_len);
            sb_printf(sb, "            float2 dvl = make_float2(0.f, 0.f), dvr = make_float2(0.f, 0.f);\n"
                          "            if (active) {\n"
                          "              const float fval = %.9ef; (void)fval;\n", mul_n->fval);
            if (mspec->res_flags & RES_PARAM_WEIGHT)
                sb_printf(sb, "              float2 w_m0 = w_vec_s0[tid];\n");
            emit_multivar_pair_bwd(sb, mspec, "cur_dy", vln, vrn, NULL,
                                   "dvl", "dvr", NULL,
                                   (mspec->res_flags & RES_PARAM_WEIGHT) ? "w_m0" : NULL,
                                   (mspec->res_flags & RES_PARAM_WEIGHT) ? "acc_dw_s0" : NULL,
                                   "              ");
            sb_printf(sb, "            }\n");
        } else {
            sb_printf(sb, "            float2 dvl = make_float2(cur_dy.x * vr_%d.x, cur_dy.y * vr_%d.y);\n", mul_n->right_len, mul_n->right_len);
            sb_printf(sb, "            float2 dvr = make_float2(cur_dy.x * vl_%d.x, cur_dy.y * vl_%d.y);\n", mul_n->left_len, mul_n->left_len);
        }
        for (int i = mul_n->left_len - 1; i >= 0; i--) {
            char pv[16]; snprintf(pv, sizeof(pv), "vl_%d", i);
            emit_node_bwd_pointwise_or_subwarp(g, sb, &g->nodes[mul_n->left_nodes[i]], 100 + i, C, "dvl", pv, "");
        }
        for (int i = mul_n->right_len - 1; i >= 0; i--) {
            char pv[16]; snprintf(pv, sizeof(pv), "vr_%d", i);
            emit_node_bwd_pointwise_or_subwarp(g, sb, &g->nodes[mul_n->right_nodes[i]], 200 + i, C, "dvr", pv, "");
        }
        sb_printf(sb, "            if (active) {\n"
                      "                float2 pl = __half22float2(din_0[row * %d + tid]);\n"
                      "                float2 pr = __half22float2(din_0[row * %d + %d + tid]);\n"
                      "                din_0[row * %d + tid]      = __floats2half2_rn(pl.x + dvl.x, pl.y + dvl.y);\n"
                      "                din_0[row * %d + %d + tid] = __floats2half2_rn(pr.x + dvr.x, pr.y + dvr.y);\n"
                      "            }\n", C, C, C2, C, C, C2);
    } else {
        sb_printf(sb, "            float2 v_0 = active ? __half22float2(__ldg(&replay_in_0[idx2])) : make_float2(0.f, 0.f); (void)v_0;\n");
        for (int i = 0; i < pg->count; i++) {
            sb_printf(sb, "            float2 v_%d = v_%d; (void)v_%d;\n", i + 1, i, i + 1);
            char vn[16]; snprintf(vn, sizeof(vn), "v_%d", i + 1);
            emit_replay_step(g, sb, &g->nodes[pg->node_ids[i]], i, C, vn);
        }
        for (int i = pg->count - 1; i >= 0; i--) {
            char pv[16]; snprintf(pv, sizeof(pv), "v_%d", i);
            emit_node_bwd_pointwise_or_subwarp(g, sb, &g->nodes[pg->node_ids[i]], i, C, "cur_dy", pv, "");
        }
        sb_printf(sb, "            if (active) {\n"
                      "                float2 prev_d = __half22float2(din_0[idx2]);\n"
                      "                din_0[idx2] = __floats2half2_rn(prev_d.x + cur_dy.x, prev_d.y + cur_dy.y);\n"
                      "            }\n");
    }
    sb_printf(sb, "        }\n");

    if (pg->is_twin_epilogue) {
        const TkmNode *mul_n = &g->nodes[pg->node_ids[0]];
        for (int i = 0; i < mul_n->left_len; i++)  emit_node_bwd_acc_flush(g, sb, &g->nodes[mul_n->left_nodes[i]],  100 + i, subwarp_mode, 0, C2, 1);
        for (int i = 0; i < mul_n->right_len; i++) emit_node_bwd_acc_flush(g, sb, &g->nodes[mul_n->right_nodes[i]], 200 + i, subwarp_mode, 0, C2, 1);
    }
    for (int i = 0; i < pg->count; i++) emit_node_bwd_acc_flush(g, sb, &g->nodes[pg->node_ids[i]], i, subwarp_mode, 0, C2, 1);

    sb_printf(sb, "    }\n    #undef row_reduce_sum\n}\n#endif\n\n");
}

/* =========================================================================
   v14.0.0: Programmable Attention Hook JIT (PTX Tensor Core + Warp Fallback)
   ========================================================================= */
static void emit_attn_hook_eval(StrBuf *sb, const TkmOpSpec *spec,
                                const char *expr, const char *dst, const char *assign,
                                const char *s_expr, const char *q_expr, const char *k_expr,
                                const char *h_expr, const char *nh_expr, const char *seq_expr,
                                const char *w_expr, const char *indent) {
    if (!spec || !expr) return;
    const char *vnames[TKM_FORMULA_MAX_VARS];
    const char *cnames[TKM_FORMULA_MAX_VARS];
    int nv = 0;
    for (int i = 0; i < spec->num_params && nv < TKM_FORMULA_MAX_VARS; i++) {
        const char *pn = spec->param_names[i];
        vnames[nv] = pn;
        if      (!strcmp(pn, "s"))   cnames[nv] = s_expr;
        else if (!strcmp(pn, "q"))   cnames[nv] = q_expr;
        else if (!strcmp(pn, "k"))   cnames[nv] = k_expr;
        else if (!strcmp(pn, "h"))   cnames[nv] = h_expr;
        else if (!strcmp(pn, "nh"))  cnames[nv] = nh_expr;
        else if (!strcmp(pn, "seq")) cnames[nv] = seq_expr;
        else if (!strcmp(pn, "w"))   cnames[nv] = w_expr;
        else                         cnames[nv] = s_expr;
        nv++;
    }
    if (nv == 0) {
        vnames[0] = "x"; cnames[0] = s_expr; nv = 1;
        if (spec->res_flags & RES_PARAM_WEIGHT) { vnames[1] = "w"; cnames[1] = w_expr; nv = 2; }
    }
    const char *exprs[1] = { expr };
    const char *dsts[1]  = { dst };
    const char *asgns[1] = { assign };
    char *code = tkm_formula_emit_cuda_vars_cse(exprs, dsts, asgns, 1, vnames, cnames, nv, indent);
    if (code) {
        sb_printf(sb, "%s{ const float fval = %.9ef; (void)fval;\n%s\n%s}\n",
                  indent, spec->default_fval, code, indent);
        free(code);
    }
}

static char *diff_hook_spec_wrt(const TkmOpSpec *spec, const char *wrt_var) {
    if (!spec || !spec->fwd_expr || !wrt_var) return NULL;
    const char *vnames[TKM_FORMULA_MAX_VARS];
    int nv = 0;
    int has_wrt = 0;
    for (int i = 0; i < spec->num_params && nv < TKM_FORMULA_MAX_VARS; i++) {
        vnames[nv] = spec->param_names[i];
        if (strcmp(spec->param_names[i], wrt_var) == 0) has_wrt = 1;
        nv++;
    }
    if (nv == 0) {
        vnames[0] = "x"; nv = 1;
        if (strcmp(wrt_var, "x") == 0) has_wrt = 1;
        if (spec->res_flags & RES_PARAM_WEIGHT) {
            vnames[1] = "w"; nv = 2;
            if (strcmp(wrt_var, "w") == 0) has_wrt = 1;
        }
    }
    if (!has_wrt) {
        char *z = (char*)malloc(4);
        if (z) { z[0] = '0'; z[1] = '.'; z[2] = '0'; z[3] = '\0'; }
        return z;
    }
    return tkm_formula_diff_vars_string(spec->fwd_expr, vnames, nv, wrt_var, NULL, 0);
}

static void emit_jit_attention_hooks(const TkmGraph *g, StrBuf *sb, int include_backward) {
    for (int nid = 0; nid < g->num_nodes; nid++) {
        const TkmNode *n = &g->nodes[nid];
        if (n->dead || n->op != OP_GQA_ATTN) continue;
        if (!TKM_HAS_HOOK(n->attn_score_spec_id) && !TKM_HAS_HOOK(n->attn_mask_spec_id) && !TKM_HAS_HOOK(n->attn_norm_spec_id)) continue;

        const TkmOpSpec *sp_score = TKM_HAS_HOOK(n->attn_score_spec_id) ? tkm_find_spec_by_id(g, n->attn_score_spec_id) : NULL;
        const TkmOpSpec *sp_mask  = TKM_HAS_HOOK(n->attn_mask_spec_id)  ? tkm_find_spec_by_id(g, n->attn_mask_spec_id)  : NULL;
        const TkmOpSpec *sp_norm  = TKM_HAS_HOOK(n->attn_norm_spec_id)  ? tkm_find_spec_by_id(g, n->attn_norm_spec_id)  : NULL;

        int hd = n->head_dim;
        int hd_p16 = ((hd + 15) / 16) * 16;
        if (hd_p16 < 16) hd_p16 = 16;
        int hd_pad = (hd_p16 > 128) ? hd_p16 : (hd_p16 + 8);
        int s_pad  = (hd_p16 > 128) ? 16 : 24;
        int min_cta = (hd_p16 > 128) ? 1 : 2;
        int hd_tiles = hd_p16 / 16;
        const int query_groups = tkm_jit_query_groups(hd);
        const int query_tiles = (hd_tiles + query_groups - 1) / query_groups;
        int acc_regs = query_tiles * 8;
        int can_db = (hd <= 128 && (hd % 16) == 0);
        /* Emit the original offset-free loads for unwindowed nodes. A window
           can skip only whole 16-row tiles. The residual mask stays in the
           score loop and dKV reverses the causal direction. */
        const int seq = n->H * n->W;
        // With fewer than four full query blocks, require the second
        // block to skip at least one whole key tile. Otherwise indexing
        // can cost more than trimming a few rows in the tail block.
        const int window = n->sliding_window;
        const int clip = seq > 32 && window > 0 && window <= seq / 2 &&
                         (seq >= 4 * 32 || window - 1 <= 16);
        const char *first_key = clip ? "kv_start" : "0";
        const char *key_offset = clip ? "kv_start + " : "";
        const char *key_range = clip ?
            "    const int radius = window > 0 ? window - 1 : Seq;\n"
            "    const int kv_start = ((q_blk * 32 > radius ? q_blk * 32 - radius : 0) & ~15);\n"
            "    const int reach = (causal ? 0 : radius);\n"
            "    const int kv_end = (Seq - (q_blk * 32 + 32) <= reach) ? Seq : (q_blk * 32 + 32) + reach;\n"
            "    const int num_tiles = (kv_end - kv_start + 15) >> 4;\n"
            :
            "    const int kv_end = causal ? (((q_blk + 1) * 32 < Seq) ? ((q_blk + 1) * 32) : Seq) : Seq;\n"
            "    const int num_tiles = (kv_end + 15) >> 4;\n";
        const char *query_range = clip ?
            "        const int radius = window > 0 ? window - 1 : Seq;\n"
            "        const int q_start = causal ? kv_blk * 32 : ((kv_blk * 32 > radius ? kv_blk * 32 - radius : 0) & ~15);\n"
            "        const int reach = radius;\n"
            "        const int q_end = (Seq - (kv_blk * 32 + 32) <= reach) ? Seq : (kv_blk * 32 + 32) + reach;\n"
            "        const int num_tiles = (q_end - q_start + 15) >> 4;\n"
            :
            "        const int q_start = causal ? (kv_blk * 32) : 0;\n"
            "        if (q_start >= Seq) continue;\n"
            "        const int num_tiles = (Seq - q_start + 15) >> 4;\n";
        int use_norm = (sp_norm != NULL);
        int score_has_w = (sp_score && (sp_score->res_flags & RES_PARAM_WEIGHT));
        int norm_has_w  = (sp_norm  && (sp_norm->res_flags  & RES_PARAM_WEIGHT));
        float def_w_score = sp_score ? sp_score->default_fval : 1.0f;
        float def_w_norm  = sp_norm  ? sp_norm->default_fval  : 1.0f;

        char *dscore_ds = sp_score ? diff_hook_spec_wrt(sp_score, "s") : NULL;
        char *dscore_dw = score_has_w ? diff_hook_spec_wrt(sp_score, "w") : NULL;
        char *dnorm_ds  = sp_norm  ? diff_hook_spec_wrt(sp_norm,  "s") : NULL;
        char *dnorm_dw  = norm_has_w ? diff_hook_spec_wrt(sp_norm, "w") : NULL;

        sb_printf(sb, "// --- v14.0.0 Programmable Attention JIT (node #%d, hd=%d, pad16=%d, %s) ---\n",
                  nid, hd, hd_p16, use_norm ? "Non-Softmax attn_norm" : "Softmax + Hook");

        /* ---- Forward Kernel (Register-Tiled Accumulator, < 48 KB Static Shared Memory) ---- */
        sb_printf(sb,
            "extern \"C\" __global__ __launch_bounds__(%d, %d)\n"
            "void tkm_jit_attn_fwd_n%d_v2(\n"
            "    const __half * __restrict__ Q_ptr, const __half * __restrict__ K_ptr, const __half * __restrict__ V_ptr,\n"
            "    __half * __restrict__ out, float * __restrict__ save_lse,\n"
            "    const float * __restrict__ hook_w, const float * __restrict__ hook_w2,\n"
            "    int B, int Seq, int Q_H, int KV_H, int q_row_stride, int kv_row_stride,\n"
            "    float scale, int causal, float softcap, int window, int win_2d, int grid_w) {\n"
            "    const int HD = %d; const int HD16 = %d; const int HPAD = %d; const int SPAD = %d;\n"
            "    int q_h = blockIdx.x %% Q_H; int b = blockIdx.x / Q_H; int q_blk = blockIdx.y;\n"
            "    const int GROUPS = %d; const int TILES = %d;\n"
            "    int warp_id = (threadIdx.x >> 5) & 1; int lane = threadIdx.x & 31; int tid = threadIdx.x;\n"
            "    int kv_h = q_h / (Q_H / KV_H); int q_base = q_blk * 32 + warp_id * 16;\n"
            "    int out_stride = Q_H * HD;\n"
            "    const int slice = (tid >> 6) * TILES * 16;\n"
            /* Lanes 0..15 of each warp access adjacent floats in one row. */
            "    __shared__ float s_scale[2][16];\n" /* smem-row-only */
            "    float w_score = hook_w  ? hook_w[q_h]  : %.9ef; (void)w_score;\n"
            "    float w_norm  = hook_w2 ? hook_w2[q_h] : %.9ef; (void)w_norm;\n"
            "    alignas(16) __shared__ __half s_q[32][%d];\n"
            "%s"
            "    __shared__ float  s_scores[2][16][%d];\n"
            "    alignas(16) __shared__ __half s_p[2][16][%d];\n"
            "    float acc_out[%d];\n"
            "    #pragma unroll\n"
            "    for (int i = 0; i < %d; i++) acc_out[i] = 0.0f;\n"
            "    const __half *b_q = Q_ptr + (size_t)b * Seq * q_row_stride + q_h * HD;\n"
            "    const __half *b_k = K_ptr + (size_t)b * Seq * kv_row_stride + kv_h * HD;\n"
            "    const __half *b_v = V_ptr + (size_t)b * Seq * kv_row_stride + kv_h * HD;\n"
            "    __half *b_out = out + (size_t)b * Seq * out_stride;\n"
            "    __half hz = {0};\n"
            "    for (int i = tid; i < 32 * HD16; i += 64 * GROUPS) {\n"
            "        int r = i / HD16, c = i %% HD16; int g_r = q_blk * 32 + r;\n"
            "        s_q[r][c] = (g_r < Seq && c < HD) ? __ldg(&b_q[(size_t)g_r * q_row_stride + c]) : hz;\n"
            "    }\n"
            "    __syncthreads();\n"
            "    float m_row = -1e30f, l_row = 0.0f;\n"
            "%s",
            query_groups * 64, min_cta, nid, hd, hd_p16, hd_pad, s_pad, query_groups, query_tiles,
            def_w_score, def_w_norm,
            hd_pad,
            can_db ? "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)\n    alignas(16) __shared__ __half s_k[2][16][HPAD];\n    alignas(16) __shared__ __half s_v[2][16][HPAD];\n#else\n    alignas(16) __shared__ __half s_k[1][16][HPAD];\n    alignas(16) __shared__ __half s_v[1][16][HPAD];\n#endif\n"
                   : "    alignas(16) __shared__ __half s_k[1][16][HPAD];\n    alignas(16) __shared__ __half s_v[1][16][HPAD];\n",
            s_pad, s_pad, acc_regs, acc_regs, key_range);

        if (can_db) {
            sb_printf(sb,
                "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)\n"
                "    const int use_cp = ((((unsigned long long)b_k | (unsigned long long)b_v) & 15ULL) == 0ULL) && ((kv_row_stride & 7) == 0);\n"
                "    if (num_tiles > 0) {\n"
                "        if (use_cp) {\n"
                "            tkm_jit_load_pair_16_async(&s_k[0][0][0], &s_v[0][0][0], HPAD, b_k, kv_row_stride, b_v, kv_row_stride, %s, Seq, HD, tid);\n"
                "        } else {\n"
                "            for (int i = tid; i < 16 * HD16; i += 64 * GROUPS) {\n"
                "                int r = i / HD16, c = i %% HD16; int g_r = %sr;\n"
                "                s_k[0][r][c] = (g_r < Seq && c < HD) ? __ldg(&b_k[(size_t)g_r * kv_row_stride + c]) : hz;\n"
                "                s_v[0][r][c] = (g_r < Seq && c < HD) ? __ldg(&b_v[(size_t)g_r * kv_row_stride + c]) : hz;\n"
                "            }\n"
                "        }\n"
                "    }\n"
                "#endif\n"
                "    for (int t_idx = 0; t_idx < num_tiles; t_idx++) {\n"
                "        int kv_base = %st_idx * 16;\n"
                "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)\n"
                "        int cur = t_idx & 1;\n"
                "        if (use_cp) {\n"
                "            if (t_idx + 1 < num_tiles) {\n"
                "                tkm_jit_load_pair_16_async(&s_k[cur ^ 1][0][0], &s_v[cur ^ 1][0][0], HPAD, b_k, kv_row_stride, b_v, kv_row_stride, kv_base + 16, Seq, HD, tid);\n"
                "                tkm_cp_async_wait<1>();\n"
                "            } else { tkm_cp_async_wait<0>(); }\n"
                "        } else if (t_idx > 0) {\n"
                "            for (int i = tid; i < 16 * HD16; i += 64 * GROUPS) {\n"
                "                int r = i / HD16, c = i %% HD16; int g_r = kv_base + r;\n"
                "                s_k[cur][r][c] = (g_r < Seq && c < HD) ? __ldg(&b_k[(size_t)g_r * kv_row_stride + c]) : hz;\n"
                "                s_v[cur][r][c] = (g_r < Seq && c < HD) ? __ldg(&b_v[(size_t)g_r * kv_row_stride + c]) : hz;\n"
                "            }\n"
                "        }\n"
                "        __syncthreads();\n"
                "#else\n"
                "        const int cur = 0;\n"
                "        for (int i = tid; i < 16 * HD16; i += 64 * GROUPS) {\n"
                "            int r = i / HD16, c = i %% HD16; int g_r = kv_base + r;\n"
                "            s_k[0][r][c] = (g_r < Seq && c < HD) ? __ldg(&b_k[(size_t)g_r * kv_row_stride + c]) : hz;\n"
                "            s_v[0][r][c] = (g_r < Seq && c < HD) ? __ldg(&b_v[(size_t)g_r * kv_row_stride + c]) : hz;\n"
                "        }\n"
                "        __syncthreads();\n"
                "#endif\n", first_key, key_offset, key_offset);
        } else {
            sb_printf(sb,
                "    for (int t_idx = 0; t_idx < num_tiles; t_idx++) {\n"
                "        int kv_base = %st_idx * 16; const int cur = 0;\n"
                "        for (int i = tid; i < 16 * HD16; i += 64 * GROUPS) {\n"
                "            int r = i / HD16, c = i %% HD16; int g_r = kv_base + r;\n"
                "            s_k[0][r][c] = (g_r < Seq && c < HD) ? __ldg(&b_k[(size_t)g_r * kv_row_stride + c]) : hz;\n"
                "            s_v[0][r][c] = (g_r < Seq && c < HD) ? __ldg(&b_v[(size_t)g_r * kv_row_stride + c]) : hz;\n"
                "        }\n"
                "        __syncthreads();\n", key_offset);
        }
        sb_printf(sb,
            "        #pragma unroll (HD > 192 ? 4 : 0)\n"
            "        for (int ks = 0; ks < HD16 && (GROUPS == 1 || tid < 64); ks += 16) {\n"
            "            tkm_tc_gemm_16x16x16_tn(&s_q[warp_id * 16][ks], HPAD, &s_k[cur][0][ks], HPAD, &s_scores[warp_id][0][0], SPAD, ks > 0);\n"
            "        }\n"
            "        __syncwarp();\n"
            "        float alpha_lane = 1.0f;\n"
            "        if (tid < 64 && lane < 16) {\n"
            "            int q_pos = q_base + lane;\n"
            "            float row_max = m_row;\n"
            "            for (int c = 0; c < 16; c++) {\n"
            "                int key_pos = kv_base + c;\n"
            "                int win_m = (window > 0) ? (causal ? ((q_pos - key_pos) >= window) : (abs(q_pos - key_pos) >= window)) : 0;\n"
            "                int w2d_m = (win_2d > 0 && grid_w > 0) ? (((q_pos / grid_w) / win_2d != (key_pos / grid_w) / win_2d) || ((q_pos %% grid_w) / win_2d != (key_pos %% grid_w) / win_2d)) : 0;\n"
            "                int masked = (q_pos >= Seq || key_pos >= Seq || (causal && key_pos > q_pos) || win_m || w2d_m);\n");

        if (sp_mask) {
            sb_printf(sb, "                if (!masked) {\n"
                          "                    float m_ok = 1.0f;\n");
            emit_attn_hook_eval(sb, sp_mask, sp_mask->fwd_expr, "m_ok", "=",
                                "0.0f", "(float)q_pos", "(float)key_pos", "(float)q_h", "(float)Q_H", "(float)Seq", "w_score", "                    ");
            sb_printf(sb, "                    if (m_ok <= 0.0f) masked = 1;\n"
                          "                }\n");
        }

        if (use_norm) {
            sb_printf(sb,
                "                float p_val = 0.0f;\n"
                "                if (!masked) {\n"
                "                    float u = s_scores[warp_id][lane][c] * scale;\n"
                "                    if (softcap > 0.0f) u = tanhf(u / softcap) * softcap;\n");
            if (sp_score) {
                emit_attn_hook_eval(sb, sp_score, sp_score->fwd_expr, "u", "=",
                                    "u", "(float)q_pos", "(float)key_pos", "(float)q_h", "(float)Q_H", "(float)Seq", "w_score", "                    ");
            }
            emit_attn_hook_eval(sb, sp_norm, sp_norm->fwd_expr, "p_val", "=",
                                "u", "(float)q_pos", "(float)key_pos", "(float)q_h", "(float)Q_H", "(float)Seq", "w_norm", "                    ");
            sb_printf(sb,
                "                }\n"
                "                s_p[warp_id][lane][c] = __float2half(p_val);\n"
                "            }\n"
                "        }\n"
                "        if (GROUPS > 1) __syncthreads();\n");
        } else {
            sb_printf(sb,
                "                float v = -1e30f;\n"
                "                if (!masked) {\n"
                "                    float u = s_scores[warp_id][lane][c] * scale;\n"
                "                    if (softcap > 0.0f) u = tanhf(u / softcap) * softcap;\n"
                "                    v = u;\n");
            if (sp_score) {
                emit_attn_hook_eval(sb, sp_score, sp_score->fwd_expr, "v", "=",
                                    "u", "(float)q_pos", "(float)key_pos", "(float)q_h", "(float)Q_H", "(float)Seq", "w_score", "                    ");
            }
            sb_printf(sb,
                "                }\n"
                "                s_scores[warp_id][lane][c] = v;\n"
                "                if (v > row_max) row_max = v;\n"
                "            }\n"
                "            alpha_lane = (m_row <= -1e29f && row_max <= -1e29f) ? 0.0f : expf(m_row - row_max);\n"
                "            float row_sum = 0.0f;\n"
                "            for (int c = 0; c < 16; c++) {\n"
                "                float sc = s_scores[warp_id][lane][c];\n"
                "                float p = (sc <= -1e29f) ? 0.0f : expf(sc - row_max);\n"
                "                s_p[warp_id][lane][c] = __float2half(p);\n"
                "                row_sum += p;\n"
                "            }\n"
                "            l_row = l_row * alpha_lane + row_sum; m_row = row_max;\n"
                "        }\n"
                "        if (GROUPS > 1) {\n"
                "            if (tid < 64 && lane < 16) s_scale[warp_id][lane] = alpha_lane;\n"
                "            __syncthreads();\n"
                "            if (lane < 16) alpha_lane = s_scale[warp_id][lane];\n"
                "        }\n"
                "        float alpha0 = __shfl_sync(0xffffffffu, alpha_lane, lane >> 2);\n"
                "        float alpha1 = __shfl_sync(0xffffffffu, alpha_lane, (lane >> 2) + 8);\n"
                "        #pragma unroll\n"
                "        for (int i = 0; i < %d; i++) acc_out[i] = __fmul_rn(acc_out[i], (i & 2) ? alpha1 : alpha0);\n", acc_regs);
        }

        sb_printf(sb,
            "        __syncwarp();\n"
            "        #pragma unroll\n"
            "        for (int t = 0; t < %d; t++) {\n"
            "            if (slice + t * 16 >= HD16) break;\n"
            "            tkm_tc_gemm_16x16x16_nn(&s_p[warp_id][0][0], SPAD, &s_v[cur][0][slice + t * 16], HPAD, nullptr, 0, 0, acc_out + t * 8);\n"
            "        }\n"
            "        __syncthreads();\n"
            "    }\n"
            "    float inv_l_lane = %s;\n"
            "    if (tid < 64 && lane < 16 && (q_base + lane) < Seq && save_lse) {\n"
            "        save_lse[(b * Q_H + q_h) * Seq + q_base + lane] = %s;\n"
            "    }\n"
            "    if (GROUPS > 1) {\n"
            "        if (tid < 64 && lane < 16) s_scale[warp_id][lane] = inv_l_lane;\n"
            "        __syncthreads();\n"
            "        if (lane < 16) inv_l_lane = s_scale[warp_id][lane];\n"
            "    }\n"
            "    float inv0 = __shfl_sync(0xffffffffu, inv_l_lane, lane >> 2);\n"
            "    float inv1 = __shfl_sync(0xffffffffu, inv_l_lane, (lane >> 2) + 8);\n"
            "    #pragma unroll\n"
            "    for (int t = 0; t < %d; t++) {\n"
            "        #pragma unroll\n"
            "        for (int j = 0; j < 8; j++) {\n"
            "            int row = q_base + (lane >> 2) + ((j & 2) << 2);\n"
            "            int col = slice + t * 16 + (lane & 3) * 2 + (j & 1) + ((j & 4) << 1);\n"
            "            if (row < Seq && col < HD) {\n"
            "                size_t pos = (size_t)row * out_stride + q_h * HD + col;\n"
            "                b_out[pos] = __float2half(acc_out[t * 8 + j] * ((j & 2) ? inv1 : inv0));\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "}\n\n",
            query_tiles,
            use_norm ? "1.0f" : "(1.0f / fmaxf(l_row, 1e-20f))",
            use_norm ? "0.0f" : "(m_row + logf(fmaxf(l_row, 1e-20f)))",
            query_tiles);

        if (include_backward) {
            sb_printf(sb, "#ifndef TKM_INFER_ONLY\n");

            // With wide heads, keep dQ resident by distributing columns
            // over an extra pair of warps. Only the first pair computes dS,
            // delta and any per-head hook gradients.
            /* ---- Backward dQ (+ optional hook_dw / hook_dw2) Kernel (Register-Tiled, < 48 KB Static Shmem) ---- */
            sb_printf(sb,
                "extern \"C\" __global__ __launch_bounds__(%d, %d)\n"
                "void tkm_jit_attn_bwd_dq_n%d_v2(\n"
                "    const __half * __restrict__ Q_ptr, const __half * __restrict__ K_ptr, const __half * __restrict__ V_ptr,\n"
                "    const __half * __restrict__ Out_ptr, const __half * __restrict__ dOut_ptr,\n"
                "    const float * __restrict__ save_lse,\n"
                "    const float * __restrict__ hook_w, const float * __restrict__ hook_w2,\n"
                "    __half * __restrict__ dQ_ptr, float * __restrict__ hook_dw, float * __restrict__ hook_dw2,\n"
                "    int B, int Seq, int Q_H, int KV_H, int q_row_stride, int kv_row_stride,\n"
                "    float scale, int causal, float softcap, int window, int win_2d, int grid_w,\n"
                "    float * __restrict__ delta) {\n"
                "    const int HD = %d; const int HD16 = %d; const int HPAD = %d; const int SPAD = %d;\n"
                "    int q_h = blockIdx.x %% Q_H; int b = blockIdx.x / Q_H; int q_blk = blockIdx.y;\n"
                "    int warp_id = (threadIdx.x >> 5) & 1; int lane = threadIdx.x & 31; int tid = threadIdx.x;\n"
                "    int kv_h = q_h / (Q_H / KV_H); int q_base = q_blk * 32 + warp_id * 16;\n"
                "    int out_stride = Q_H * HD;\n"
                "    const int GROUPS = %d; const int TILES = %d;\n"
                "    const int slice = (tid >> 6) * TILES * 16;\n"
                "    float w_score = hook_w  ? hook_w[q_h]  : %.9ef; (void)w_score;\n"
                "    float w_norm  = hook_w2 ? hook_w2[q_h] : %.9ef; (void)w_norm;\n"
                "    alignas(16) __shared__ __half s_q[32][%d];\n"
                "    alignas(16) __shared__ __half s_do[32][%d];\n"
                "%s"
                "    __shared__ float  s_scores[2][16][%d];\n"
                "    __shared__ float  s_dp[2][16][%d];\n"
                "    alignas(16) __shared__ __half s_ds[2][16][%d];\n"
                "    float acc_dq[%d];\n"
                "    #pragma unroll\n"
                "    for (int i = 0; i < %d; i++) acc_dq[i] = 0.0f;\n"
                "    const __half *b_q  = Q_ptr    + (size_t)b * Seq * q_row_stride + q_h * HD;\n"
                "    const __half *b_k  = K_ptr    + (size_t)b * Seq * kv_row_stride + kv_h * HD;\n"
                "    const __half *b_v  = V_ptr    + (size_t)b * Seq * kv_row_stride + kv_h * HD;\n"
                "    const __half *b_o  = Out_ptr  + (size_t)b * Seq * out_stride + q_h * HD;\n"
                "    const __half *b_do = dOut_ptr + (size_t)b * Seq * out_stride + q_h * HD;\n"
                "    __half *b_dq = dQ_ptr + (size_t)b * Seq * q_row_stride + q_h * HD;\n"
                "    __half hz = {0};\n"
                "    for (int i = tid; i < 32 * HD16; i += 64 * GROUPS) {\n"
                "        int r = i / HD16, c = i %% HD16; int g_r = q_blk * 32 + r;\n"
                "        s_q[r][c]  = (g_r < Seq && c < HD) ? __ldg(&b_q[(size_t)g_r * q_row_stride + c]) : hz;\n"
                "        s_do[r][c] = (g_r < Seq && c < HD) ? __ldg(&b_do[(size_t)g_r * out_stride + c]) : hz;\n"
                "    }\n"
                "    __syncthreads();\n"
                "    float D_row = 0.0f, lse_row = 0.0f, dw_score_acc = 0.0f, dw_norm_acc = 0.0f;\n"
                "    (void)dw_score_acc; (void)dw_norm_acc;\n"
                "    if (tid < 64 && lane < 16 && (q_base + lane) < Seq) {\n"
                "        int q_pos = q_base + lane;\n"
                "        lse_row = save_lse ? save_lse[(b * Q_H + q_h) * Seq + q_pos] : 0.0f;\n"
                "        for (int d = 0; d < HD; d++) {\n"
                "            D_row = fmaf(__half2float(b_o[(size_t)q_pos * out_stride + d]), __half2float(s_do[warp_id * 16 + lane][d]), D_row);\n"
                "        }\n"
                "        delta[((size_t)b * Q_H + q_h) * Seq + q_pos] = D_row;\n"
                "    }\n"
                "%s",
                query_groups * 64, min_cta, nid, hd, hd_p16, hd_pad, s_pad, query_groups, query_tiles, def_w_score, def_w_norm,
                hd_pad, hd_pad,
                can_db ? "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)\n    alignas(16) __shared__ __half s_k[2][16][HPAD];\n    alignas(16) __shared__ __half s_v[2][16][HPAD];\n#else\n    alignas(16) __shared__ __half s_kv[16][HPAD];\n#endif\n"
                       : "    alignas(16) __shared__ __half s_kv[16][HPAD];\n",
                s_pad, s_pad, s_pad, acc_regs, acc_regs, key_range);

            if (can_db) {
                sb_printf(sb,
                    "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)\n"
                    "    const int use_cp = ((((unsigned long long)b_k | (unsigned long long)b_v) & 15ULL) == 0ULL) && ((kv_row_stride & 7) == 0);\n"
                    "    if (num_tiles > 0) {\n"
                    "        if (use_cp) {\n"
                    "            tkm_jit_load_pair_16_async(&s_k[0][0][0], &s_v[0][0][0], HPAD, b_k, kv_row_stride, b_v, kv_row_stride, %s, Seq, HD, tid);\n"
                    "        } else {\n"
                    "            for (int i = tid; i < 16 * HD16; i += 64 * GROUPS) {\n"
                    "                int r = i / HD16, c = i %% HD16; int g_r = %sr;\n"
                    "                s_k[0][r][c] = (g_r < Seq && c < HD) ? __ldg(&b_k[(size_t)g_r * kv_row_stride + c]) : hz;\n"
                    "                s_v[0][r][c] = (g_r < Seq && c < HD) ? __ldg(&b_v[(size_t)g_r * kv_row_stride + c]) : hz;\n"
                    "            }\n"
                    "        }\n"
                    "    }\n"
                    "#endif\n"
                    "    for (int t_idx = 0; t_idx < num_tiles; t_idx++) {\n"
                    "        int kv_base = %st_idx * 16;\n"
                    "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)\n"
                    "        int cur = t_idx & 1;\n"
                    "        if (use_cp) {\n"
                    "            if (t_idx + 1 < num_tiles) {\n"
                    "                tkm_jit_load_pair_16_async(&s_k[cur ^ 1][0][0], &s_v[cur ^ 1][0][0], HPAD, b_k, kv_row_stride, b_v, kv_row_stride, kv_base + 16, Seq, HD, tid);\n"
                    "                tkm_cp_async_wait<1>();\n"
                    "            } else { tkm_cp_async_wait<0>(); }\n"
                    "        } else if (t_idx > 0) {\n"
                    "            for (int i = tid; i < 16 * HD16; i += 64 * GROUPS) {\n"
                    "                int r = i / HD16, c = i %% HD16; int g_r = kv_base + r;\n"
                    "                s_k[cur][r][c] = (g_r < Seq && c < HD) ? __ldg(&b_k[(size_t)g_r * kv_row_stride + c]) : hz;\n"
                    "                s_v[cur][r][c] = (g_r < Seq && c < HD) ? __ldg(&b_v[(size_t)g_r * kv_row_stride + c]) : hz;\n"
                    "            }\n"
                    "        }\n"
                    "        __syncthreads();\n"
                    "        for (int ks = 0; ks < HD16; ks += 16) {\n"
                    "            tkm_tc_gemm_16x16x16_tn(&s_do[warp_id * 16][ks], HPAD, &s_v[cur][0][ks], HPAD, &s_dp[warp_id][0][0], SPAD, ks > 0);\n"
                    "            tkm_tc_gemm_16x16x16_tn(&s_q[warp_id * 16][ks], HPAD, &s_k[cur][0][ks], HPAD, &s_scores[warp_id][0][0], SPAD, ks > 0);\n"
                    "        }\n"
                    "#else\n"
                    "        for (int i = tid; i < 16 * HD16; i += 64 * GROUPS) {\n"
                    "            int r = i / HD16, c = i %% HD16; int g_r = kv_base + r;\n"
                    "            s_kv[r][c] = (g_r < Seq && c < HD) ? __ldg(&b_v[(size_t)g_r * kv_row_stride + c]) : hz;\n"
                    "        }\n"
                    "        __syncthreads();\n"
                    "        for (int ks = 0; ks < HD16; ks += 16) {\n"
                    "            tkm_tc_gemm_16x16x16_tn(&s_do[warp_id * 16][ks], HPAD, &s_kv[0][ks], HPAD, &s_dp[warp_id][0][0], SPAD, ks > 0);\n"
                    "        }\n"
                    "        __syncthreads();\n"
                    "        for (int i = tid; i < 16 * HD16; i += 64 * GROUPS) {\n"
                    "            int r = i / HD16, c = i %% HD16; int g_r = kv_base + r;\n"
                    "            s_kv[r][c] = (g_r < Seq && c < HD) ? __ldg(&b_k[(size_t)g_r * kv_row_stride + c]) : hz;\n"
                    "        }\n"
                    "        __syncthreads();\n"
                    "        for (int ks = 0; ks < HD16; ks += 16) {\n"
                    "            tkm_tc_gemm_16x16x16_tn(&s_q[warp_id * 16][ks], HPAD, &s_kv[0][ks], HPAD, &s_scores[warp_id][0][0], SPAD, ks > 0);\n"
                    "        }\n"
                    "#endif\n", first_key, key_offset, key_offset);
            } else {
                sb_printf(sb,
                    "    for (int t_idx = 0; t_idx < num_tiles; t_idx++) {\n"
                    "        int kv_base = %st_idx * 16;\n"
                    "        for (int i = tid; i < 16 * HD16; i += 64 * GROUPS) {\n"
                    "            int r = i / HD16, c = i %% HD16; int g_r = kv_base + r;\n"
                    "            s_kv[r][c] = (g_r < Seq && c < HD) ? __ldg(&b_v[(size_t)g_r * kv_row_stride + c]) : hz;\n"
                    "        }\n"
                    "        __syncthreads();\n"
                    "        #pragma unroll 1\n"
                    "        for (int ks = 0; ks < HD16 && (GROUPS == 1 || tid < 64); ks += 16) {\n"
                    "            tkm_tc_gemm_16x16x16_tn(&s_do[warp_id * 16][ks], HPAD, &s_kv[0][ks], HPAD, &s_dp[warp_id][0][0], SPAD, ks > 0);\n"
                    "        }\n"
                    "        __syncthreads();\n"
                    "        for (int i = tid; i < 16 * HD16; i += 64 * GROUPS) {\n"
                    "            int r = i / HD16, c = i %% HD16; int g_r = kv_base + r;\n"
                    "            s_kv[r][c] = (g_r < Seq && c < HD) ? __ldg(&b_k[(size_t)g_r * kv_row_stride + c]) : hz;\n"
                    "        }\n"
                    "        __syncthreads();\n"
                    "        #pragma unroll 1\n"
                    "        for (int ks = 0; ks < HD16 && (GROUPS == 1 || tid < 64); ks += 16) {\n"
                    "            tkm_tc_gemm_16x16x16_tn(&s_q[warp_id * 16][ks], HPAD, &s_kv[0][ks], HPAD, &s_scores[warp_id][0][0], SPAD, ks > 0);\n"
                    "        }\n", key_offset);
            }
            sb_printf(sb,
                "        __syncwarp();\n"
                "        if (tid < 64 && lane < 16) {\n"
                "            int q_pos = q_base + lane;\n"
                "            for (int c = 0; c < 16; c++) {\n"
                "                int key_pos = kv_base + c;\n"
                "                int win_m = (window > 0) ? (causal ? ((q_pos - key_pos) >= window) : (abs(q_pos - key_pos) >= window)) : 0;\n"
                "                int w2d_m = (win_2d > 0 && grid_w > 0) ? (((q_pos / grid_w) / win_2d != (key_pos / grid_w) / win_2d) || ((q_pos %% grid_w) / win_2d != (key_pos %% grid_w) / win_2d)) : 0;\n"
                "                int masked = (q_pos >= Seq || key_pos >= Seq || (causal && key_pos > q_pos) || win_m || w2d_m);\n");

            if (sp_mask) {
                sb_printf(sb, "                if (!masked) {\n"
                              "                    float m_ok = 1.0f;\n");
                emit_attn_hook_eval(sb, sp_mask, sp_mask->fwd_expr, "m_ok", "=",
                                    "0.0f", "(float)q_pos", "(float)key_pos", "(float)q_h", "(float)Q_H", "(float)Seq", "w_score", "                    ");
                sb_printf(sb, "                    if (m_ok <= 0.0f) masked = 1;\n"
                              "                }\n");
            }

            sb_printf(sb,
                "                float ds_val = 0.0f;\n"
                "                if (!masked) {\n"
                "                    float u0 = s_scores[warp_id][lane][c] * scale;\n"
                "                    float dsc_cap = 1.0f;\n"
                "                    float u = u0;\n"
                "                    if (softcap > 0.0f) { float th = tanhf(u0 / softcap); u = th * softcap; dsc_cap = 1.0f - th * th; }\n"
                "                    float dp = s_dp[warp_id][lane][c];\n"
                "                    float v = u;\n");
            if (sp_score) {
                emit_attn_hook_eval(sb, sp_score, sp_score->fwd_expr, "v", "=",
                                    "u", "(float)q_pos", "(float)key_pos", "(float)q_h", "(float)Q_H", "(float)Seq", "w_score", "                    ");
            }
            if (use_norm) {
                sb_printf(sb, "                    float dn_ds = 1.0f;\n");
                emit_attn_hook_eval(sb, sp_norm, dnorm_ds, "dn_ds", "=",
                                    "v", "(float)q_pos", "(float)key_pos", "(float)q_h", "(float)Q_H", "(float)Seq", "w_norm", "                    ");
                sb_printf(sb, "                    float dv_grad = dp * dn_ds;\n");
                if (norm_has_w && dnorm_dw) {
                    sb_printf(sb, "                    float dn_dw = 0.0f;\n");
                    emit_attn_hook_eval(sb, sp_norm, dnorm_dw, "dn_dw", "=",
                                        "v", "(float)q_pos", "(float)key_pos", "(float)q_h", "(float)Q_H", "(float)Seq", "w_norm", "                    ");
                    sb_printf(sb, "                    dw_norm_acc += dp * dn_dw;\n");
                }
            } else {
                sb_printf(sb,
                    "                    float p = expf(v - lse_row);\n"
                    "                    float dv_grad = p * (dp - D_row);\n");
            }
            if (sp_score) {
                sb_printf(sb, "                    float ds_du = 1.0f;\n");
                emit_attn_hook_eval(sb, sp_score, dscore_ds, "ds_du", "=",
                                    "u", "(float)q_pos", "(float)key_pos", "(float)q_h", "(float)Q_H", "(float)Seq", "w_score", "                    ");
                if (score_has_w && dscore_dw) {
                    sb_printf(sb, "                    float ds_dw = 0.0f;\n");
                    emit_attn_hook_eval(sb, sp_score, dscore_dw, "ds_dw", "=",
                                        "u", "(float)q_pos", "(float)key_pos", "(float)q_h", "(float)Q_H", "(float)Seq", "w_score", "                    ");
                    sb_printf(sb, "                    dw_score_acc += dv_grad * ds_dw;\n");
                }
                sb_printf(sb, "                    ds_val = dv_grad * ds_du * dsc_cap * scale;\n");
            } else {
                sb_printf(sb, "                    ds_val = dv_grad * dsc_cap * scale;\n");
            }
            sb_printf(sb,
                "                }\n"
                "                s_ds[warp_id][lane][c] = __float2half(ds_val);\n"
                "            }\n"
                "        }\n"
                "        if (GROUPS > 1) __syncthreads(); else __syncwarp();\n"
                "        #pragma unroll\n"
                "        for (int t = 0; t < %d; t++) {\n"
                "            if (slice + t * 16 >= HD16) break;\n"
                "%s"
                "        }\n"
                "        __syncthreads();\n"
                "    }\n"
                "    #pragma unroll\n"
                "    for (int t = 0; t < %d; t++) {\n"
                "        #pragma unroll\n"
                "        for (int j = 0; j < 8; j++) {\n"
                "            int row = q_base + (lane >> 2) + ((j & 2) << 2);\n"
                "            int col = slice + t * 16 + (lane & 3) * 2 + (j & 1) + ((j & 4) << 1);\n"
                "            if (row < Seq && col < HD) {\n"
                "                size_t pos = (size_t)row * q_row_stride + col;\n"
                "                b_dq[pos] = __float2half(__half2float(b_dq[pos]) + acc_dq[t * 8 + j]);\n"
                "            }\n"
                "        }\n"
                "    }\n",
                query_tiles,
                can_db ? "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)\n            tkm_tc_gemm_16x16x16_nn(&s_ds[warp_id][0][0], SPAD, &s_k[cur][0][slice + t * 16], HPAD, nullptr, 0, 0, acc_dq + t * 8);\n#else\n            tkm_tc_gemm_16x16x16_nn(&s_ds[warp_id][0][0], SPAD, &s_kv[0][slice + t * 16], HPAD, nullptr, 0, 0, acc_dq + t * 8);\n#endif\n"
                       : "            tkm_tc_gemm_16x16x16_nn(&s_ds[warp_id][0][0], SPAD, &s_kv[0][slice + t * 16], HPAD, nullptr, 0, 0, acc_dq + t * 8);\n",
                query_tiles);
            if (score_has_w) {
                sb_printf(sb,
                    "    if (tid < 64 && hook_dw) {\n"
                    "        if (lane >= 16) dw_score_acc = 0.0f;\n"
                    "        for (int sh = 16; sh >= 1; sh >>= 1) dw_score_acc += __shfl_xor_sync(0xffffffffu, dw_score_acc, sh);\n"
                    "        if (lane == 0) atomicAdd(&hook_dw[q_h], dw_score_acc);\n"
                    "    }\n");
            }
            if (norm_has_w) {
                sb_printf(sb,
                    "    if (tid < 64 && hook_dw2) {\n"
                    "        if (lane >= 16) dw_norm_acc = 0.0f;\n"
                    "        for (int sh = 16; sh >= 1; sh >>= 1) dw_norm_acc += __shfl_xor_sync(0xffffffffu, dw_norm_acc, sh);\n"
                    "        if (lane == 0) atomicAdd(&hook_dw2[q_h], dw_norm_acc);\n"
                    "    }\n");
            }
            sb_printf(sb, "}\n\n");

            /* Two warps produce each 32 x 16 score tile exactly once. Above
               D80 extra pairs of warps handle disjoint gradient columns,
               sharing scores through a CTA barrier. Keep gradient tiles
               in the warp's native accumulator layout until final stores. */
            const int dkv_groups = tkm_jit_dkv_groups(hd);
            const int dkv_db = can_db && dkv_groups == 1;
            const int dkv_tiles = (hd_tiles + dkv_groups - 1) / dkv_groups;
            /* ---- Backward dKV Kernel (Register-Tiled, < 48 KB Static Shmem for HD <= 256) ---- */
            sb_printf(sb,
                "extern \"C\" __global__ __launch_bounds__(%d, %d)\n"
                "void tkm_jit_attn_bwd_dkv_n%d_v2(\n"
                "    const __half * __restrict__ Q_ptr, const __half * __restrict__ K_ptr, const __half * __restrict__ V_ptr,\n"
                "    const float * __restrict__ delta, const __half * __restrict__ dOut_ptr,\n"
                "    const float * __restrict__ save_lse,\n"
                "    const float * __restrict__ hook_w, const float * __restrict__ hook_w2,\n"
                "    __half * __restrict__ dK_ptr, __half * __restrict__ dV_ptr,\n"
                "    int B, int Seq, int Q_H, int KV_H, int q_row_stride, int kv_row_stride,\n"
                "    float scale, int causal, float softcap, int window, int win_2d, int grid_w) {\n"
                "    const int HD = %d; const int HD16 = %d; const int HPAD = %d; const int SPAD = %d;\n"
                "    int kv_h = blockIdx.x %% KV_H; int b = blockIdx.x / KV_H; int kv_blk = blockIdx.y;\n"
                "    int warp_id = (threadIdx.x >> 5) & 1; int lane = threadIdx.x & 31; int tid = threadIdx.x;\n"
                "    const int GROUPS = %d; const int TILES = %d;\n"
                "    int group_g = Q_H / KV_H; int kv_base = kv_blk * 32 + warp_id * 16;\n"
                "    int out_stride = Q_H * HD;\n"
                "    alignas(16) __shared__ __half s_k[32][%d];\n"
                "    alignas(16) __shared__ __half s_v[32][%d];\n"
                "%s"
                "    __shared__ float  s_D[16];\n"
                "    __shared__ float  s_lse[16];\n"
                "    __shared__ float  s_st[2][16][%d];\n"
                "    __shared__ float  s_dpt[2][16][%d];\n"
                "    alignas(16) __shared__ __half s_pt[2][16][%d];\n"
                "    alignas(16) __shared__ __half s_dst[2][16][%d];\n"
                "    float acc_dk[%d];\n"
                "    float acc_dv[%d];\n"
                "    const __half *b_k  = K_ptr  + (size_t)b * Seq * kv_row_stride + kv_h * HD;\n"
                "    const __half *b_v  = V_ptr  + (size_t)b * Seq * kv_row_stride + kv_h * HD;\n"
                "    __half *b_dk = dK_ptr + (size_t)b * Seq * kv_row_stride + kv_h * HD;\n"
                "    __half *b_dv = dV_ptr + (size_t)b * Seq * kv_row_stride + kv_h * HD;\n"
                "    __half hz = {0};\n"
                "    for (int i = tid; i < 32 * HD16; i += 64 * GROUPS) {\n"
                "        int r = i / HD16, c = i %% HD16; int g_r = kv_blk * 32 + r;\n"
                "        s_k[r][c] = (g_r < Seq && c < HD) ? __ldg(&b_k[(size_t)g_r * kv_row_stride + c]) : hz;\n"
                "        s_v[r][c] = (g_r < Seq && c < HD) ? __ldg(&b_v[(size_t)g_r * kv_row_stride + c]) : hz;\n"
                "    }\n"
                "    __syncthreads();\n"
                "    const int slice = (tid >> 6) * TILES * 16;\n"
                "    #pragma unroll\n"
                "    for (int i = 0; i < %d; i++) { acc_dk[i] = 0.0f; acc_dv[i] = 0.0f; }\n"
                "    for (int g = 0; g < group_g; g++) {\n"
                "        int q_h = kv_h * group_g + g;\n"
                "        float w_score = hook_w  ? hook_w[q_h]  : %.9ef; (void)w_score;\n"
                "        float w_norm  = hook_w2 ? hook_w2[q_h] : %.9ef; (void)w_norm;\n"
                "        const __half *b_q  = Q_ptr    + (size_t)b * Seq * q_row_stride + q_h * HD;\n"
                "        const __half *b_do = dOut_ptr + (size_t)b * Seq * out_stride + q_h * HD;\n"
                "%s",
                dkv_groups * 64, min_cta, nid, hd, hd_p16, hd_pad, s_pad, dkv_groups, dkv_tiles,
                hd_pad, hd_pad,
                dkv_db ? "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)\n    alignas(16) __shared__ __half s_q[2][16][HPAD];\n    alignas(16) __shared__ __half s_do[2][16][HPAD];\n#else\n    alignas(16) __shared__ __half s_qdo[16][HPAD];\n#endif\n"
                       : "    alignas(16) __shared__ __half s_qdo[16][HPAD];\n",
                s_pad, s_pad, s_pad, s_pad, dkv_tiles * 8, dkv_tiles * 8, dkv_tiles * 8,
                def_w_score, def_w_norm, query_range);

            if (dkv_db) {
                sb_printf(sb,
                    "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)\n"
                    "        const int use_cp = ((((unsigned long long)b_q | (unsigned long long)b_do) & 15ULL) == 0ULL) && ((q_row_stride & 7) == 0) && ((out_stride & 7) == 0);\n"
                    "        if (use_cp) {\n"
                    "            tkm_jit_load_pair_16_async(&s_q[0][0][0], &s_do[0][0][0], HPAD, b_q, q_row_stride, b_do, out_stride, q_start, Seq, HD, tid);\n"
                    "        } else {\n"
                    "            for (int i = tid; i < 16 * HD16; i += 64 * GROUPS) {\n"
                    "                int r = i / HD16, c = i %% HD16; int g_r = q_start + r;\n"
                    "                s_q[0][r][c]  = (g_r < Seq && c < HD) ? __ldg(&b_q[(size_t)g_r * q_row_stride + c]) : hz;\n"
                    "                s_do[0][r][c] = (g_r < Seq && c < HD) ? __ldg(&b_do[(size_t)g_r * out_stride + c]) : hz;\n"
                    "            }\n"
                    "        }\n"
                    "#endif\n"
                    "        for (int t_idx = 0; t_idx < num_tiles; t_idx++) {\n"
                    "            int q_base = q_start + t_idx * 16;\n"
                    "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)\n"
                    "            int cur = t_idx & 1;\n"
                    "            if (use_cp && (t_idx + 1 < num_tiles)) {\n"
                    "                tkm_jit_load_pair_16_async(&s_q[cur ^ 1][0][0], &s_do[cur ^ 1][0][0], HPAD, b_q, q_row_stride, b_do, out_stride, q_base + 16, Seq, HD, tid);\n"
                    "            } else if (!use_cp && t_idx > 0) {\n"
                    "                for (int i = tid; i < 16 * HD16; i += 64 * GROUPS) {\n"
                    "                    int r = i / HD16, c = i %% HD16; int g_r = q_base + r;\n"
                    "                    s_q[cur][r][c]  = (g_r < Seq && c < HD) ? __ldg(&b_q[(size_t)g_r * q_row_stride + c]) : hz;\n"
                    "                    s_do[cur][r][c] = (g_r < Seq && c < HD) ? __ldg(&b_do[(size_t)g_r * out_stride + c]) : hz;\n"
                    "                }\n"
                    "            }\n"
                    "            if (tid < 16) {\n"
                    "                int q_pos = q_base + tid;\n"
                    "                size_t row = ((size_t)b * Q_H + q_h) * Seq + q_pos;\n"
                    "                s_lse[tid] = (q_pos < Seq && save_lse) ? save_lse[row] : 0.0f;\n"
                    "                s_D[tid] = q_pos < Seq ? delta[row] : 0.0f;\n"
                    "            }\n"
                    "            if (use_cp) { if (t_idx + 1 < num_tiles) tkm_cp_async_wait<1>(); else tkm_cp_async_wait<0>(); }\n"
                    "            __syncthreads();\n"
                    "            #pragma unroll 1\n            for (int ks = 0; ks < HD16; ks += 16) {\n"
                    "                tkm_tc_gemm_16x16x16_tn(&s_k[warp_id * 16][ks], HPAD, &s_q[cur][0][ks], HPAD, &s_st[warp_id][0][0], SPAD, ks > 0);\n"
                    "                tkm_tc_gemm_16x16x16_tn(&s_v[warp_id * 16][ks], HPAD, &s_do[cur][0][ks], HPAD, &s_dpt[warp_id][0][0], SPAD, ks > 0);\n"
                    "            }\n"
                    "#else\n"
                    "            for (int i = tid; i < 16 * HD16; i += 64 * GROUPS) {\n"
                    "                int r = i / HD16, c = i %% HD16; int g_r = q_base + r;\n"
                    "                s_qdo[r][c] = (g_r < Seq && c < HD) ? __ldg(&b_q[(size_t)g_r * q_row_stride + c]) : hz;\n"
                    "            }\n"
                    "            if (tid < 16) {\n"
                    "                int q_pos = q_base + tid;\n"
                    "                size_t row = ((size_t)b * Q_H + q_h) * Seq + q_pos;\n"
                    "                s_lse[tid] = (q_pos < Seq && save_lse) ? save_lse[row] : 0.0f;\n"
                    "                s_D[tid] = q_pos < Seq ? delta[row] : 0.0f;\n"
                    "            }\n"
                    "            __syncthreads();\n"
                    "            #pragma unroll 1\n            for (int ks = 0; ks < HD16; ks += 16) {\n"
                    "                tkm_tc_gemm_16x16x16_tn(&s_k[warp_id * 16][ks], HPAD, &s_qdo[0][ks], HPAD, &s_st[warp_id][0][0], SPAD, ks > 0);\n"
                    "            }\n"
                    "            __syncthreads();\n"
                    "            for (int i = tid; i < 16 * HD16; i += 64 * GROUPS) {\n"
                    "                int r = i / HD16, c = i %% HD16; int g_r = q_base + r;\n"
                    "                s_qdo[r][c] = (g_r < Seq && c < HD) ? __ldg(&b_do[(size_t)g_r * out_stride + c]) : hz;\n"
                    "            }\n"
                    "            __syncthreads();\n"
                    "            #pragma unroll 1\n            for (int ks = 0; ks < HD16; ks += 16) {\n"
                    "                tkm_tc_gemm_16x16x16_tn(&s_v[warp_id * 16][ks], HPAD, &s_qdo[0][ks], HPAD, &s_dpt[warp_id][0][0], SPAD, ks > 0);\n"
                    "            }\n"
                    "#endif\n");
            } else {
                sb_printf(sb,
                    "        for (int t_idx = 0; t_idx < num_tiles; t_idx++) {\n"
                    "            int q_base = q_start + t_idx * 16;\n"
                    "            for (int i = tid; i < 16 * HD16; i += 64 * GROUPS) {\n"
                    "                int r = i / HD16, c = i %% HD16; int g_r = q_base + r;\n"
                    "                s_qdo[r][c] = (g_r < Seq && c < HD) ? __ldg(&b_q[(size_t)g_r * q_row_stride + c]) : hz;\n"
                    "            }\n"
                    "            if (tid < 16) {\n"
                    "                int q_pos = q_base + tid;\n"
                    "                size_t row = ((size_t)b * Q_H + q_h) * Seq + q_pos;\n"
                    "                s_lse[tid] = (q_pos < Seq && save_lse) ? save_lse[row] : 0.0f;\n"
                    "                s_D[tid] = q_pos < Seq ? delta[row] : 0.0f;\n"
                    "            }\n"
                    "            __syncthreads();\n"
                    "            #pragma unroll 1\n            for (int ks = 0; ks < HD16 && (GROUPS == 1 || tid < 64); ks += 16) {\n"
                    "                tkm_tc_gemm_16x16x16_tn(&s_k[warp_id * 16][ks], HPAD, &s_qdo[0][ks], HPAD, &s_st[warp_id][0][0], SPAD, ks > 0);\n"
                    "            }\n"
                    "            __syncthreads();\n"
                    "            for (int i = tid; i < 16 * HD16; i += 64 * GROUPS) {\n"
                    "                int r = i / HD16, c = i %% HD16; int g_r = q_base + r;\n"
                    "                s_qdo[r][c] = (g_r < Seq && c < HD) ? __ldg(&b_do[(size_t)g_r * out_stride + c]) : hz;\n"
                    "            }\n"
                    "            __syncthreads();\n"
                    "            #pragma unroll 1\n            for (int ks = 0; ks < HD16 && (GROUPS == 1 || tid < 64); ks += 16) {\n"
                    "                tkm_tc_gemm_16x16x16_tn(&s_v[warp_id * 16][ks], HPAD, &s_qdo[0][ks], HPAD, &s_dpt[warp_id][0][0], SPAD, ks > 0);\n"
                    "            }\n");
            }
            sb_printf(sb,
                "            __syncwarp();\n"
                "            if ((GROUPS == 1 || tid < 64) && lane < 16) {\n"
                "                int key_pos = kv_base + lane;\n"
                "                for (int c = 0; c < 16; c++) {\n"
                "                    int q_pos = q_base + c;\n"
                "                    int win_m = (window > 0) ? (causal ? ((q_pos - key_pos) >= window) : (abs(q_pos - key_pos) >= window)) : 0;\n"
                "                    int w2d_m = (win_2d > 0 && grid_w > 0) ? (((q_pos / grid_w) / win_2d != (key_pos / grid_w) / win_2d) || ((q_pos %% grid_w) / win_2d != (key_pos %% grid_w) / win_2d)) : 0;\n"
                "                    int masked = (q_pos >= Seq || key_pos >= Seq || (causal && key_pos > q_pos) || win_m || w2d_m);\n");

            if (sp_mask) {
                sb_printf(sb, "                    if (!masked) {\n"
                              "                        float m_ok = 1.0f;\n");
                emit_attn_hook_eval(sb, sp_mask, sp_mask->fwd_expr, "m_ok", "=",
                                    "0.0f", "(float)q_pos", "(float)key_pos", "(float)q_h", "(float)Q_H", "(float)Seq", "w_score", "                        ");
                sb_printf(sb, "                        if (m_ok <= 0.0f) masked = 1;\n"
                              "                    }\n");
            }

            sb_printf(sb,
                "                    float p_val = 0.0f, ds_val = 0.0f;\n"
                "                    if (!masked) {\n"
                "                        float u0 = s_st[warp_id][lane][c] * scale;\n"
                "                        float dsc_cap = 1.0f;\n"
                "                        float u = u0;\n"
                "                        if (softcap > 0.0f) { float th = tanhf(u0 / softcap); u = th * softcap; dsc_cap = 1.0f - th * th; }\n"
                "                        float dp = s_dpt[warp_id][lane][c];\n"
                "                        float v = u;\n");
            if (sp_score) {
                emit_attn_hook_eval(sb, sp_score, sp_score->fwd_expr, "v", "=",
                                    "u", "(float)q_pos", "(float)key_pos", "(float)q_h", "(float)Q_H", "(float)Seq", "w_score", "                        ");
            }
            if (use_norm) {
                emit_attn_hook_eval(sb, sp_norm, sp_norm->fwd_expr, "p_val", "=",
                                    "v", "(float)q_pos", "(float)key_pos", "(float)q_h", "(float)Q_H", "(float)Seq", "w_norm", "                        ");
                sb_printf(sb, "                        float dn_ds = 1.0f;\n");
                emit_attn_hook_eval(sb, sp_norm, dnorm_ds, "dn_ds", "=",
                                    "v", "(float)q_pos", "(float)key_pos", "(float)q_h", "(float)Q_H", "(float)Seq", "w_norm", "                        ");
                sb_printf(sb, "                        float dv_grad = dp * dn_ds;\n");
            } else {
                sb_printf(sb,
                    "                        p_val = expf(v - s_lse[c]);\n"
                    "                        float dv_grad = p_val * (dp - s_D[c]);\n");
            }
            if (sp_score) {
                sb_printf(sb, "                        float ds_du = 1.0f;\n");
                emit_attn_hook_eval(sb, sp_score, dscore_ds, "ds_du", "=",
                                    "u", "(float)q_pos", "(float)key_pos", "(float)q_h", "(float)Q_H", "(float)Seq", "w_score", "                        ");
                sb_printf(sb, "                        ds_val = dv_grad * ds_du * dsc_cap * scale;\n");
            } else {
                sb_printf(sb, "                        ds_val = dv_grad * dsc_cap * scale;\n");
            }
            sb_printf(sb,
                "                    }\n"
                "                    s_pt[warp_id][lane][c]  = __float2half(p_val);\n"
                "                    s_dst[warp_id][lane][c] = __float2half(ds_val);\n"
                "                }\n"
                "            }\n"
                "            if (GROUPS > 1) __syncthreads(); else __syncwarp();\n");
            if (dkv_db) {
                sb_printf(sb,
                    "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)\n"
                    "            #pragma unroll\n            for (int t = 0; t < %d; t++) {\n                if (slice + t*16 >= HD16) break;\n"
                    "                tkm_tc_gemm_16x16x16_nn(&s_pt[warp_id][0][0], SPAD, &s_do[cur][0][slice + t * 16], HPAD, nullptr, 0, 0, acc_dv + t * 8);\n"
                    "                tkm_tc_gemm_16x16x16_nn(&s_dst[warp_id][0][0], SPAD, &s_q[cur][0][slice + t * 16], HPAD, nullptr, 0, 0, acc_dk + t * 8);\n"
                    "            }\n"
                    "#else\n"
                    "            #pragma unroll\n            for (int t = 0; t < %d; t++) {\n                if (slice + t*16 >= HD16) break;\n"
                    "                tkm_tc_gemm_16x16x16_nn(&s_pt[warp_id][0][0], SPAD, &s_qdo[0][slice + t * 16], HPAD, nullptr, 0, 0, acc_dv + t * 8);\n"
                    "            }\n"
                    "            __syncthreads();\n"
                    "            for (int i = tid; i < 16 * HD16; i += 64 * GROUPS) {\n"
                    "                int r = i / HD16, c = i %% HD16; int g_r = q_base + r;\n"
                    "                s_qdo[r][c] = (g_r < Seq && c < HD) ? __ldg(&b_q[(size_t)g_r * q_row_stride + c]) : hz;\n"
                    "            }\n"
                    "            __syncthreads();\n"
                    "            #pragma unroll\n            for (int t = 0; t < %d; t++) {\n                if (slice + t*16 >= HD16) break;\n"
                    "                tkm_tc_gemm_16x16x16_nn(&s_dst[warp_id][0][0], SPAD, &s_qdo[0][slice + t * 16], HPAD, nullptr, 0, 0, acc_dk + t * 8);\n"
                    "            }\n"
                    "#endif\n"
                    "            __syncthreads();\n"
                    "        }\n"
                    "    }\n", dkv_tiles, dkv_tiles, dkv_tiles);
            } else {
                sb_printf(sb,
                    "            #pragma unroll\n            for (int t = 0; t < %d; t++) {\n                if (slice + t*16 >= HD16) break;\n"
                    "                tkm_tc_gemm_16x16x16_nn(&s_pt[warp_id][0][0], SPAD, &s_qdo[0][slice + t * 16], HPAD, nullptr, 0, 0, acc_dv + t * 8);\n"
                    "            }\n"
                    "            __syncthreads();\n"
                    "            for (int i = tid; i < 16 * HD16; i += 64 * GROUPS) {\n"
                    "                int r = i / HD16, c = i %% HD16; int g_r = q_base + r;\n"
                    "                s_qdo[r][c] = (g_r < Seq && c < HD) ? __ldg(&b_q[(size_t)g_r * q_row_stride + c]) : hz;\n"
                    "            }\n"
                    "            __syncthreads();\n"
                    "            #pragma unroll\n            for (int t = 0; t < %d; t++) {\n                if (slice + t*16 >= HD16) break;\n"
                    "                tkm_tc_gemm_16x16x16_nn(&s_dst[warp_id][0][0], SPAD, &s_qdo[0][slice + t * 16], HPAD, nullptr, 0, 0, acc_dk + t * 8);\n"
                    "            }\n"
                    "            __syncthreads();\n"
                    "        }\n"
                    "    }\n", dkv_tiles, dkv_tiles);
            }
            sb_printf(sb,
                "    #pragma unroll\n"
                "    for (int t = 0; t < %d; t++) {\n"
                "        #pragma unroll\n"
                "        for (int j = 0; j < 8; j++) {\n"
                "            int row = kv_base + (lane >> 2) + ((j & 2) << 2);\n"
                "            int col = slice + t * 16 + (lane & 3) * 2 + (j & 1) + ((j & 4) << 1);\n"
                "            if (row < Seq && col < HD) {\n"
                "                size_t pos = (size_t)row * kv_row_stride + col;\n"
                "                b_dk[pos] = __float2half(__half2float(b_dk[pos]) + acc_dk[t * 8 + j]);\n"
                "                b_dv[pos] = __float2half(__half2float(b_dv[pos]) + acc_dv[t * 8 + j]);\n"
                "            }\n"
                "        }\n"
                "    }\n"
                "}\n#endif\n\n", dkv_tiles);
        }

        free(dscore_ds); free(dscore_dw); free(dnorm_ds); free(dnorm_dw);
    }
}

/* =========================================================================
   v14.0.0: Programmable SSM / GatedDeltaNet Hook JIT (16-step Adjoint)
   ========================================================================= */
static void emit_ssm_scalar_hook(StrBuf *sb, const TkmOpSpec *spec, const char *expr,
                                 const char *dst, const char *assign,
                                 const char *x_cuda, const char *w_cuda, const char *indent) {
    if (!spec || !expr) return;
    const char *vnames[TKM_FORMULA_MAX_VARS];
    const char *cnames[TKM_FORMULA_MAX_VARS];
    int nv = 0;
    for (int i = 0; i < spec->num_params && nv < TKM_FORMULA_MAX_VARS; i++) {
        vnames[nv] = spec->param_names[i];
        cnames[nv] = (strcmp(spec->param_names[i], "w") == 0) ? w_cuda : x_cuda;
        nv++;
    }
    if (nv == 0) {
        vnames[0] = "x"; cnames[0] = x_cuda; nv = 1;
        if (spec->res_flags & RES_PARAM_WEIGHT) { vnames[1] = "w"; cnames[1] = w_cuda; nv = 2; }
    }
    const char *exprs[1] = { expr };
    const char *dsts[1]  = { dst };
    const char *asgns[1] = { assign };
    char *code = tkm_formula_emit_cuda_vars_cse(exprs, dsts, asgns, 1, vnames, cnames, nv, indent);
    if (code) { sb_printf(sb, "%s\n", code); free(code); }
}

static void emit_ssm_state_eval(StrBuf *sb, const TkmOpSpec *spec, const char *expr,
                                const char *dst, const char *assign,
                                const char *s_c, const char *k_c, const char *v_c,
                                const char *u_c, const char *g_c, const char *b_c,
                                const char *indent) {
    if (!spec || !expr) return;
    const char *vnames[TKM_FORMULA_MAX_VARS];
    const char *cnames[TKM_FORMULA_MAX_VARS];
    int nv = 0;
    for (int i = 0; i < spec->num_params && nv < TKM_FORMULA_MAX_VARS; i++) {
        const char *pn = spec->param_names[i];
        vnames[nv] = pn;
        if      (!strcmp(pn, "s")) cnames[nv] = s_c;
        else if (!strcmp(pn, "k")) cnames[nv] = k_c;
        else if (!strcmp(pn, "v")) cnames[nv] = v_c;
        else if (!strcmp(pn, "u")) cnames[nv] = u_c;
        else if (!strcmp(pn, "g")) cnames[nv] = g_c;
        else if (!strcmp(pn, "b")) cnames[nv] = b_c;
        else                       cnames[nv] = s_c;
        nv++;
    }
    const char *exprs[1] = { expr };
    const char *dsts[1]  = { dst };
    const char *asgns[1] = { assign };
    char *code = tkm_formula_emit_cuda_vars_cse(exprs, dsts, asgns, 1, vnames, cnames, nv, indent);
    if (code) { sb_printf(sb, "%s\n", code); free(code); }
}

static int expr_is_zero_literal(const char *s) {
    if (!s) return 1;
    while (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r' || *s == '(') s++;
    if (*s == '+' || *s == '-') s++;
    char *end = NULL;
    double v = strtod(s, &end);
    if (end == s || v != 0.0) return 0;
    if (*end == 'f' || *end == 'F') end++;
    while (*end == ' ' || *end == '\t' || *end == '\n' || *end == '\r' || *end == ')') end++;
    return (*end == '\0');
}

static int expr_uses_ident(const char *expr, const char *ident) {
    if (!expr || !ident || !ident[0]) return 0;
    size_t n = strlen(ident);
    for (const char *p = expr; *p; p++) {
        if (strncmp(p, ident, n) == 0) {
            int prev_ok = (p == expr) || !(isalnum((unsigned char)p[-1]) || p[-1] == '_');
            int next_ok = !(isalnum((unsigned char)p[n]) || p[n] == '_');
            if (prev_ok && next_ok) return 1;
        }
    }
    return 0;
}

static void emit_jit_gdn_hooks(const TkmGraph *g, StrBuf *sb, int include_backward) {
    unsigned int emitted_helpers = 0;
    for (int nid = 0; nid < g->num_nodes; nid++) {
        const TkmNode *n = &g->nodes[nid];
        if (n->dead || n->op != OP_GATED_DELTANET) continue;
        if (!TKM_HAS_HOOK(n->ssm_decay_spec_id) && !TKM_HAS_HOOK(n->ssm_beta_spec_id) && !TKM_HAS_HOOK(n->ssm_state_spec_id)) continue;

        int D = n->head_dim > 0 ? n->head_dim : 32;
        int NT = (D <= 32) ? 32 : ((D <= 64) ? 64 : 128);
        int NW = NT / 32;
        int min_blks = 256 / NT;
        int full_nt = (D == NT);
        int use_smem_ds = (D <= 64); /* D=32: 4 KB, D=64: 16 KB (0 bank conflict); D>64 stays local */
        const char *sync_stmt = (NW == 1) ? "__syncwarp();" : "__syncthreads();";
        const char *if_tid    = full_nt ? "" : "if (tid < D) ";
        const char *and_tid   = full_nt ? "" : " && tid < D";
        const char *ds_at     = use_smem_ds ? "s_ds[i][tid]" : "ds_col[i]";

        if (include_backward && D == 128 && TKM_HAS_HOOK(n->ssm_state_spec_id) &&
            !(emitted_helpers & 8u)) {
            emitted_helpers |= 8u;
            // Each lane keeps one of two columns and exchanges the other
            // with the partner holding the complementary lane bit.
            sb_printf(sb,
                "__device__ __forceinline__ float tkm_jit_gdn_pair(float a, float b, int lane, int bit) {\n"
                "    float send = (lane & bit) ? a : b;\n"
                "    float keep = (lane & bit) ? b : a;\n"
                "    return keep + __shfl_xor_sync(0xffffffffu, send, bit);\n"
                "}\n\n");
        }
        if (NW == 1 && !(emitted_helpers & 1u)) {
            emitted_helpers |= 1u;
            sb_printf(sb,
                "__device__ __forceinline__ float tkm_jit_gdn_warp_sum_32(float v) {\n"
                "    for (int m = 16; m >= 1; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);\n"
                "    return v;\n"
                "}\n\n");
        } else if (NW == 2 && !(emitted_helpers & 2u)) {
            emitted_helpers |= 2u;
            sb_printf(sb,
                "__device__ __forceinline__ float tkm_jit_gdn_block_sum_64(float v, float *s_red) {\n"
                "    int lane = threadIdx.x & 31; int wid = threadIdx.x >> 5;\n"
                "    for (int m = 16; m >= 1; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);\n"
                "    if (lane == 0) s_red[wid] = v;\n"
                "    __syncthreads();\n"
                "    float tot = s_red[0] + s_red[1];\n"
                "    __syncthreads();\n"
                "    return tot;\n"
                "}\n\n");
        } else if (NW == 4 && !(emitted_helpers & 4u)) {
            emitted_helpers |= 4u;
            sb_printf(sb,
                "__device__ __forceinline__ float tkm_jit_gdn_block_sum_128(float v, float *s_red) {\n"
                "    int lane = threadIdx.x & 31; int wid = threadIdx.x >> 5;\n"
                "    for (int m = 16; m >= 1; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);\n"
                "    if (lane == 0) s_red[wid] = v;\n"
                "    __syncthreads();\n"
                "    if (wid == 0) {\n"
                "        float wsum = (lane < 4) ? s_red[lane] : 0.0f;\n"
                "        wsum += __shfl_xor_sync(0xffffffffu, wsum, 2);\n"
                "        wsum += __shfl_xor_sync(0xffffffffu, wsum, 1);\n"
                "        if (lane == 0) s_red[0] = wsum;\n"
                "    }\n"
                "    __syncthreads();\n"
                "    float tot = s_red[0];\n"
                "    __syncthreads();\n"
                "    return tot;\n"
                "}\n\n");
        }

        const char *red_fn  = (NW == 1) ? "tkm_jit_gdn_warp_sum_32" :
                              (NW == 2) ? "tkm_jit_gdn_block_sum_64" : "tkm_jit_gdn_block_sum_128";
        const char *red_arg = (NW == 1) ? "" : ", s_red";

        const TkmOpSpec *sp_decay = TKM_HAS_HOOK(n->ssm_decay_spec_id) ? tkm_find_spec_by_id(g, n->ssm_decay_spec_id) : NULL;
        const TkmOpSpec *sp_beta  = TKM_HAS_HOOK(n->ssm_beta_spec_id)  ? tkm_find_spec_by_id(g, n->ssm_beta_spec_id)  : NULL;
        const TkmOpSpec *sp_state = TKM_HAS_HOOK(n->ssm_state_spec_id) ? tkm_find_spec_by_id(g, n->ssm_state_spec_id) : NULL;

        int decay_has_w = (sp_decay && (sp_decay->res_flags & RES_PARAM_WEIGHT));
        int beta_has_w  = (sp_beta  && (sp_beta->res_flags  & RES_PARAM_WEIGHT));

        /* Primary input variable name for decay/beta */
        const char *decay_in = "a";
        if (sp_decay && sp_decay->num_params > 0) {
            for (int i = 0; i < sp_decay->num_params; i++) {
                if (strcmp(sp_decay->param_names[i], "w") != 0) { decay_in = sp_decay->param_names[i]; break; }
            }
        }
        const char *beta_in = "b";
        if (sp_beta && sp_beta->num_params > 0) {
            for (int i = 0; i < sp_beta->num_params; i++) {
                if (strcmp(sp_beta->param_names[i], "w") != 0) { beta_in = sp_beta->param_names[i]; break; }
            }
        }

        char *d_decay_da = sp_decay ? diff_hook_spec_wrt(sp_decay, decay_in) : NULL;
        char *d_decay_dw = decay_has_w ? diff_hook_spec_wrt(sp_decay, "w") : NULL;
        char *d_beta_db  = sp_beta  ? diff_hook_spec_wrt(sp_beta,  beta_in)  : NULL;
        char *d_beta_dw  = beta_has_w  ? diff_hook_spec_wrt(sp_beta,  "w") : NULL;

        char *dst_ds = sp_state ? diff_hook_spec_wrt(sp_state, "s") : NULL;
        char *dst_dk = sp_state ? diff_hook_spec_wrt(sp_state, "k") : NULL;
        char *dst_dv = sp_state ? diff_hook_spec_wrt(sp_state, "v") : NULL;
        char *dst_du = sp_state ? diff_hook_spec_wrt(sp_state, "u") : NULL;
        char *dst_dg = sp_state ? diff_hook_spec_wrt(sp_state, "g") : NULL;
        char *dst_db = sp_state ? diff_hook_spec_wrt(sp_state, "b") : NULL;

        int state_uses_u_fwd = sp_state ? expr_uses_ident(sp_state->fwd_expr, "u") : 1;
        int state_needs_du   = sp_state ? !expr_is_zero_literal(dst_du) : 1;
        int state_uses_u_bwd = state_uses_u_fwd || state_needs_du ||
                               (sp_state && (expr_uses_ident(dst_ds, "u") || expr_uses_ident(dst_dk, "u") ||
                                             expr_uses_ident(dst_dv, "u") || expr_uses_ident(dst_dg, "u") ||
                                             expr_uses_ident(dst_db, "u")));

        sb_printf(sb, "// --- v14.0.0 Programmable GatedDeltaNet JIT (node #%d, D=%d, NT=%d) ---\n", nid, D, NT);

        /* ---- Forward Kernel ---- */
        sb_printf(sb,
            "extern \"C\" __global__ __launch_bounds__(%d, %d)\n"
            "void tkm_jit_gdn_fwd_n%d(\n"
            "    const __half * __restrict__ QKV_h, const __half * __restrict__ BA_h, const float * __restrict__ b_ba,\n"
            "    __half * __restrict__ Out_h, float * __restrict__ state_inout, float * __restrict__ spec_states_out,\n"
            "    float * __restrict__ chk_states, const int * __restrict__ d_active_rows, const int * __restrict__ d_seq_slots,\n"
            "    const float * __restrict__ hook_w_decay, const float * __restrict__ hook_w_beta,\n"
            "    int B, int T_run, int T_cap, int H, int D_arg, int load_state) {\n"
            "    const int D = %d; (void)D_arg;\n",
            NT, min_blks, nid, D);
        if (NW == 1) {
            sb_printf(sb, "    __shared__ float s_q[%d]; __shared__ float s_k[%d];\n", D, D);
        } else {
            sb_printf(sb, "    __shared__ float s_q[%d]; __shared__ float s_k[%d]; __shared__ float s_red[%d];\n", D, D, NW);
        }
        sb_printf(sb,
            "    int bh = blockIdx.x; int b = bh / H; int h = bh %% H; int tid = threadIdx.x;\n"
            "    if (b >= B) return;\n"
            "    int act_t = T_run;\n"
            "    if (d_active_rows) { int cand = *d_active_rows; if (cand > 0 && cand < act_t) act_t = cand; }\n"
            "    int slot_b = d_seq_slots ? d_seq_slots[b] : b;\n"
            "    size_t head_state_elems = (size_t)D * (size_t)D;\n"
            "    float *st_ptr = state_inout ? (state_inout + ((size_t)slot_b * (size_t)H + (size_t)h) * head_state_elems) : 0;\n"
            "    float s_col[%d];\n"
            "    for (int i = 0; i < D; i++) s_col[i] = (load_state && st_ptr%s) ? st_ptr[(size_t)i * (size_t)D + (size_t)tid] : 0.0f;\n"
            "    int inner = H * D; float inv_sqrt_d = rsqrtf((float)D);\n"
            "    float bias_beta = b_ba ? b_ba[h] : -1.0f; float bias_alpha = b_ba ? b_ba[H + h] : 2.0f;\n"
            "    float w_dec = hook_w_decay ? hook_w_decay[h] : %.9ef; (void)w_dec;\n"
            "    float w_bet = hook_w_beta  ? hook_w_beta[h]  : %.9ef; (void)w_bet;\n"
            "    int num_chk = (T_cap + 15) / 16;\n"
            "    for (int t = 0; t < act_t; t++) {\n"
            "        if (chk_states && (t & 15) == 0%s) {\n"
            "            int chk_idx = t / 16;\n"
            "            float *cp = chk_states + (((size_t)b * (size_t)num_chk + (size_t)chk_idx) * (size_t)H + (size_t)h) * head_state_elems;\n"
            "            for (int i = 0; i < D; i++) cp[(size_t)i * (size_t)D + (size_t)tid] = s_col[i];\n"
            "        }\n"
            "        size_t row = (size_t)b * (size_t)T_cap + (size_t)t;\n"
            "        const __half *qkv_r = QKV_h + row * (size_t)(3 * inner);\n",
            D, and_tid,
            sp_decay ? sp_decay->default_fval : 1.0f,
            sp_beta  ? sp_beta->default_fval  : 1.0f,
            and_tid);
        if (full_nt) {
            sb_printf(sb,
                "        float qv = __half2float(__ldg(&qkv_r[h * D + tid]));\n"
                "        float kv = __half2float(__ldg(&qkv_r[inner + h * D + tid]));\n"
                "        float vv = __half2float(__ldg(&qkv_r[2 * inner + h * D + tid]));\n");
        } else {
            sb_printf(sb,
                "        float qv = (tid < D) ? __half2float(__ldg(&qkv_r[h * D + tid])) : 0.0f;\n"
                "        float kv = (tid < D) ? __half2float(__ldg(&qkv_r[inner + h * D + tid])) : 0.0f;\n"
                "        float vv = (tid < D) ? __half2float(__ldg(&qkv_r[2 * inner + h * D + tid])) : 0.0f;\n");
        }
        sb_printf(sb,
            "        float q_sq = %s(qv * qv%s);\n"
            "        float k_sq = %s(kv * kv%s);\n"
            "        float rq = rsqrtf(q_sq + 1e-6f); float rk = rsqrtf(k_sq + 1e-6f);\n"
            "        %s{ s_q[tid] = qv * rq * inv_sqrt_d; s_k[tid] = kv * rk; }\n"
            "        %s\n"
            "        float raw_b = __half2float(__ldg(&BA_h[row * (size_t)(2 * H) + (size_t)h])) + bias_beta;\n"
            "        float raw_a = __half2float(__ldg(&BA_h[row * (size_t)(2 * H) + (size_t)(H + h)])) + bias_alpha;\n",
            red_fn, red_arg, red_fn, red_arg, if_tid, sync_stmt);

        if (sp_beta) {
            sb_printf(sb, "        float beta = 0.0f; { const float fval = %.9ef; (void)fval;\n", sp_beta->default_fval);
            emit_ssm_scalar_hook(sb, sp_beta, sp_beta->fwd_expr, "beta", "=", "raw_b", "w_bet", "        ");
            sb_printf(sb, "        }\n");
        } else {
            sb_printf(sb, "        float beta = tkm_sigmoidf(raw_b);\n");
        }
        if (sp_decay) {
            sb_printf(sb, "        float gamma = 0.0f; { const float fval = %.9ef; (void)fval;\n", sp_decay->default_fval);
            emit_ssm_scalar_hook(sb, sp_decay, sp_decay->fwd_expr, "gamma", "=", "raw_a", "w_dec", "        ");
            sb_printf(sb, "        }\n");
        } else {
            sb_printf(sb, "        float gamma = tkm_sigmoidf(raw_a);\n");
        }

        if (D > 114 && state_uses_u_fwd) {
            // Reuse shared K across passes without keeping the entire
            // vector live together with the state. All lanes participate,
            // including the idle lanes at non-power-of-two widths.
            sb_printf(sb,
                "        float u_raw = 0.0f;\n"
                "        %sfor (int i = 0; i < D; i++) u_raw = fmaf(s_col[i], s_k[i], u_raw);\n"
                "        __syncthreads();\n"
                "        %s{\n", if_tid, if_tid);
        } else {
            sb_printf(sb, "        %s{\n", if_tid);
            if (state_uses_u_fwd) {
                sb_printf(sb,
                    "            float u_raw = 0.0f;\n"
                    "            for (int i = 0; i < D; i++) u_raw = fmaf(s_col[i], s_k[i], u_raw);\n");
            } else {
                sb_printf(sb, "            float u_raw = 0.0f; (void)u_raw;\n");
            }
        }
        sb_printf(sb, "            float o_val = 0.0f;\n");
        if (sp_state) {
            sb_printf(sb, "            { const float fval = %.9ef; (void)fval;\n"
                          "            for (int i = 0; i < D; i++) {\n"
                          "                float s_prev_i = s_col[i]; float k_i = s_k[i]; float ns = 0.0f;\n",
                          sp_state->default_fval);
            emit_ssm_state_eval(sb, sp_state, sp_state->fwd_expr, "ns", "=",
                                "s_prev_i", "k_i", "vv", "u_raw", "gamma", "beta", "                ");
            sb_printf(sb, "                s_col[i] = ns; o_val = fmaf(ns, s_q[i], o_val);\n"
                          "            } }\n");
        } else {
            sb_printf(sb,
                "            float u = u_raw * gamma;\n"
                "            float delta = beta * (vv - u);\n"
                "            for (int i = 0; i < D; i++) {\n"
                "                float ns = fmaf(gamma, s_col[i], s_k[i] * delta);\n"
                "                s_col[i] = ns; o_val = fmaf(ns, s_q[i], o_val);\n"
                "            }\n");
        }
        sb_printf(sb,
            "            Out_h[row * (size_t)inner + (size_t)(h * D + tid)] = __float2half(o_val);\n"
            "            if (spec_states_out) {\n"
            "                float *sp = spec_states_out + (((size_t)t * (size_t)B + (size_t)b) * (size_t)H + (size_t)h) * head_state_elems;\n"
            "                for (int i = 0; i < D; i++) sp[(size_t)i * (size_t)D + (size_t)tid] = s_col[i];\n"
            "            }\n"
            "        }\n"
            "        %s\n"
            "    }\n"
            "    if (st_ptr && !spec_states_out%s) {\n"
            "        for (int i = 0; i < D; i++) st_ptr[(size_t)i * (size_t)D + (size_t)tid] = s_col[i];\n"
            "    }\n"
            "}\n\n", sync_stmt, and_tid);

        /* ---- Backward 16-Step Checkpointed Adjoint Kernel ---- */
        if (include_backward) {
            sb_printf(sb, "#ifndef TKM_INFER_ONLY\n");
            sb_printf(sb,
                "extern \"C\" __global__ __launch_bounds__(%d, %d)\n"
                "void tkm_jit_gdn_bwd_n%d(\n"
                "    const __half * __restrict__ QKV_h, const __half * __restrict__ BA_h, const float * __restrict__ b_ba,\n"
                "    const __half * __restrict__ dOut_h, const float * __restrict__ chk_states, float * __restrict__ chunk_ws,\n"
                "    __half * __restrict__ dQKV_h, __half * __restrict__ dBA_h, float * __restrict__ db_ba,\n"
                "    const float * __restrict__ hook_w_decay, const float * __restrict__ hook_w_beta,\n"
                "    float * __restrict__ hook_dw_decay, float * __restrict__ hook_dw_beta,\n"
                "    int B, int T, int H, int D_arg) {\n"
                "    const int D = %d; (void)D_arg;\n",
                NT, min_blks, nid, D);
            if (NW == 1) {
                sb_printf(sb,
                    "    __shared__ float s_q[%d]; __shared__ float s_k[%d];\n", D, D);
            } else {
                sb_printf(sb,
                    "    __shared__ float s_q[%d]; __shared__ float s_k[%d]; __shared__ float s_red[%d];\n"
                    "    __shared__ float s_dq[%d][%d]; __shared__ float s_dk[%d][%d];\n",
                    D, D, NW, NW, D, NW, D);
            }
            if (use_smem_ds) {
                sb_printf(sb, "    __shared__ float s_ds[%d][%d];\n", D, D);
            }
            if (NW == 1) {
                sb_printf(sb,
                    "    int bh = blockIdx.x; int b = bh / H; int h = bh %% H;\n"
                    "    int tid = threadIdx.x;\n");
            } else {
                sb_printf(sb,
                    "    int bh = blockIdx.x; int b = bh / H; int h = bh %% H;\n"
                    "    int tid = threadIdx.x; int lane = tid & 31; int wid = tid >> 5;\n");
            }
            sb_printf(sb,
                "    if (b >= B) return;\n"
                "    int inner = H * D; float inv_sqrt_d = rsqrtf((float)D);\n"
                "    float bias_beta = b_ba ? b_ba[h] : -1.0f; float bias_alpha = b_ba ? b_ba[H + h] : 2.0f;\n"
                "    float w_dec = hook_w_decay ? hook_w_decay[h] : %.9ef; (void)w_dec;\n"
                "    float w_bet = hook_w_beta  ? hook_w_beta[h]  : %.9ef; (void)w_bet;\n"
                "    int num_chk = (T + 15) / 16;\n"
                "    size_t head_state_elems = (size_t)D * (size_t)D;\n",
                sp_decay ? sp_decay->default_fval : 1.0f,
                sp_beta  ? sp_beta->default_fval  : 1.0f);
            if (use_smem_ds) {
                sb_printf(sb, "    %sfor (int i = 0; i < D; i++) s_ds[i][tid] = 0.0f;\n", if_tid);
            } else {
                sb_printf(sb, "    float ds_col[%d]; for (int i = 0; i < D; i++) ds_col[i] = 0.0f;\n", D);
            }
            sb_printf(sb,
                "    float db_beta_acc = 0.0f, db_alpha_acc = 0.0f, dw_dec_acc = 0.0f, dw_bet_acc = 0.0f;\n"
                "    float *my_ws = chunk_ws + (size_t)bh * 16 * head_state_elems;\n"
                "    for (int chk = num_chk - 1; chk >= 0; chk--) {\n"
                "        int t_start = chk * 16; int t_end = t_start + 16; if (t_end > T) t_end = T; int c_len = t_end - t_start;\n"
                "        {\n"
                "            const float *cp = chk_states + (((size_t)b * (size_t)num_chk + (size_t)chk) * (size_t)H + (size_t)h) * head_state_elems;\n");
            const int reg_replay = (D <= 32);
            if (reg_replay) {
                sb_printf(sb,
                    "            float s_r[%d];\n"
                    "            %sfor (int i = 0; i < D; i++) { float v0 = cp[(size_t)i * (size_t)D + (size_t)tid]; s_r[i] = v0; my_ws[(size_t)i * (size_t)D + (size_t)tid] = v0; }\n"
                    "            %s\n"
                    "            for (int tl = 0; tl < c_len - 1; tl++) {\n"
                    "                int t = t_start + tl; size_t row = (size_t)b * (size_t)T + (size_t)t;\n"
                    "                const __half *qkv_r = QKV_h + row * (size_t)(3 * inner);\n",
                    D, if_tid, sync_stmt);
            } else {
                sb_printf(sb,
                    "            %sfor (int i = 0; i < D; i++) my_ws[(size_t)i * (size_t)D + (size_t)tid] = cp[(size_t)i * (size_t)D + (size_t)tid];\n"
                    "            %s\n"
                    "            for (int tl = 0; tl < c_len - 1; tl++) {\n"
                    "                int t = t_start + tl; size_t row = (size_t)b * (size_t)T + (size_t)t;\n"
                    "                const __half *qkv_r = QKV_h + row * (size_t)(3 * inner);\n",
                    if_tid, sync_stmt);
            }
            if (full_nt) {
                sb_printf(sb,
                    "                float kv = __half2float(__ldg(&qkv_r[inner + h * D + tid]));\n"
                    "                float vv = __half2float(__ldg(&qkv_r[2 * inner + h * D + tid]));\n");
            } else {
                sb_printf(sb,
                    "                float kv = (tid < D) ? __half2float(__ldg(&qkv_r[inner + h * D + tid])) : 0.0f;\n"
                    "                float vv = (tid < D) ? __half2float(__ldg(&qkv_r[2 * inner + h * D + tid])) : 0.0f;\n");
            }
            sb_printf(sb,
                "                float k_sq = %s(kv * kv%s);\n"
                "                float rk = rsqrtf(k_sq + 1e-6f);\n"
                "                %ss_k[tid] = kv * rk;\n"
                "                %s\n"
                "                float raw_b = __half2float(__ldg(&BA_h[row * (size_t)(2 * H) + (size_t)h])) + bias_beta;\n"
                "                float raw_a = __half2float(__ldg(&BA_h[row * (size_t)(2 * H) + (size_t)(H + h)])) + bias_alpha;\n",
                red_fn, red_arg, if_tid, sync_stmt);

            if (sp_beta) {
                sb_printf(sb, "                float beta = 0.0f; { const float fval = %.9ef; (void)fval;\n", sp_beta->default_fval);
                emit_ssm_scalar_hook(sb, sp_beta, sp_beta->fwd_expr, "beta", "=", "raw_b", "w_bet", "                ");
                sb_printf(sb, "                }\n");
            } else {
                sb_printf(sb, "                float beta = tkm_sigmoidf(raw_b);\n");
            }
            if (sp_decay) {
                sb_printf(sb, "                float gamma = 0.0f; { const float fval = %.9ef; (void)fval;\n", sp_decay->default_fval);
                emit_ssm_scalar_hook(sb, sp_decay, sp_decay->fwd_expr, "gamma", "=", "raw_a", "w_dec", "                ");
                sb_printf(sb, "                }\n");
            } else {
                sb_printf(sb, "                float gamma = tkm_sigmoidf(raw_a);\n");
            }

            sb_printf(sb,
                "                %s{\n"
                "                    %s"
                "                    float       *next_s = my_ws + (size_t)(tl + 1) * head_state_elems;\n",
                if_tid,
                reg_replay ? "" : "const float *prev_s = my_ws + (size_t)tl * head_state_elems;\n");
            if (state_uses_u_fwd) {
                sb_printf(sb,
                    "                    float u_raw = 0.0f;\n"
                    "                    for (int i = 0; i < D; i++) u_raw = fmaf(%s, s_k[i], u_raw);\n",
                    reg_replay ? "s_r[i]" : "prev_s[(size_t)i * (size_t)D + (size_t)tid]");
            } else {
                sb_printf(sb, "                    float u_raw = 0.0f; (void)u_raw;\n");
            }
            if (sp_state) {
                sb_printf(sb, "                    { const float fval = %.9ef; (void)fval;\n"
                              "                    for (int i = 0; i < D; i++) {\n"
                              "                        float sp = %s; float ki = s_k[i]; float ns = 0.0f;\n",
                              sp_state->default_fval,
                              reg_replay ? "s_r[i]" : "prev_s[(size_t)i * (size_t)D + (size_t)tid]");
                emit_ssm_state_eval(sb, sp_state, sp_state->fwd_expr, "ns", "=",
                                    "sp", "ki", "vv", "u_raw", "gamma", "beta", "                        ");
                sb_printf(sb, "                        %snext_s[(size_t)i * (size_t)D + (size_t)tid] = ns;\n"
                              "                    } }\n",
                              reg_replay ? "s_r[i] = ns; " : "");
            } else {
                sb_printf(sb,
                    "                    float delta = beta * (vv - gamma * u_raw);\n"
                    "                    for (int i = 0; i < D; i++) {\n"
                    "                        float sp = %s;\n"
                    "                        float ns = fmaf(gamma, sp, s_k[i] * delta);\n"
                    "                        %snext_s[(size_t)i * (size_t)D + (size_t)tid] = ns;\n"
                    "                    }\n",
                    reg_replay ? "s_r[i]" : "prev_s[(size_t)i * (size_t)D + (size_t)tid]",
                    reg_replay ? "s_r[i] = ns; " : "");
            }
            sb_printf(sb,
                "                }\n"
                "                %s\n"
                "            }\n"
                "        }\n"
                "        for (int tl = c_len - 1; tl >= 0; tl--) {\n"
                "            int t = t_start + tl; size_t row = (size_t)b * (size_t)T + (size_t)t;\n"
                "            const __half *qkv_r = QKV_h + row * (size_t)(3 * inner);\n",
                sync_stmt);
            if (full_nt) {
                sb_printf(sb,
                    "            float qv  = __half2float(__ldg(&qkv_r[h * D + tid]));\n"
                    "            float kv  = __half2float(__ldg(&qkv_r[inner + h * D + tid]));\n"
                    "            float vv  = __half2float(__ldg(&qkv_r[2 * inner + h * D + tid]));\n"
                    "            float doj = __half2float(__ldg(&dOut_h[row * (size_t)inner + (size_t)(h * D + tid)]));\n");
            } else {
                sb_printf(sb,
                    "            float qv  = (tid < D) ? __half2float(__ldg(&qkv_r[h * D + tid])) : 0.0f;\n"
                    "            float kv  = (tid < D) ? __half2float(__ldg(&qkv_r[inner + h * D + tid])) : 0.0f;\n"
                    "            float vv  = (tid < D) ? __half2float(__ldg(&qkv_r[2 * inner + h * D + tid])) : 0.0f;\n"
                    "            float doj = (tid < D) ? __half2float(__ldg(&dOut_h[row * (size_t)inner + (size_t)(h * D + tid)])) : 0.0f;\n");
            }
            sb_printf(sb,
                "            float q_sq = %s(qv * qv%s);\n"
                "            float k_sq = %s(kv * kv%s);\n"
                "            float rq = rsqrtf(q_sq + 1e-6f); float rk = rsqrtf(k_sq + 1e-6f);\n"
                "            %s{ s_q[tid] = qv * rq * inv_sqrt_d; s_k[tid] = kv * rk; }\n"
                "            %s\n"
                "            float raw_b = __half2float(__ldg(&BA_h[row * (size_t)(2 * H) + (size_t)h])) + bias_beta;\n"
                "            float raw_a = __half2float(__ldg(&BA_h[row * (size_t)(2 * H) + (size_t)(H + h)])) + bias_alpha;\n",
                red_fn, red_arg, red_fn, red_arg, if_tid, sync_stmt);

            if (sp_beta) {
                sb_printf(sb, "            float beta = 0.0f; { const float fval = %.9ef; (void)fval;\n", sp_beta->default_fval);
                emit_ssm_scalar_hook(sb, sp_beta, sp_beta->fwd_expr, "beta", "=", "raw_b", "w_bet", "            ");
                sb_printf(sb, "            }\n");
            } else {
                sb_printf(sb, "            float beta = tkm_sigmoidf(raw_b);\n");
            }
            if (sp_decay) {
                sb_printf(sb, "            float gamma = 0.0f; { const float fval = %.9ef; (void)fval;\n", sp_decay->default_fval);
                emit_ssm_scalar_hook(sb, sp_decay, sp_decay->fwd_expr, "gamma", "=", "raw_a", "w_dec", "            ");
                sb_printf(sb, "            }\n");
            } else {
                sb_printf(sb, "            float gamma = tkm_sigmoidf(raw_a);\n");
            }

            sb_printf(sb, "            const float *prev_s = my_ws + (size_t)tl * head_state_elems;\n");
            if (NW == 1) {
                sb_printf(sb, "            float dq_hat = 0.0f, dk_hat = 0.0f;\n");
            }

            if (sp_state) {
                if (state_uses_u_bwd) {
                    sb_printf(sb,
                        "            float u_raw = 0.0f;\n"
                        "            %sfor (int i = 0; i < D; i++) u_raw = fmaf(prev_s[(size_t)i * (size_t)D + (size_t)tid], s_k[i], u_raw);\n",
                        if_tid);
                } else {
                    sb_printf(sb, "            float u_raw = 0.0f; (void)u_raw;\n");
                }
                if (state_needs_du) {
                    sb_printf(sb,
                        "            float du_j = 0.0f, dv_j = 0.0f, dbeta_part = 0.0f, dgamma_part = 0.0f;\n"
                        "            { const float fval = %.9ef; (void)fval;\n"
                        "            %s{\n"
                        "                for (int i = 0; i < D; i++) {\n"
                        "                    float sp = prev_s[(size_t)i * (size_t)D + (size_t)tid]; float ki = s_k[i];\n"
                        "                    float g_ij = %s + s_q[i] * doj;\n"
                        "                    float df_du = 0.0f;\n",
                        sp_state->default_fval, if_tid, ds_at);
                    emit_ssm_state_eval(sb, sp_state, dst_du, "df_du", "=",
                                        "sp", "ki", "vv", "u_raw", "gamma", "beta", "                    ");
                    sb_printf(sb,
                        "                    du_j = fmaf(g_ij, df_du, du_j);\n"
                        "                }\n"
                        "            }\n");
                } else {
                    sb_printf(sb,
                        "            float dv_j = 0.0f, dbeta_part = 0.0f, dgamma_part = 0.0f;\n"
                        "            { const float fval = %.9ef; (void)fval;\n",
                        sp_state->default_fval);
                }
                if ((D & 3) == 0) {
                    /* 4x interleaved warp-shuffle pipelining: hides 20-cycle MIO SHFL latency */
                    sb_printf(sb, "            for (int i = 0; i < D; i += 4) {\n"
                                  "                float dq_p0, dq_p1, dq_p2, dq_p3;\n"
                                  "                float dk_p0, dk_p1, dk_p2, dk_p3;\n");
                    for (int u = 0; u < 4; u++) {
                        char ds_u[32];
                        snprintf(ds_u, sizeof(ds_u), use_smem_ds ? "s_ds[i+%d][tid]" : "ds_col[i+%d]", u);
                        sb_printf(sb, "                {\n");
                        if (full_nt) {
                            sb_printf(sb,
                                "                    float sp = prev_s[(size_t)(i+%d) * (size_t)D + (size_t)tid];\n"
                                "                    float ki = s_k[i+%d];\n"
                                "                    float g_ij = %s + s_q[i+%d] * doj;\n",
                                u, u, ds_u, u);
                        } else {
                            sb_printf(sb,
                                "                    float sp = (tid < D) ? prev_s[(size_t)(i+%d) * (size_t)D + (size_t)tid] : 0.0f;\n"
                                "                    float ki = s_k[i+%d];\n"
                                "                    float g_ij = (tid < D) ? (%s + s_q[i+%d] * doj) : 0.0f;\n",
                                u, u, ds_u, u);
                        }
                        sb_printf(sb,
                            "                    float st_ij = 0.0f, df_ds = 0.0f, df_dk = 0.0f, df_dv = 0.0f, df_dg = 0.0f, df_db = 0.0f;\n"
                            "                    %s{\n", if_tid);
                        emit_ssm_state_eval(sb, sp_state, sp_state->fwd_expr, "st_ij", "=", "sp", "ki", "vv", "u_raw", "gamma", "beta", "                        ");
                        emit_ssm_state_eval(sb, sp_state, dst_ds, "df_ds", "=", "sp", "ki", "vv", "u_raw", "gamma", "beta", "                        ");
                        emit_ssm_state_eval(sb, sp_state, dst_dk, "df_dk", "=", "sp", "ki", "vv", "u_raw", "gamma", "beta", "                        ");
                        emit_ssm_state_eval(sb, sp_state, dst_dv, "df_dv", "=", "sp", "ki", "vv", "u_raw", "gamma", "beta", "                        ");
                        emit_ssm_state_eval(sb, sp_state, dst_dg, "df_dg", "=", "sp", "ki", "vv", "u_raw", "gamma", "beta", "                        ");
                        emit_ssm_state_eval(sb, sp_state, dst_db, "df_db", "=", "sp", "ki", "vv", "u_raw", "gamma", "beta", "                        ");
                        sb_printf(sb,
                            "                        dv_j        = fmaf(g_ij, df_dv, dv_j);\n"
                            "                        dgamma_part = fmaf(g_ij, df_dg, dgamma_part);\n"
                            "                        dbeta_part  = fmaf(g_ij, df_db, dbeta_part);\n");
                        if (state_needs_du) {
                            sb_printf(sb, "                        %s = fmaf(du_j, ki, g_ij * df_ds);\n                    }\n", ds_u);
                        } else {
                            sb_printf(sb, "                        %s = g_ij * df_ds;\n                    }\n", ds_u);
                        }
                        if (full_nt) {
                            sb_printf(sb, "                    dq_p%d = st_ij * doj;\n", u);
                            if (state_needs_du)
                                sb_printf(sb, "                    dk_p%d = fmaf(du_j, sp, g_ij * df_dk);\n", u);
                            else
                                sb_printf(sb, "                    dk_p%d = g_ij * df_dk;\n", u);
                        } else {
                            sb_printf(sb, "                    dq_p%d = (tid < D) ? (st_ij * doj) : 0.0f;\n", u);
                            if (state_needs_du)
                                sb_printf(sb, "                    dk_p%d = (tid < D) ? fmaf(du_j, sp, g_ij * df_dk) : 0.0f;\n", u);
                            else
                                sb_printf(sb, "                    dk_p%d = (tid < D) ? (g_ij * df_dk) : 0.0f;\n", u);
                        }
                        sb_printf(sb, "                }\n");
                    }
                    if (D == 128) {
                        // Lane bits 4:3 select one of the four rows. Bit 2
                        // selects dQ or dK. Finish the same XOR tree within
                        // each quartet. All lanes execute all shuffles.
                        sb_printf(sb,
                            "                float q0 = tkm_jit_gdn_pair(dq_p0, dq_p2, lane, 16);\n"
                            "                float q1 = tkm_jit_gdn_pair(dq_p1, dq_p3, lane, 16);\n"
                            "                float k0 = tkm_jit_gdn_pair(dk_p0, dk_p2, lane, 16);\n"
                            "                float k1 = tkm_jit_gdn_pair(dk_p1, dk_p3, lane, 16);\n"
                            "                float q = tkm_jit_gdn_pair(q0, q1, lane, 8);\n"
                            "                float k = tkm_jit_gdn_pair(k0, k1, lane, 8);\n"
                            "                float part = tkm_jit_gdn_pair(q, k, lane, 4);\n"
                            "                part += __shfl_xor_sync(0xffffffffu, part, 2);\n"
                            "                part += __shfl_xor_sync(0xffffffffu, part, 1);\n"
                            "                if ((lane & 7) == 0) s_dq[wid][i+(lane>>3)] = part;\n"
                            "                if ((lane & 7) == 4) s_dk[wid][i+(lane>>3)] = part;\n");
                    } else {
                        sb_printf(sb,
                            "                #pragma unroll\n"
                            "                for (int sh = 16; sh >= 1; sh >>= 1) {\n"
                            "                    dq_p0 += __shfl_xor_sync(0xffffffffu, dq_p0, sh);\n"
                            "                    dk_p0 += __shfl_xor_sync(0xffffffffu, dk_p0, sh);\n"
                            "                    dq_p1 += __shfl_xor_sync(0xffffffffu, dq_p1, sh);\n"
                            "                    dk_p1 += __shfl_xor_sync(0xffffffffu, dk_p1, sh);\n"
                            "                    dq_p2 += __shfl_xor_sync(0xffffffffu, dq_p2, sh);\n"
                            "                    dk_p2 += __shfl_xor_sync(0xffffffffu, dk_p2, sh);\n"
                            "                    dq_p3 += __shfl_xor_sync(0xffffffffu, dq_p3, sh);\n"
                            "                    dk_p3 += __shfl_xor_sync(0xffffffffu, dk_p3, sh);\n"
                            "                }\n");
                        if (NW == 1) {
                            sb_printf(sb,
                                "                if (tid == i + 0) { dq_hat = dq_p0; dk_hat = dk_p0; }\n"
                                "                if (tid == i + 1) { dq_hat = dq_p1; dk_hat = dk_p1; }\n"
                                "                if (tid == i + 2) { dq_hat = dq_p2; dk_hat = dk_p2; }\n"
                                "                if (tid == i + 3) { dq_hat = dq_p3; dk_hat = dk_p3; }\n");
                        } else {
                            sb_printf(sb,
                                "                if (lane == 0) {\n"
                                "                    s_dq[wid][i+0] = dq_p0; s_dk[wid][i+0] = dk_p0;\n"
                                "                    s_dq[wid][i+1] = dq_p1; s_dk[wid][i+1] = dk_p1;\n"
                                "                    s_dq[wid][i+2] = dq_p2; s_dk[wid][i+2] = dk_p2;\n"
                                "                    s_dq[wid][i+3] = dq_p3; s_dk[wid][i+3] = dk_p3;\n"
                                "                }\n");
                        }
                    }
                    sb_printf(sb, "            } }\n");
                } else {
                sb_printf(sb, "            for (int i = 0; i < D; i++) {\n");
                if (full_nt) {
                    sb_printf(sb,
                        "                float sp = prev_s[(size_t)i * (size_t)D + (size_t)tid];\n"
                        "                float ki = s_k[i];\n"
                        "                float g_ij = %s + s_q[i] * doj;\n",
                        ds_at);
                } else {
                    sb_printf(sb,
                        "                float sp = (tid < D) ? prev_s[(size_t)i * (size_t)D + (size_t)tid] : 0.0f;\n"
                        "                float ki = s_k[i];\n"
                        "                float g_ij = (tid < D) ? (%s + s_q[i] * doj) : 0.0f;\n",
                        ds_at);
                }
                sb_printf(sb,
                    "                float st_ij = 0.0f, df_ds = 0.0f, df_dk = 0.0f, df_dv = 0.0f, df_dg = 0.0f, df_db = 0.0f;\n"
                    "                %s{\n", if_tid);
                emit_ssm_state_eval(sb, sp_state, sp_state->fwd_expr, "st_ij", "=", "sp", "ki", "vv", "u_raw", "gamma", "beta", "                    ");
                emit_ssm_state_eval(sb, sp_state, dst_ds, "df_ds", "=", "sp", "ki", "vv", "u_raw", "gamma", "beta", "                    ");
                emit_ssm_state_eval(sb, sp_state, dst_dk, "df_dk", "=", "sp", "ki", "vv", "u_raw", "gamma", "beta", "                    ");
                emit_ssm_state_eval(sb, sp_state, dst_dv, "df_dv", "=", "sp", "ki", "vv", "u_raw", "gamma", "beta", "                    ");
                emit_ssm_state_eval(sb, sp_state, dst_dg, "df_dg", "=", "sp", "ki", "vv", "u_raw", "gamma", "beta", "                    ");
                emit_ssm_state_eval(sb, sp_state, dst_db, "df_db", "=", "sp", "ki", "vv", "u_raw", "gamma", "beta", "                    ");
                sb_printf(sb,
                    "                    dv_j        = fmaf(g_ij, df_dv, dv_j);\n"
                    "                    dgamma_part = fmaf(g_ij, df_dg, dgamma_part);\n"
                    "                    dbeta_part  = fmaf(g_ij, df_db, dbeta_part);\n");
                if (state_needs_du) {
                    sb_printf(sb, "                    %s = fmaf(du_j, ki, g_ij * df_ds);\n                }\n", ds_at);
                } else {
                    sb_printf(sb, "                    %s = g_ij * df_ds;\n                }\n", ds_at);
                }
                if (full_nt) {
                    sb_printf(sb, "                float dq_p = st_ij * doj;\n");
                    if (state_needs_du)
                        sb_printf(sb, "                float dk_p = fmaf(du_j, sp, g_ij * df_dk);\n");
                    else
                        sb_printf(sb, "                float dk_p = g_ij * df_dk;\n");
                } else {
                    sb_printf(sb, "                float dq_p = (tid < D) ? (st_ij * doj) : 0.0f;\n");
                    if (state_needs_du)
                        sb_printf(sb, "                float dk_p = (tid < D) ? fmaf(du_j, sp, g_ij * df_dk) : 0.0f;\n");
                    else
                        sb_printf(sb, "                float dk_p = (tid < D) ? (g_ij * df_dk) : 0.0f;\n");
                }
                sb_printf(sb,
                    "                for (int sh = 16; sh >= 1; sh >>= 1) {\n"
                    "                    dq_p += __shfl_xor_sync(0xffffffffu, dq_p, sh);\n"
                    "                    dk_p += __shfl_xor_sync(0xffffffffu, dk_p, sh);\n"
                    "                }\n"
                    "                %s\n"
                    "            } }\n",
                    (NW == 1) ? "if (tid == i) { dq_hat = dq_p; dk_hat = dk_p; }"
                              : "if (lane == 0) { s_dq[wid][i] = dq_p; s_dk[wid][i] = dk_p; }");
                }
            } else {
                sb_printf(sb,
                    "            float u_j = 0.0f, ddelta_j = 0.0f;\n"
                    "            %s{\n"
                    "                for (int i = 0; i < D; i++) {\n"
                    "                    float sp = prev_s[(size_t)i * (size_t)D + (size_t)tid];\n"
                    "                    u_j = fmaf(sp, s_k[i], u_j);\n"
                    "                    float g_ij = %s + s_q[i] * doj;\n"
                    "                    ddelta_j = fmaf(g_ij, s_k[i], ddelta_j);\n"
                    "                }\n"
                    "                u_j *= gamma;\n"
                    "            }\n",
                    if_tid, ds_at);
                if (full_nt) {
                    sb_printf(sb,
                        "            float delta_j = beta * (vv - u_j);\n"
                        "            float dv_j = beta * ddelta_j;\n"
                        "            float du_j = -beta * ddelta_j;\n"
                        "            float dbeta_part = ddelta_j * (vv - u_j);\n"
                        "            float dgamma_part = 0.0f;\n"
                        "            for (int i = 0; i < D; i++) {\n"
                        "                float sp = prev_s[(size_t)i * (size_t)D + (size_t)tid];\n"
                        "                float st_ij = fmaf(gamma, sp, s_k[i] * delta_j);\n"
                        "                float g_ij = %s + s_q[i] * doj;\n"
                        "                float m_ij = fmaf(s_k[i], du_j, g_ij);\n"
                        "                dgamma_part = fmaf(sp, m_ij, dgamma_part); %s = gamma * m_ij;\n"
                        "                float dq_p = st_ij * doj;\n"
                        "                float dk_p = fmaf(gamma * sp, du_j, g_ij * delta_j);\n",
                        ds_at, ds_at);
                } else {
                    sb_printf(sb,
                        "            float delta_j = (tid < D) ? (beta * (vv - u_j)) : 0.0f;\n"
                        "            float dv_j = (tid < D) ? (beta * ddelta_j) : 0.0f;\n"
                        "            float du_j = (tid < D) ? (-beta * ddelta_j) : 0.0f;\n"
                        "            float dbeta_part = (tid < D) ? (ddelta_j * (vv - u_j)) : 0.0f;\n"
                        "            float dgamma_part = 0.0f;\n"
                        "            for (int i = 0; i < D; i++) {\n"
                        "                float sp = (tid < D) ? prev_s[(size_t)i * (size_t)D + (size_t)tid] : 0.0f;\n"
                        "                float st_ij = fmaf(gamma, sp, s_k[i] * delta_j);\n"
                        "                float g_ij = (tid < D) ? (%s + s_q[i] * doj) : 0.0f;\n"
                        "                float m_ij = fmaf(s_k[i], du_j, g_ij);\n"
                        "                if (tid < D) { dgamma_part = fmaf(sp, m_ij, dgamma_part); %s = gamma * m_ij; }\n"
                        "                float dq_p = (tid < D) ? (st_ij * doj) : 0.0f;\n"
                        "                float dk_p = (tid < D) ? fmaf(gamma * sp, du_j, g_ij * delta_j) : 0.0f;\n",
                        ds_at, ds_at);
                }
                sb_printf(sb,
                    "                for (int sh = 16; sh >= 1; sh >>= 1) {\n"
                    "                    dq_p += __shfl_xor_sync(0xffffffffu, dq_p, sh);\n"
                    "                    dk_p += __shfl_xor_sync(0xffffffffu, dk_p, sh);\n"
                    "                }\n"
                    "                %s\n"
                    "            }\n",
                    (NW == 1) ? "if (tid == i) { dq_hat = dq_p; dk_hat = dk_p; }"
                              : "if (lane == 0) { s_dq[wid][i] = dq_p; s_dk[wid][i] = dk_p; }");
            }

            if (NW > 1) sb_printf(sb, "            __syncthreads();\n");
            sb_printf(sb,
                "            float dbeta  = %s(dbeta_part%s);\n"
                "            float dgamma = %s(dgamma_part%s);\n",
                red_fn, red_arg, red_fn, red_arg);
            if (sp_beta) {
                sb_printf(sb, "            float draw_b = 0.0f; { const float fval = %.9ef; (void)fval; float db_dr = 0.0f;\n", sp_beta->default_fval);
                emit_ssm_scalar_hook(sb, sp_beta, d_beta_db, "db_dr", "=", "raw_b", "w_bet", "            ");
                sb_printf(sb, "            draw_b = dbeta * db_dr;\n");
                if (beta_has_w && d_beta_dw) {
                    sb_printf(sb, "            if (tid == 0) { float db_dw = 0.0f;\n");
                    emit_ssm_scalar_hook(sb, sp_beta, d_beta_dw, "db_dw", "=", "raw_b", "w_bet", "            ");
                    sb_printf(sb, "            dw_bet_acc += dbeta * db_dw; }\n");
                }
                sb_printf(sb, "            }\n");
            } else {
                sb_printf(sb, "            float draw_b = dbeta * beta * (1.0f - beta);\n");
            }
            if (sp_decay) {
                sb_printf(sb, "            float draw_a = 0.0f; { const float fval = %.9ef; (void)fval; float dg_dr = 0.0f;\n", sp_decay->default_fval);
                emit_ssm_scalar_hook(sb, sp_decay, d_decay_da, "dg_dr", "=", "raw_a", "w_dec", "            ");
                sb_printf(sb, "            draw_a = dgamma * dg_dr;\n");
                if (decay_has_w && d_decay_dw) {
                    sb_printf(sb, "            if (tid == 0) { float dg_dw = 0.0f;\n");
                    emit_ssm_scalar_hook(sb, sp_decay, d_decay_dw, "dg_dw", "=", "raw_a", "w_dec", "            ");
                    sb_printf(sb, "            dw_dec_acc += dgamma * dg_dw; }\n");
                }
                sb_printf(sb, "            }\n");
            } else {
                sb_printf(sb, "            float draw_a = dgamma * gamma * (1.0f - gamma);\n");
            }

            if (NW == 2) {
                if (full_nt) {
                    sb_printf(sb,
                        "            float dq_hat = s_dq[0][tid] + s_dq[1][tid];\n"
                        "            float dk_hat = s_dk[0][tid] + s_dk[1][tid];\n");
                } else {
                    sb_printf(sb,
                        "            float dq_hat = (tid < D) ? (s_dq[0][tid] + s_dq[1][tid]) : 0.0f;\n"
                        "            float dk_hat = (tid < D) ? (s_dk[0][tid] + s_dk[1][tid]) : 0.0f;\n");
                }
            } else if (NW == 4) {
                if (full_nt) {
                    sb_printf(sb,
                        "            float dq_hat = s_dq[0][tid] + s_dq[1][tid] + s_dq[2][tid] + s_dq[3][tid];\n"
                        "            float dk_hat = s_dk[0][tid] + s_dk[1][tid] + s_dk[2][tid] + s_dk[3][tid];\n");
                } else {
                    sb_printf(sb,
                        "            float dq_hat = (tid < D) ? (s_dq[0][tid] + s_dq[1][tid] + s_dq[2][tid] + s_dq[3][tid]) : 0.0f;\n"
                        "            float dk_hat = (tid < D) ? (s_dk[0][tid] + s_dk[1][tid] + s_dk[2][tid] + s_dk[3][tid]) : 0.0f;\n");
                }
            }
            sb_printf(sb,
                "            float tdq = (rq * inv_sqrt_d) * dq_hat; float tdk = rk * dk_hat;\n"
                "            float q_dot_tdq = %s(qv * tdq%s);\n"
                "            float k_dot_tdk = %s(kv * tdk%s);\n"
                "            %s{\n"
                "                float dq_final = tdq - (rq * rq) * q_dot_tdq * qv;\n"
                "                float dk_final = tdk - (rk * rk) * k_dot_tdk * kv;\n"
                "                __half *dqkv_r = dQKV_h + row * (size_t)(3 * inner);\n"
                "                dqkv_r[h * D + tid] = __float2half(dq_final);\n"
                "                dqkv_r[inner + h * D + tid] = __float2half(dk_final);\n"
                "                dqkv_r[2 * inner + h * D + tid] = __float2half(dv_j);\n"
                "            }\n"
                "            if (tid == 0) {\n"
                "                dBA_h[row * (size_t)(2 * H) + (size_t)h]       = __float2half(draw_b);\n"
                "                dBA_h[row * (size_t)(2 * H) + (size_t)(H + h)] = __float2half(draw_a);\n"
                "                db_beta_acc += draw_b; db_alpha_acc += draw_a;\n"
                "            }\n"
                "            %s\n"
                "        }\n"
                "    }\n"
                "    if (tid == 0) {\n"
                "        if (db_ba) { atomicAdd(&db_ba[h], db_beta_acc); atomicAdd(&db_ba[H + h], db_alpha_acc); }\n"
                "        if (hook_dw_decay) atomicAdd(&hook_dw_decay[h], dw_dec_acc);\n"
                "        if (hook_dw_beta)  atomicAdd(&hook_dw_beta[h],  dw_bet_acc);\n"
                "    }\n"
                "}\n"
                "#endif\n\n",
                red_fn, red_arg, red_fn, red_arg, if_tid, sync_stmt);
        }

        /* v14.2.0: Lightweight pointwise gate kernels for Chunk-wise WY path (decay=/beta= hooks without state_update=) */
        if (!sp_state) {
            sb_printf(sb,
                "// --- v14.2.0 GatedDeltaNet Pointwise Gate Hooks for Chunk-wise WY (node #%d) ---\n"
                "extern \"C\" __global__ __launch_bounds__(256, 4)\n"
                "void tkm_jit_gdn_gate_fwd_n%d(\n"
                "    const __half * __restrict__ BA_h, const float * __restrict__ b_ba,\n"
                "    const float * __restrict__ hook_w_decay, const float * __restrict__ hook_w_beta,\n"
                "    float * __restrict__ gamma_out, float * __restrict__ beta_out,\n"
                "    int B, int T, int H) {\n"
                "    int idx = blockIdx.x * blockDim.x + threadIdx.x;\n"
                "    int total = B * H * T;\n"
                "    if (idx >= total) return;\n"
                "    int t  = idx %% T;\n"
                "    int bh = idx / T;\n"
                "    int b  = bh / H;\n"
                "    int h  = bh %% H;\n"
                "    size_t row = (size_t)b * (size_t)T + (size_t)t;\n"
                "    float bias_beta  = b_ba ? b_ba[h]     : -1.0f;\n"
                "    float bias_alpha = b_ba ? b_ba[H + h] :  2.0f;\n"
                "    float raw_b = __half2float(__ldg(&BA_h[row * (size_t)(2 * H) + (size_t)h])) + bias_beta;\n"
                "    float raw_a = __half2float(__ldg(&BA_h[row * (size_t)(2 * H) + (size_t)(H + h)])) + bias_alpha;\n"
                "    float w_dec = hook_w_decay ? hook_w_decay[h] : %.9ef; (void)w_dec;\n"
                "    float w_bet = hook_w_beta  ? hook_w_beta[h]  : %.9ef; (void)w_bet;\n",
                nid, nid,
                sp_decay ? sp_decay->default_fval : 1.0f,
                sp_beta  ? sp_beta->default_fval  : 1.0f);
            if (sp_beta) {
                sb_printf(sb, "    float beta = 0.0f; { const float fval = %.9ef; (void)fval;\n", sp_beta->default_fval);
                emit_ssm_scalar_hook(sb, sp_beta, sp_beta->fwd_expr, "beta", "=", "raw_b", "w_bet", "    ");
                sb_printf(sb, "    }\n");
            } else {
                sb_printf(sb, "    float beta = tkm_sigmoidf(raw_b);\n");
            }
            if (sp_decay) {
                sb_printf(sb, "    float gamma = 0.0f; { const float fval = %.9ef; (void)fval;\n", sp_decay->default_fval);
                emit_ssm_scalar_hook(sb, sp_decay, sp_decay->fwd_expr, "gamma", "=", "raw_a", "w_dec", "    ");
                sb_printf(sb, "    }\n");
            } else {
                sb_printf(sb, "    float gamma = tkm_sigmoidf(raw_a);\n");
            }
            sb_printf(sb,
                "    gamma_out[idx] = gamma;\n"
                "    beta_out[idx]  = beta;\n"
                "}\n\n");

            if (include_backward) {
                sb_printf(sb,
                    "#ifndef TKM_INFER_ONLY\n"
                    "extern \"C\" __global__ __launch_bounds__(256, 4)\n"
                    "void tkm_jit_gdn_gate_bwd_n%d(\n"
                    "    const __half * __restrict__ BA_h, const float * __restrict__ b_ba,\n"
                    "    const float * __restrict__ dgamma_in, const float * __restrict__ dbeta_in,\n"
                    "    const float * __restrict__ hook_w_decay, const float * __restrict__ hook_w_beta,\n"
                    "    __half * __restrict__ dBA_h, float * __restrict__ db_ba,\n"
                    "    float * __restrict__ hook_dw_decay, float * __restrict__ hook_dw_beta,\n"
                    "    int B, int T, int H) {\n"
                    "    int bh = blockIdx.x;\n"
                    "    int b = bh / H; int h = bh %% H;\n"
                    "    if (b >= B) return;\n"
                    "    float bias_beta  = b_ba ? b_ba[h]     : -1.0f;\n"
                    "    float bias_alpha = b_ba ? b_ba[H + h] :  2.0f;\n"
                    "    float w_dec = hook_w_decay ? hook_w_decay[h] : %.9ef; (void)w_dec;\n"
                    "    float w_bet = hook_w_beta  ? hook_w_beta[h]  : %.9ef; (void)w_bet;\n"
                    "    float db_b_acc = 0.0f, db_a_acc = 0.0f, dw_dec_acc = 0.0f, dw_bet_acc = 0.0f;\n"
                    "    for (int t = threadIdx.x; t < T; t += blockDim.x) {\n"
                    "        size_t row  = (size_t)b * (size_t)T + (size_t)t;\n"
                    "        size_t gidx = (size_t)bh * (size_t)T + (size_t)t;\n"
                    "        float raw_b = __half2float(__ldg(&BA_h[row * (size_t)(2 * H) + (size_t)h])) + bias_beta;\n"
                    "        float raw_a = __half2float(__ldg(&BA_h[row * (size_t)(2 * H) + (size_t)(H + h)])) + bias_alpha;\n"
                    "        float dgamma = dgamma_in[gidx];\n"
                    "        float dbeta  = dbeta_in[gidx];\n",
                    nid,
                    sp_decay ? sp_decay->default_fval : 1.0f,
                    sp_beta  ? sp_beta->default_fval  : 1.0f);
                if (sp_beta) {
                    sb_printf(sb, "        float draw_b = 0.0f; { const float fval = %.9ef; (void)fval; float db_dr = 0.0f;\n", sp_beta->default_fval);
                    emit_ssm_scalar_hook(sb, sp_beta, d_beta_db, "db_dr", "=", "raw_b", "w_bet", "        ");
                    sb_printf(sb, "        draw_b = dbeta * db_dr;\n");
                    if (beta_has_w && d_beta_dw) {
                        sb_printf(sb, "        { float db_dw = 0.0f;\n");
                        emit_ssm_scalar_hook(sb, sp_beta, d_beta_dw, "db_dw", "=", "raw_b", "w_bet", "        ");
                        sb_printf(sb, "        dw_bet_acc += dbeta * db_dw; }\n");
                    }
                    sb_printf(sb, "        }\n");
                } else {
                    sb_printf(sb, "        float beta = tkm_sigmoidf(raw_b); float draw_b = dbeta * beta * (1.0f - beta);\n");
                }
                if (sp_decay) {
                    sb_printf(sb, "        float draw_a = 0.0f; { const float fval = %.9ef; (void)fval; float dg_dr = 0.0f;\n", sp_decay->default_fval);
                    emit_ssm_scalar_hook(sb, sp_decay, d_decay_da, "dg_dr", "=", "raw_a", "w_dec", "        ");
                    sb_printf(sb, "        draw_a = dgamma * dg_dr;\n");
                    if (decay_has_w && d_decay_dw) {
                        sb_printf(sb, "        { float dg_dw = 0.0f;\n");
                        emit_ssm_scalar_hook(sb, sp_decay, d_decay_dw, "dg_dw", "=", "raw_a", "w_dec", "        ");
                        sb_printf(sb, "        dw_dec_acc += dgamma * dg_dw; }\n");
                    }
                    sb_printf(sb, "        }\n");
                } else {
                    sb_printf(sb, "        float gamma = tkm_sigmoidf(raw_a); float draw_a = dgamma * gamma * (1.0f - gamma);\n");
                }
                sb_printf(sb,
                    "        dBA_h[row * (size_t)(2 * H) + (size_t)h]       = __float2half(draw_b);\n"
                    "        dBA_h[row * (size_t)(2 * H) + (size_t)(H + h)] = __float2half(draw_a);\n"
                    "        db_b_acc += draw_b; db_a_acc += draw_a;\n"
                    "    }\n"
                    "    __shared__ float s_b[8]; __shared__ float s_a[8]; __shared__ float s_wd[8]; __shared__ float s_wb[8];\n"
                    "    int lane = threadIdx.x & 31; int wid = threadIdx.x >> 5;\n"
                    "    for (int m = 16; m >= 1; m >>= 1) {\n"
                    "        db_b_acc   += __shfl_xor_sync(0xffffffffu, db_b_acc, m);\n"
                    "        db_a_acc   += __shfl_xor_sync(0xffffffffu, db_a_acc, m);\n"
                    "        dw_dec_acc += __shfl_xor_sync(0xffffffffu, dw_dec_acc, m);\n"
                    "        dw_bet_acc += __shfl_xor_sync(0xffffffffu, dw_bet_acc, m);\n"
                    "    }\n"
                    "    if (lane == 0) { s_b[wid] = db_b_acc; s_a[wid] = db_a_acc; s_wd[wid] = dw_dec_acc; s_wb[wid] = dw_bet_acc; }\n"
                    "    __syncthreads();\n"
                    "    if (threadIdx.x == 0) {\n"
                    "        float tb = 0.0f, ta = 0.0f, twd = 0.0f, twb = 0.0f;\n"
                    "        for (int w = 0; w < 8; w++) { tb += s_b[w]; ta += s_a[w]; twd += s_wd[w]; twb += s_wb[w]; }\n"
                    "        if (db_ba) { atomicAdd(&db_ba[h], tb); atomicAdd(&db_ba[H + h], ta); }\n"
                    "        if (hook_dw_decay) atomicAdd(&hook_dw_decay[h], twd);\n"
                    "        if (hook_dw_beta)  atomicAdd(&hook_dw_beta[h],  twb);\n"
                    "    }\n"
                    "}\n"
                    "#endif\n\n");
            }
        }

        free(d_decay_da); free(d_decay_dw); free(d_beta_db); free(d_beta_dw);
        free(dst_ds); free(dst_dk); free(dst_dv); free(dst_du); free(dst_dg); free(dst_db);
    }
}

char *tkm_codegen_cuda_string_ex(const TkmGraph *g, int include_backward) {
    StrBuf sb;
    sb_init(&sb);
    sb_printf(&sb, "// --- Auto-Generated by Tokamak (tkm) Table-Driven Codegen ---\n\n");
    for (int i = 0; i < g->num_groups; i++) {
        if (g->groups[i].dup_of_group >= 0) continue;
        emit_plasma_group(g, &g->groups[i], &sb, include_backward);
    }
    emit_jit_attention_hooks(g, &sb, include_backward);
    emit_jit_gdn_hooks(g, &sb, include_backward);
    if (sb.oom) {
        free(sb.buf);
        return NULL;
    }
    return sb.buf;
}

char *tkm_codegen_cuda_string(const TkmGraph *g) {
    return tkm_codegen_cuda_string_ex(g, 1);
}
