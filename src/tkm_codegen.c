// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/*
 * src/tkm_codegen.c -- 100% Table-Driven NVRTC Codegen
 *   Supports Sub-Warp, Multi-Warp & Multi-Chunk Block Reductions, Centered Variance,
 *   Per-Head QKNorm State, Register Micro-Replay (incl. Add/Mul/Drop), and Standalone RoPE/Mul.
 */
#include "tkm.h"
#include "tkm_formula.h"
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <ctype.h>

#define TKM_ROWS_PER_CTA 16

typedef struct {
    char  *buf;
    size_t len;
    size_t cap;
} StrBuf;

static void sb_init(StrBuf *sb) {
    sb->cap = 16384;
    sb->len = 0;
    sb->buf = (char*)malloc(sb->cap);
    sb->buf[0] = '\0';
}

static void sb_printf(StrBuf *sb, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    while (sb->len + (size_t)need + 1 > sb->cap) {
        sb->cap *= 2;
        sb->buf = (char*)realloc(sb->buf, sb->cap);
    }
    va_start(ap, fmt);
    vsnprintf(sb->buf + sb->len, (size_t)need + 1, fmt, ap);
    va_end(ap);
    sb->len += (size_t)need;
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
    sb_printf(sb, "                float inv_freq = __expf(-logf(%.9ff) * (2.0f * (float)%s) / %d.0f);\n",
              theta, lane_var, freq_hd);
    if (n->rope_scale > 1.0f) {
        sb_printf(sb,
                  "                float wavelen = 6.283185307179586f / inv_freq;\n"
                  "                float low_wavelen = %.9ff / %.9ff;\n"
                  "                float high_wavelen = %.9ff / %.9ff;\n"
                  "                if (wavelen > low_wavelen) inv_freq /= %.9ff;\n"
                  "                else if (wavelen >= high_wavelen) {\n"
                  "                    float smooth = (%.9ff / wavelen - %.9ff) / (%.9ff - %.9ff);\n"
                  "                    inv_freq *= 1.0f - smooth * (1.0f - 1.0f / %.9ff);\n"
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

static void emit_sig(StrBuf *sb, const TkmKernelSig *sig) {
    sb_printf(sb, "extern \"C\" __global__ __launch_bounds__(%d, 4)\nvoid %s(\n",
              sig->block_x, sig->func_name);
    for (int i = 0; i < sig->num_args; i++) {
        sb_printf(sb, "    %-30s %s%s\n",
                  sig->args[i].c_type, sig->args[i].c_name, (i + 1 < sig->num_args) ? "," : "");
    }
    sb_printf(sb, ") {\n");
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
    sb_printf(sb, "    const float cx = %.4ff, cy = %.4ff;\n", (W - 1) * 0.5f, (H - 1) * 0.5f);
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
        sb_printf(sb, "          const float fval = %.6ff, fval2 = %.6ff; (void)fval; (void)fval2;\n", n->fval, n->fval2);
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
                sb_printf(sb, "          const float fval = %.6ff, fval2 = %.6ff;\n", n->fval, n->fval2);
                sb_printf(sb, "          %s img_rng; rng_init(&img_rng, base_seed ^ %du, (uint32_t)img_id);\n", rng_s, n->id * 19937 + 1);
                sb_printf(sb, "          (void)fval; (void)fval2; (void)img_rng;\n");
                sb_printf(sb, "          %s\n", spec->fwd_cuda);
                sb_printf(sb, "          pix[0] = rgb.x; pix[1] = rgb.y; pix[2] = rgb.z;\n        }\n");
            } else {
                sb_printf(sb, "        for (int ch = 0; ch < 3; ch++) {\n");
                sb_printf(sb, "          float val = pix[ch];\n");
                sb_printf(sb, "          { // [Pixel Brick #%d: %s]\n", n->id, spec->dsl_name);
                sb_printf(sb, "            const float fval = %.6ff, fval2 = %.6ff;\n", n->fval, n->fval2);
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
            sb_printf(sb, "              const float fval = %.6ff, fval2 = %.6ff;\n", n->fval, n->fval2);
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
        sb_printf(sb, "            float istd = rsqrtf(sq * %.8ff + %.8ff);\n", 1.0f / (float)hd, eps_val);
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
            sb_printf(sb, "            m2 = (s_qkn_w[(threadIdx.x >> 5) & ~1] + s_qkn_w[(threadIdx.x >> 5) | 1]) * %.8ff;\n", 1.0f / (float)hd);
            sb_printf(sb, "            __syncthreads();\n");
        } else {
            sb_printf(sb, "            float m2 = subwarp_reduce_sum(dxh.x * xh.x + dxh.y * xh.y, %d) * %.8ff;\n", shfl_span, 1.0f / (float)hd);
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

static void emit_node_fwd_pointwise_or_subwarp(const TkmGraph *g, StrBuf *sb, const TkmNode *n, int slot, int pg_C, const char *var_name) {
    const TkmOpSpec *spec = tkm_find_spec_for_node(g, n);
    if (!spec) return;
    if (n->op != OP_ROPE && !(n->op == OP_MUL && n->in1 >= 0) && !spec->fwd_cuda && !spec->fwd_expr) return;
    uint32_t f = spec->res_flags;

    sb_printf(sb, "            { // [Op s%d: %s]\n", slot, spec->dsl_name);
    sb_printf(sb, "              float2 v = %s; const float fval = %.6ff; (void)fval;\n", var_name, n->fval);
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
        const char *wx = (f & RES_PARAM_WEIGHT) ? "w.x" : NULL;
        const char *wy = (f & RES_PARAM_WEIGHT) ? "w.y" : NULL;
        if (f & RES_PARAM_WEIGHT) {
            sb_printf(sb, "                float2 w = w_vec[tid];\n");
        }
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
    sb_printf(sb, "              float2 dy = %s, pre = %s; const float fval = %.6ff; (void)pre; (void)fval;\n", grad_var, pre_var, n->fval);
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
        if (f & RES_PARAM_WEIGHT) {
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
                      "              uint16_t m = save_mask_s%d[idx2]; float ikp = 1.0f / (1.0f - %.6ff);\n"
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

static void emit_cta_norm_plasma_group(const TkmGraph *g, const PlasmaGroup *pg, StrBuf *sb, int include_backward) {
    int rows = g->batch_size * pg->H * pg->W;
    int seq_len = pg->H * pg->W > 0 ? pg->H * pg->W : 1;
    int C = pg->C, C2 = C / 2;
    int k_vec = (C2 + 255) / 256;
    if (k_vec < 1) k_vec = 1;
    const char *idx_suf = (k_vec > 1) ? "[k]" : "";

    /* --- Forward Kernel (1 CTA = 1 Row, Full Cross-Warp & Cross-Chunk Reduction) --- */
    emit_sig(sb, &pg->fwd_sig);
    sb_printf(sb, "    __shared__ float s_red[8];\n");
    sb_printf(sb, "    const float inv_C = %.8ff;\n", 1.0f / (float)C);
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
        sb_printf(sb, "        float2 vl = active ? __half22float2(__ldg(&in_0[row * %d + tid])) : make_float2(0.f, 0.f);\n", C);
        sb_printf(sb, "        float2 vr = active ? __half22float2(__ldg(&in_0[row * %d + %d + tid])) : make_float2(0.f, 0.f);\n", C, C2);
        for (int i = 0; i < mul_n->left_len; i++)  emit_node_fwd_pointwise_or_subwarp(g, sb, &g->nodes[mul_n->left_nodes[i]],  100 + i, C, "vl");
        for (int i = 0; i < mul_n->right_len; i++) emit_node_fwd_pointwise_or_subwarp(g, sb, &g->nodes[mul_n->right_nodes[i]], 200 + i, C, "vr");
        sb_printf(sb, "        cur_v%s = make_float2(vl.x * vr.x, vl.y * vr.y);\n", idx_suf);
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
                              "        float istd = rsqrtf(sq * inv_C + %.8ff);\n"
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
                              "        float istd = rsqrtf(vr + %.8ff);\n"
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
    emit_sig(sb, &pg->bwd_sig);
    sb_printf(sb, "    __shared__ float s_red[8];\n");
    sb_printf(sb, "    const float inv_C = %.8ff; (void)replay_in_0;\n", 1.0f / (float)C);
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
        sb_printf(sb, "                vl_end%s = vl; vr_end%s = vr;\n"
                      "                vp_0%s = make_float2(vl.x * vr.x, vl.y * vr.y);\n            }\n",
                  idx_suf, idx_suf, idx_suf);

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
        sb_printf(sb, "                float2 dvl = make_float2(cur_dy%s.x * vr_end%s.x, cur_dy%s.y * vr_end%s.y);\n"
                      "                float2 dvr = make_float2(cur_dy%s.x * vl_end%s.x, cur_dy%s.y * vl_end%s.y);\n",
                  idx_suf, idx_suf, idx_suf, idx_suf, idx_suf, idx_suf, idx_suf, idx_suf);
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
    sb_printf(sb, "    const float inv_C = %.8ff; (void)inv_C;\n", 1.0f / (float)C);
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
            sb_printf(sb, "            float2 vl = active ? __half22float2(__ldg(&in_0[row * %d + tid])) : make_float2(0.f, 0.f);\n", C);
            sb_printf(sb, "            float2 vr = active ? __half22float2(__ldg(&in_0[row * %d + %d + tid])) : make_float2(0.f, 0.f);\n", C, C2);
            for (int i = 0; i < mul_n->left_len; i++)  emit_node_fwd_pointwise_or_subwarp(g, sb, &g->nodes[mul_n->left_nodes[i]],  100 + i, C, "vl");
            for (int i = 0; i < mul_n->right_len; i++) emit_node_fwd_pointwise_or_subwarp(g, sb, &g->nodes[mul_n->right_nodes[i]], 200 + i, C, "vr");
            sb_printf(sb, "            float2 cur_v = make_float2(vl.x * vr.x, vl.y * vr.y);\n");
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
    sb_printf(sb, "    const float inv_C = %.8ff; (void)inv_C; (void)replay_in_0;\n", 1.0f / (float)C);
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
        sb_printf(sb, "            float2 vp_0 = make_float2(vl_%d.x * vr_%d.x, vl_%d.y * vr_%d.y); (void)vp_0;\n",
                  mul_n->left_len, mul_n->right_len, mul_n->left_len, mul_n->right_len);
        for (int i = 1; i < pg->count; i++) {
            sb_printf(sb, "            float2 vp_%d = vp_%d; (void)vp_%d;\n", i, i - 1, i);
            char vn[16]; snprintf(vn, sizeof(vn), "vp_%d", i);
            emit_replay_step(g, sb, &g->nodes[pg->node_ids[i]], i, C, vn);
        }
        for (int i = pg->count - 1; i >= 1; i--) {
            char pv[16]; snprintf(pv, sizeof(pv), "vp_%d", i - 1);
            emit_node_bwd_pointwise_or_subwarp(g, sb, &g->nodes[pg->node_ids[i]], i, C, "cur_dy", pv, "");
        }
        sb_printf(sb, "            float2 dvl = make_float2(cur_dy.x * vr_%d.x, cur_dy.y * vr_%d.y);\n", mul_n->right_len, mul_n->right_len);
        sb_printf(sb, "            float2 dvr = make_float2(cur_dy.x * vl_%d.x, cur_dy.y * vl_%d.y);\n", mul_n->left_len, mul_n->left_len);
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

char *tkm_codegen_cuda_string_ex(const TkmGraph *g, int include_backward) {
    StrBuf sb;
    sb_init(&sb);
    sb_printf(&sb, "// --- Auto-Generated by Tokamak (tkm) Table-Driven Codegen ---\n\n");
    for (int i = 0; i < g->num_groups; i++) {
        if (g->groups[i].dup_of_group >= 0) continue;
        emit_plasma_group(g, &g->groups[i], &sb, include_backward);
    }
    return sb.buf;
}

char *tkm_codegen_cuda_string(const TkmGraph *g) {
    return tkm_codegen_cuda_string_ex(g, 1);
}
