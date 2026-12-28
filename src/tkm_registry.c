// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/*
 * src/tkm_registry.c -- Complete Contributor Operator & Fusion Rule Registry
 *   Operator Specs + 4 Structural/Algebraic Peephole Fusion Rules
 */
#include "tkm.h"
#include "tkm_formula.h"
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <ctype.h>


const char *tkm_rng_name(TkmRngType r) {
    switch (r) {
        case RNG_XORSHIFT32:      return "xorshift32";
        case RNG_WANG_XORSHIFT32: return "wang_xorshift32";
        case RNG_PCG32:           return "pcg32";
        case RNG_PHILOX:          return "philox";
        default:                  return "wang_xorshift32";
    }
}

const char *tkm_rng_struct_name(TkmRngType r) {
    switch (r) {
        case RNG_XORSHIFT32:      return "RngXorshift32";
        case RNG_WANG_XORSHIFT32: return "RngWangXorshift32";
        case RNG_PCG32:           return "RngPcg32";
        case RNG_PHILOX:          return "RngPhilox";
        default:                  return "RngWangXorshift32";
    }
}

TkmRngType tkm_parse_rng_name(const char *s) {
    if (!strcmp(s, "xorshift32") || !strcmp(s, "xorshift")) return RNG_XORSHIFT32;
    if (!strcmp(s, "wang_xorshift32") || !strcmp(s, "wang")) return RNG_WANG_XORSHIFT32;
    if (!strcmp(s, "pcg32") || !strcmp(s, "pcg"))           return RNG_PCG32;
    if (!strcmp(s, "philox") || !strcmp(s, "philox4x32"))   return RNG_PHILOX;
    return RNG_WANG_XORSHIFT32;
}

static const TkmOpSpec TKM_OP_REGISTRY[] = {
    /* --- Graph Boundary Meta Nodes --- */
    { OP_NONE,          "None",       CAT_META,    RES_NONE, 0.0f,  NULL, NULL },
    { OP_INPUT,         "Input",      CAT_META,    RES_NONE, 0.0f,  NULL, NULL },

    /* --- Anchors & Spatial --- */
    { OP_CONV,            "Conv",          CAT_ANCHOR,  RES_NONE, 0.0f,     NULL, NULL },
    { OP_CONV1D,          "Conv1D",        CAT_ANCHOR,  RES_NONE, 0.0f,     NULL, NULL },
    { OP_FC,              "FC",            CAT_ANCHOR,  RES_NONE, 0.0f,     NULL, NULL },
    { OP_EMBEDDING,       "Embedding",     CAT_ANCHOR,  RES_NONE, 0.0f,     NULL, NULL },
    { OP_POS_EMBED_2D,    "PosEmbed2D",    CAT_ANCHOR,  RES_NONE, 0.0f,     NULL, NULL },
    { OP_TIME_EMBED,      "TimeEmbed",     CAT_ANCHOR,  RES_NONE, 10000.0f, NULL, NULL },
    { OP_FC_TWIN_FUSED,   "FC_Twin2x",     CAT_ANCHOR,  RES_NONE, 0.0f,     NULL, NULL },
    { OP_FC_QKV_FUSED,    "FC_QKV3x",      CAT_ANCHOR,  RES_NONE, 0.0f,     NULL, NULL },
    { OP_GQA_ATTN,        "GQA",           CAT_ANCHOR,  RES_NONE, 0.0f,     NULL, NULL, NULL, NULL, NULL, "Ainslie et al. (EMNLP 2023, arXiv:2305.13245); Dao et al. (FlashAttention-2, ICLR 2024)" },
    { OP_CROSS_ATTN,      "CrossGQA",      CAT_ANCHOR,  RES_NONE, 0.0f,     NULL, NULL, NULL, NULL, NULL, "Vaswani et al. (NeurIPS 2017, arXiv:1706.03762); Ainslie et al. (2023)" },
    { OP_MOE_FFN,         "MoE",           CAT_ANCHOR,  RES_NONE, 0.0f,     NULL, NULL, NULL, NULL, NULL, "Shazeer et al. (ICLR 2017, arXiv:1701.06538); Jiang et al. (Mixtral, arXiv:2401.04088)" },
    { OP_GATED_DELTANET,  "GatedDeltaNet", CAT_ANCHOR,  RES_NONE, 0.0f,     NULL, NULL, NULL, NULL, NULL, "Yang et al. (ICLR 2025, arXiv:2412.06464)" },
    { OP_GROUPNORM,       "GroupNorm",     CAT_ANCHOR,  RES_PARAM_WEIGHT | RES_PARAM_BETA, 1e-5f, NULL, NULL, NULL, NULL, NULL, "Wu & He (ECCV 2018, arXiv:1803.08494)" },
    { OP_ADALN,           "AdaLN",         CAT_ANCHOR,  RES_NONE, 1e-6f,    NULL, NULL, NULL, NULL, NULL, "Peebles & Xie (ICCV 2023, DiT, arXiv:2212.09748)" },
    { OP_MIXPOOL,         "MixPool",       CAT_SPATIAL, RES_NONE, 0.85f,    NULL, NULL },
    { OP_AVGPOOL,         "AvgPool",       CAT_SPATIAL, RES_NONE, 0.0f,     NULL, NULL },
    { OP_FLATTEN,         "Flatten",       CAT_SPATIAL, RES_NONE, 0.0f,     NULL, NULL },
    { OP_PIXEL_SHUFFLE,   "PixelShuffle",  CAT_SPATIAL, RES_NONE, 0.0f,     NULL, NULL },
    { OP_PIXEL_UNSHUFFLE, "Unpatchify",    CAT_SPATIAL, RES_NONE, 0.0f,     NULL, NULL },
    { OP_UPSAMPLE2D,      "Upsample2D",    CAT_SPATIAL, RES_NONE, 0.0f,     NULL, NULL },
    { OP_CONCAT,          "Concat",        CAT_SPATIAL, RES_NONE, 0.0f,     NULL, NULL },

    /* --- Resolution-Independent 2D Coordinate & Pixel Bricks (CAT_COORD, 0 Shared Memory!) --- */
    { OP_BORDER_REFLECT, "BorderReflect", CAT_COORD, RES_NONE, 0.0f, NULL, NULL },
    {
        OP_RAND_SHIFT, "RandShift", CAT_COORD, RES_RNG_SEED, 2.0f,
        "int span = 2 * (int)fval + 1;\n"
        "float dx = (float)((int)(rng_u32(&img_rng) % span) - (int)fval);\n"
        "float dy = (float)((int)(rng_u32(&img_rng) % span) - (int)fval);\n"
        "fx -= dx; fy -= dy;",
        NULL
    },
    {
        OP_RAND_ROTATE, "RandRotate", CAT_COORD, RES_RNG_SEED, 10.0f,
        "float ang = (rng_u32(&img_rng) & 1u) ? ((rng_uniform(&img_rng) * 2.0f - 1.0f) * (fval * 0.01745329f)) : 0.0f;\n"
        "float sinA, cosA; __sincosf(ang, &sinA, &cosA);\n"
        "float rx = fx - cx, ry = fy - cy;\n"
        "fx =  cosA * rx + sinA * ry + cx;\n"
        "fy = -sinA * rx + cosA * ry + cy;",
        NULL
    },
    {
        OP_RAND_SCALE, "RandScale", CAT_COORD, RES_RNG_SEED, 0.10f,
        "float sc = (rng_u32(&img_rng) & 1u) ? (1.0f / (1.0f + (rng_uniform(&img_rng) * 2.0f - 1.0f) * fval)) : 1.0f;\n"
        "fx = (fx - cx) * sc + cx;\n"
        "fy = (fy - cy) * sc + cy;",
        NULL
    },
    {
        OP_RAND_FLIPX, "RandFlipX", CAT_COORD, RES_RNG_SEED, 0.5f,
        "if (rng_uniform(&img_rng) < fval) fx = (2.0f * cx) - fx;",
        NULL
    },
    {
        OP_RAND_FLIPY, "RandFlipY", CAT_COORD, RES_RNG_SEED, 0.5f,
        "if (rng_uniform(&img_rng) < fval) fy = (2.0f * cy) - fy;",
        NULL
    },
    {
        OP_RAND_ELASTIC, "RandElastic", CAT_COORD, RES_RNG_SEED, 1.6f,
        "if (rng_u32(&img_rng) & 1u) {\n"
        "    float freq1 = 3.14159265f / fmaxf(fval2 * 2.0f, 1.0f);\n"
        "    float freq2 = freq1 * 1.73205f;\n"
        "    float p0 = rng_uniform(&img_rng) * 6.283185f, p1 = rng_uniform(&img_rng) * 6.283185f;\n"
        "    float p2 = rng_uniform(&img_rng) * 6.283185f, p3 = rng_uniform(&img_rng) * 6.283185f;\n"
        "    float p4 = rng_uniform(&img_rng) * 6.283185f, p5 = rng_uniform(&img_rng) * 6.283185f;\n"
        "    float ex = 0.7f * __sinf(fx * freq1 + p0) * __cosf(fy * freq1 + p1) + 0.3f * __sinf(fx * freq2 + p4);\n"
        "    float ey = 0.7f * __cosf(fx * freq1 + p2) * __sinf(fy * freq1 + p3) + 0.3f * __cosf(fy * freq2 + p5);\n"
        "    fx += fval * ex; fy += fval * ey;\n"
        "}",
        NULL
    },
    {
        OP_RAND_NOISE, "RandNoise", CAT_COORD, RES_RNG_SEED | RES_AUG_PIXEL, 0.03f,
        "if (rng_u32(&img_rng) & 1u) {\n"
        "    float2 n2 = rng_normal2(&pix_rng);\n"
        "    val = fminf(fmaxf(fmaf(n2.x, fval, val), 0.0f), 1.0f);\n"
        "}",
        NULL
    },
    {
        OP_RAND_CUTOUT, "RandCutout", CAT_COORD, RES_RNG_SEED | RES_AUG_PIXEL, 4.0f,
        "int box_r = (int)(fval * 0.5f);\n"
        "int cut_x = (int)(rng_u32(&img_rng) % W), cut_y = (int)(rng_u32(&img_rng) % H);\n"
        "if (abs(px - cut_x) <= box_r && abs(py - cut_y) <= box_r) val = 0.0f;",
        NULL
    },
    {
        OP_RAND_BRIGHTNESS, "RandBrightness", CAT_COORD, RES_RNG_SEED | RES_AUG_PIXEL, 0.15f,
        "float db = (rng_uniform(&img_rng) * 2.0f - 1.0f) * fval;\n"
        "val = fminf(fmaxf(val + db, 0.0f), 1.0f);",
        NULL
    },
    {
        OP_RAND_CONTRAST, "RandContrast", CAT_COORD, RES_RNG_SEED | RES_AUG_PIXEL, 0.20f,
        "float cf = 1.0f + (rng_uniform(&img_rng) * 2.0f - 1.0f) * fval;\n"
        "val = fminf(fmaxf((val - 0.5f) * cf + 0.5f, 0.0f), 1.0f);",
        NULL
    },
    {
        OP_RAND_SATURATION, "RandSaturation", CAT_COORD, RES_RNG_SEED | RES_AUG_COLOR, 0.30f,
        "float sf = 1.0f + (rng_uniform(&img_rng) * 2.0f - 1.0f) * fval;\n"
        "float luma = 0.299f * rgb.x + 0.587f * rgb.y + 0.114f * rgb.z;\n"
        "rgb.x = fminf(fmaxf(luma + (rgb.x - luma) * sf, 0.0f), 1.0f);\n"
        "rgb.y = fminf(fmaxf(luma + (rgb.y - luma) * sf, 0.0f), 1.0f);\n"
        "rgb.z = fminf(fmaxf(luma + (rgb.z - luma) * sf, 0.0f), 1.0f);",
        NULL
    },
    {
        OP_RAND_HUE, "RandHue", CAT_COORD, RES_RNG_SEED | RES_AUG_COLOR, 0.08f,
        "float ang = (rng_uniform(&img_rng) * 2.0f - 1.0f) * (fval * 6.2831853f);\n"
        "float s, c; __sincosf(ang, &s, &c);\n"
        "float m = (rgb.x + rgb.y + rgb.z) * 0.33333334f * (1.0f - c);\n"
        "float k = s * 0.57735027f;\n"
        "float nr = rgb.x * c + (rgb.z - rgb.y) * k + m;\n"
        "float ng = rgb.y * c + (rgb.x - rgb.z) * k + m;\n"
        "float nb = rgb.z * c + (rgb.y - rgb.x) * k + m;\n"
        "rgb = make_float3(fminf(fmaxf(nr, 0.0f), 1.0f), fminf(fmaxf(ng, 0.0f), 1.0f), fminf(fmaxf(nb, 0.0f), 1.0f));",
        NULL
    },
    {
        OP_RAND_GRAYSCALE, "RandGrayscale", CAT_COORD, RES_RNG_SEED | RES_AUG_COLOR, 0.10f,
        "if (rng_uniform(&img_rng) < fval) {\n"
        "    float luma = 0.299f * rgb.x + 0.587f * rgb.y + 0.114f * rgb.z;\n"
        "    rgb = make_float3(luma, luma, luma);\n"
        "}",
        NULL
    },
    {
        OP_RAND_CHANNEL_SCALE, "RandChannelScale", CAT_COORD, RES_RNG_SEED | RES_AUG_COLOR, 0.15f,
        "float sr = 1.0f + (rng_uniform(&img_rng) * 2.0f - 1.0f) * fval;\n"
        "float sg = 1.0f + (rng_uniform(&img_rng) * 2.0f - 1.0f) * fval;\n"
        "float sb = 1.0f + (rng_uniform(&img_rng) * 2.0f - 1.0f) * fval;\n"
        "rgb = make_float3(fminf(fmaxf(rgb.x * sr, 0.0f), 1.0f), fminf(fmaxf(rgb.y * sg, 0.0f), 1.0f), fminf(fmaxf(rgb.z * sb, 0.0f), 1.0f));",
        NULL
    },
    {
        OP_RAND_SOLARIZE, "RandSolarize", CAT_COORD, RES_RNG_SEED | RES_AUG_PIXEL, 0.50f,
        "if ((rng_u32(&img_rng) & 1u) && val > fval) val = 1.0f - val;",
        NULL
    },
    {
        OP_RAND_ERASING, "RandErasing", CAT_COORD, RES_RNG_SEED | RES_AUG_PIXEL, 8.0f,
        "int erase_r = (int)(fval * 0.5f);\n"
        "int erase_x = (int)(rng_u32(&img_rng) % W), erase_y = (int)(rng_u32(&img_rng) % H);\n"
        "if ((rng_u32(&img_rng) & 1u) && abs(px - erase_x) <= erase_r && abs(py - erase_y) <= erase_r) val = rng_uniform(&pix_rng);",
        NULL
    },

    /* --- Normalization Barriers --- */
    {
        OP_BN, "BN", CAT_NORM,
        RES_PARAM_WEIGHT | RES_PARAM_BETA | RES_SAVE_ISTD | RES_SAVE_XHAT, 1e-2f,
        "float m = row_reduce_sum(v.x + v.y) * inv_C;\n"
        "float vr = fmaxf(0.f, row_reduce_sum(v.x*v.x + v.y*v.y) * inv_C - m * m);\n"
        "float istd = rsqrtf(vr + fval);\n"
        "if (tid == 0) save_istd[row] = istd;\n"
        "float2 xh = make_float2((v.x - m) * istd, (v.y - m) * istd);\n"
        "save_xhat[idx2] = __float22half2_rn(xh);\n"
        "float2 gm = w_vec[tid], bt = beta_vec[tid];\n"
        "v = make_float2(fmaf(gm.x, xh.x, bt.x), fmaf(gm.y, xh.y, bt.y));",
        "float2 xh = __half22float2(__ldg(&save_xhat[idx2]));\n"
        "float2 gm = w_vec[tid];\n"
        "acc_dw.x += dy.x * xh.x; acc_dw.y += dy.y * xh.y;\n"
        "acc_dbeta.x += dy.x;     acc_dbeta.y += dy.y;\n"
        "float2 dxh = make_float2(dy.x * gm.x, dy.y * gm.y);\n"
        "float m1 = row_reduce_sum(dxh.x + dxh.y) * inv_C;\n"
        "float m2 = row_reduce_sum(dxh.x*xh.x + dxh.y*xh.y) * inv_C;\n"
        "float istd = save_istd[row];\n"
        "dy = make_float2(istd * (dxh.x - m1 - xh.x * m2), istd * (dxh.y - m1 - xh.y * m2));"
    },
    {
        OP_LN, "LN", CAT_NORM,
        RES_PARAM_WEIGHT | RES_PARAM_BETA | RES_SAVE_ISTD | RES_SAVE_XHAT, 1e-5f,
        "float m = row_reduce_sum(v.x + v.y) * inv_C;\n"
        "float vr = fmaxf(0.f, row_reduce_sum(v.x*v.x + v.y*v.y) * inv_C - m * m);\n"
        "float istd = rsqrtf(vr + fval);\n"
        "if (tid == 0) save_istd[row] = istd;\n"
        "float2 xh = make_float2((v.x - m) * istd, (v.y - m) * istd);\n"
        "save_xhat[idx2] = __float22half2_rn(xh);\n"
        "float2 gm = w_vec[tid], bt = beta_vec[tid];\n"
        "v = make_float2(fmaf(gm.x, xh.x, bt.x), fmaf(gm.y, xh.y, bt.y));",
        "float2 xh = __half22float2(__ldg(&save_xhat[idx2]));\n"
        "float2 gm = w_vec[tid];\n"
        "acc_dw.x += dy.x * xh.x; acc_dw.y += dy.y * xh.y;\n"
        "acc_dbeta.x += dy.x;     acc_dbeta.y += dy.y;\n"
        "float2 dxh = make_float2(dy.x * gm.x, dy.y * gm.y);\n"
        "float m1 = row_reduce_sum(dxh.x + dxh.y) * inv_C;\n"
        "float m2 = row_reduce_sum(dxh.x*xh.x + dxh.y*xh.y) * inv_C;\n"
        "float istd = save_istd[row];\n"
        "dy = make_float2(istd * (dxh.x - m1 - xh.x * m2), istd * (dxh.y - m1 - xh.y * m2));"
    },
    {
        OP_RMSNORM, "RMSNorm", CAT_NORM,
        RES_PARAM_WEIGHT | RES_SAVE_ISTD | RES_SAVE_XHAT, 1e-5f,
        "float sq = row_reduce_sum(v.x * v.x + v.y * v.y);\n"
        "float istd = rsqrtf(sq * inv_C + fval);\n"
        "if (tid == 0) save_istd[row] = istd;\n"
        "float2 xh = make_float2(v.x * istd, v.y * istd);\n"
        "save_xhat[idx2] = __float22half2_rn(xh);\n"
        "float2 gm = w_vec[tid];\n"
        "v = make_float2(xh.x * gm.x, xh.y * gm.y);",
        "float2 xh = __half22float2(__ldg(&save_xhat[idx2]));\n"
        "float2 gm = w_vec[tid];\n"
        "acc_dw.x += dy.x * xh.x; acc_dw.y += dy.y * xh.y;\n"
        "float2 dxh = make_float2(dy.x * gm.x, dy.y * gm.y);\n"
        "float m2 = row_reduce_sum(dxh.x * xh.x + dxh.y * xh.y) * inv_C;\n"
        "float istd = save_istd[row];\n"
        "dy = make_float2(istd * (dxh.x - xh.x * m2), istd * (dxh.y - xh.y * m2));"
    },
    {
        OP_L2NORM, "L2Norm", CAT_NORM,
        RES_SAVE_ISTD | RES_SAVE_XHAT, 1e-5f,
        "float sq = row_reduce_sum(v.x * v.x + v.y * v.y);\n"
        "float istd = rsqrtf(sq * inv_C + fval);\n"
        "if (tid == 0) save_istd[row] = istd;\n"
        "float2 xh = make_float2(v.x * istd, v.y * istd);\n"
        "save_xhat[idx2] = __float22half2_rn(xh);\n"
        "v = xh;",
        "float2 xh = __half22float2(__ldg(&save_xhat[idx2]));\n"
        "float m2 = row_reduce_sum(dy.x * xh.x + dy.y * xh.y) * inv_C;\n"
        "float istd = save_istd[row];\n"
        "dy = make_float2(istd * (dy.x - xh.x * m2), istd * (dy.y - xh.y * m2));"
    },
    {
        OP_QKNORM, "QKNorm", CAT_FLUID,
        RES_PARAM_BIAS | RES_PARAM_WEIGHT | RES_SAVE_ISTD | RES_SAVE_XHAT, 1e-5f,
        NULL, NULL
    },

    /* --- Fluid Pointwise & Learnable/Stateful Operators --- */
    {
        OP_BIAS, "Bias", CAT_FLUID, RES_PARAM_BIAS, 0.0f,
        "float2 b = b_vec[tid]; v.x += b.x; v.y += b.y;",
        "acc_db.x += dy.x; acc_db.y += dy.y;"
    },
    {
        OP_SILU, "SiLU", CAT_FLUID, RES_NONE, 0.0f,
        "v.x = v.x / (1.0f + __expf(-v.x)); v.y = v.y / (1.0f + __expf(-v.y));",
        "float sx = 1.0f / (1.0f + __expf(-pre.x)), sy = 1.0f / (1.0f + __expf(-pre.y));\n"
        "dy.x *= sx * (1.0f + pre.x * (1.0f - sx));\n"
        "dy.y *= sy * (1.0f + pre.y * (1.0f - sy));"
    },
    {
        OP_RELU, "ReLU", CAT_FLUID, RES_NONE, 0.0f,
        "v.x = fmaxf(v.x, 0.0f); v.y = fmaxf(v.y, 0.0f);",
        "dy.x *= (pre.x > 0.0f ? 1.0f : 0.0f); dy.y *= (pre.y > 0.0f ? 1.0f : 0.0f);"
    },
    {
        OP_RELU2, "ReLU2", CAT_FLUID, RES_NONE, 0.0f,
        "float rx = fmaxf(v.x, 0.0f), ry = fmaxf(v.y, 0.0f); v = make_float2(rx*rx, ry*ry);",
        "dy.x *= (pre.x > 0.0f ? 2.0f * pre.x : 0.0f); dy.y *= (pre.y > 0.0f ? 2.0f * pre.y : 0.0f);"
    },
    {
        OP_LEAKY_RELU, "LeakyReLU", CAT_FLUID, RES_NONE, 0.01f,
        "v.x = (v.x > 0.0f) ? v.x : (v.x * fval);\n"
        "v.y = (v.y > 0.0f) ? v.y : (v.y * fval);",
        "dy.x *= (pre.x > 0.0f ? 1.0f : fval);\n"
        "dy.y *= (pre.y > 0.0f ? 1.0f : fval);"
    },
    {
        OP_ELU, "ELU", CAT_FLUID, RES_NONE, 1.0f,
        "v.x = (v.x > 0.0f) ? v.x : (fval * (__expf(v.x) - 1.0f));\n"
        "v.y = (v.y > 0.0f) ? v.y : (fval * (__expf(v.y) - 1.0f));",
        "dy.x *= (pre.x > 0.0f ? 1.0f : (fval * __expf(pre.x)));\n"
        "dy.y *= (pre.y > 0.0f ? 1.0f : (fval * __expf(pre.y)));"
    },
    {
        OP_GELU, "GELU", CAT_FLUID, RES_NONE, 0.0f,
        "v.x = 0.5f * v.x * (1.0f + tanhf(0.79788456f * (v.x + 0.044715f * v.x * v.x * v.x)));\n"
        "v.y = 0.5f * v.y * (1.0f + tanhf(0.79788456f * (v.y + 0.044715f * v.y * v.y * v.y)));",
        "float kx = 0.79788456f * (pre.x + 0.044715f * pre.x * pre.x * pre.x), tx = tanhf(kx);\n"
        "float ky = 0.79788456f * (pre.y + 0.044715f * pre.y * pre.y * pre.y), ty = tanhf(ky);\n"
        "dy.x *= 0.5f * (1.0f + tx) + 0.5f * pre.x * (1.0f - tx * tx) * 0.79788456f * (1.0f + 0.134145f * pre.x * pre.x);\n"
        "dy.y *= 0.5f * (1.0f + ty) + 0.5f * pre.y * (1.0f - ty * ty) * 0.79788456f * (1.0f + 0.134145f * pre.y * pre.y);"
    },
    {
        OP_MISH, "Mish", CAT_FLUID, RES_NONE, 0.0f,
        "float spx = (v.x > 20.f) ? v.x : __logf(1.f + __expf(v.x));\n"
        "float spy = (v.y > 20.f) ? v.y : __logf(1.f + __expf(v.y));\n"
        "v.x = v.x * tanhf(spx); v.y = v.y * tanhf(spy);",
        "float spx = (pre.x > 20.f) ? pre.x : __logf(1.f + __expf(pre.x)), tx = tanhf(spx), sigx = 1.f / (1.f + __expf(-pre.x));\n"
        "float spy = (pre.y > 20.f) ? pre.y : __logf(1.f + __expf(pre.y)), ty = tanhf(spy), sigy = 1.f / (1.f + __expf(-pre.y));\n"
        "dy.x *= tx + pre.x * (1.f - tx * tx) * sigx;\n"
        "dy.y *= ty + pre.y * (1.f - ty * ty) * sigy;"
    },
    {
        OP_HARDSWISH, "HardSwish", CAT_FLUID, RES_NONE, 0.0f,
        "v.x = v.x * fminf(fmaxf(v.x + 3.0f, 0.0f), 6.0f) * 0.16666667f;\n"
        "v.y = v.y * fminf(fmaxf(v.y + 3.0f, 0.0f), 6.0f) * 0.16666667f;",
        "dy.x *= (pre.x <= -3.0f) ? 0.0f : ((pre.x >= 3.0f) ? 1.0f : ((2.0f * pre.x + 3.0f) * 0.16666667f));\n"
        "dy.y *= (pre.y <= -3.0f) ? 0.0f : ((pre.y >= 3.0f) ? 1.0f : ((2.0f * pre.y + 3.0f) * 0.16666667f));"
    },
    {
        OP_HARDSIGMOID, "HardSigmoid", CAT_FLUID, RES_NONE, 0.0f,
        "v.x = fminf(fmaxf((v.x + 3.0f) * 0.16666667f, 0.0f), 1.0f);\n"
        "v.y = fminf(fmaxf((v.y + 3.0f) * 0.16666667f, 0.0f), 1.0f);",
        "dy.x *= (pre.x > -3.0f && pre.x < 3.0f) ? 0.16666667f : 0.0f;\n"
        "dy.y *= (pre.y > -3.0f && pre.y < 3.0f) ? 0.16666667f : 0.0f;"
    },
    {
        OP_TANH, "Tanh", CAT_FLUID, RES_NONE, 0.0f,
        "v.x = tanhf(v.x); v.y = tanhf(v.y);",
        "float tx = tanhf(pre.x), ty = tanhf(pre.y);\n"
        "dy.x *= (1.0f - tx * tx); dy.y *= (1.0f - ty * ty);"
    },
    {
        OP_SIGMOID, "Sigmoid", CAT_FLUID, RES_NONE, 0.0f,
        "v.x = 1.0f / (1.0f + __expf(-v.x)); v.y = 1.0f / (1.0f + __expf(-v.y));",
        "float sx = 1.0f / (1.0f + __expf(-pre.x)), sy = 1.0f / (1.0f + __expf(-pre.y));\n"
        "dy.x *= sx * (1.0f - sx); dy.y *= sy * (1.0f - sy);"
    },
    {
        OP_SWISH_BETA, "SwishBeta", CAT_FLUID, RES_NONE, 1.5f,
        "float sx = 1.0f / (1.0f + __expf(-fval * v.x)), sy = 1.0f / (1.0f + __expf(-fval * v.y));\n"
        "v = make_float2(v.x * sx, v.y * sy);",
        "float sx = 1.0f / (1.0f + __expf(-fval * pre.x)), sy = 1.0f / (1.0f + __expf(-fval * pre.y));\n"
        "dy.x *= sx * (1.0f + fval * pre.x * (1.0f - sx));\n"
        "dy.y *= sy * (1.0f + fval * pre.y * (1.0f - sy));"
    },
    {
        OP_SIN, "Sin", CAT_FLUID, RES_NONE, 1.0f,
        "v.x = __sinf(fval * v.x); v.y = __sinf(fval * v.y);",
        "dy.x *= fval * __cosf(fval * pre.x); dy.y *= fval * __cosf(fval * pre.y);",
        NULL, NULL, NULL, "Sitzmann et al. (NeurIPS 2020, SIREN, arXiv:2006.09661)"
    },
    {
        OP_COSGATE, "CosGate", CAT_FLUID, RES_NONE, 0.0f,
        "v.x = v.x * __cosf(v.x); v.y = v.y * __cosf(v.y);",
        "float sx, cx, sy, cy; __sincosf(pre.x, &sx, &cx); __sincosf(pre.y, &sy, &cy);\n"
        "dy.x *= (cx - pre.x * sx); dy.y *= (cy - pre.y * sy);",
        NULL, NULL, NULL, "Noel et al. (2021, Growing Cosine Unit, arXiv:2108.12943)"
    },
    {
        OP_SOFTCAP, "SoftCap", CAT_FLUID, RES_NONE, 30.0f,
        "v.x = fval * tanhf(v.x / fval); v.y = fval * tanhf(v.y / fval);",
        "float tx = tanhf(pre.x / fval), ty = tanhf(pre.y / fval);\n"
        "dy.x *= (1.0f - tx * tx); dy.y *= (1.0f - ty * ty);",
        NULL, NULL, NULL, "Gemma Team (Google DeepMind, 2024, Gemma 2, arXiv:2408.00118)"
    },
    {
        OP_CLAMP, "Clamp", CAT_FLUID, RES_NONE, 6.0f,
        "v.x = fminf(fmaxf(v.x, -fval), fval); v.y = fminf(fmaxf(v.y, -fval), fval);",
        "dy.x *= (pre.x > -fval && pre.x < fval) ? 1.0f : 0.0f;\n"
        "dy.y *= (pre.y > -fval && pre.y < fval) ? 1.0f : 0.0f;"
    },
    {
        OP_SCALE, "Scale", CAT_FLUID, RES_NONE, 1.0f,
        "v.x *= fval; v.y *= fval;",
        "dy.x *= fval; dy.y *= fval;"
    },
    {
        OP_LAYERSCALE, "LayerScale", CAT_FLUID, RES_PARAM_WEIGHT, 1e-4f,
        "float2 w = w_vec[tid]; v.x *= w.x; v.y *= w.y;",
        "float2 w = w_vec[tid];\n"
        "acc_dw.x += dy.x * pre.x; acc_dw.y += dy.y * pre.y;\n"
        "dy.x *= w.x; dy.y *= w.y;",
        NULL, NULL, NULL, "Touvron et al. (ICCV 2021, CaiT, arXiv:2103.17239)"
    },
    {
        OP_DYT, "DyT", CAT_FLUID, RES_PARAM_WEIGHT, 0.5f,
        "float2 w = w_vec[tid];\n"
        "v.x = tanhf(fval * v.x) * w.x; v.y = tanhf(fval * v.y) * w.y;",
        "float2 w = w_vec[tid];\n"
        "float tx = tanhf(fval * pre.x), ty = tanhf(fval * pre.y);\n"
        "acc_dw.x += dy.x * tx; acc_dw.y += dy.y * ty;\n"
        "dy.x *= w.x * fval * (1.0f - tx * tx);\n"
        "dy.y *= w.y * fval * (1.0f - ty * ty);",
        NULL, NULL, NULL, "Zhu et al. (CVPR 2025, Dynamic Tanh, arXiv:2503.10622)"
    },
    {
        OP_PRELU, "PReLU", CAT_FLUID, RES_PARAM_WEIGHT, 0.25f,
        "float2 w = w_vec[tid];\n"
        "v.x = (v.x > 0.0f) ? v.x : (v.x * w.x * fval);\n"
        "v.y = (v.y > 0.0f) ? v.y : (v.y * w.y * fval);",
        "float2 w = w_vec[tid];\n"
        "if (pre.x <= 0.0f) acc_dw.x += dy.x * pre.x * fval;\n"
        "if (pre.y <= 0.0f) acc_dw.y += dy.y * pre.y * fval;\n"
        "dy.x *= (pre.x > 0.0f) ? 1.0f : (w.x * fval);\n"
        "dy.y *= (pre.y > 0.0f) ? 1.0f : (w.y * fval);",
        NULL, NULL, NULL, "He et al. (ICCV 2015, Delving Deep into Rectifiers, arXiv:1502.01852)"
    },
    {
        OP_XATLU, "xATLU", CAT_FLUID, RES_PARAM_WEIGHT, 0.5f,
        "float2 w = w_vec[tid];\n"
        "float sx = 1.0f / (1.0f + __expf(-v.x)), sy = 1.0f / (1.0f + __expf(-v.y));\n"
        "v.x = v.x * (w.x * sx + (1.0f - w.x));\n"
        "v.y = v.y * (w.y * sy + (1.0f - w.y));",
        "float2 w = w_vec[tid];\n"
        "float sx = 1.0f / (1.0f + __expf(-pre.x)), sy = 1.0f / (1.0f + __expf(-pre.y));\n"
        "acc_dw.x += dy.x * pre.x * (sx - 1.0f);\n"
        "acc_dw.y += dy.y * pre.y * (sy - 1.0f);\n"
        "dy.x *= (1.0f - w.x) + w.x * sx * (1.0f + pre.x * (1.0f - sx));\n"
        "dy.y *= (1.0f - w.y) + w.y * sy * (1.0f + pre.y * (1.0f - sy));",
        NULL, NULL, NULL, "Chabal et al. (2025, Expanded Adaptive Tanh/Logistic Units)"
    },
    { OP_ROPE, "RoPE", CAT_FLUID, RES_NONE, 0.0f, NULL, NULL, NULL, NULL, NULL, "Su et al. (Neurocomputing 2024, RoFormer, arXiv:2104.09864)" },
    {
        OP_DROP, "Drop", CAT_FLUID, RES_SAVE_MASK | RES_RNG_SEED, 0.1f,
        "float kp = 1.0f - fval, ikp = 1.0f / kp;\n"
        "uint8_t k0 = rng_uniform(&rng) < kp, k1 = rng_uniform(&rng) < kp;\n"
        "save_mask[idx2] = k0 | (k1 << 8);\n"
        "v.x = k0 ? v.x * ikp : 0.0f; v.y = k1 ? v.y * ikp : 0.0f;",
        "uint16_t m = save_mask[idx2]; float ikp = 1.0f / (1.0f - fval);\n"
        "dy.x *= (m & 0xFF) ? ikp : 0.0f; dy.y *= (m >> 8) ? ikp : 0.0f;"
    },
    {
        OP_ADD, "Add", CAT_FLUID, RES_BRANCH_IN, 0.0f,
        "float2 sk = __half22float2(__ldg(&branch_in[idx2])); v.x += sk.x; v.y += sk.y;",
        "dbranch_out[idx2] = __float22half2_rn(dy);"
    },
    { OP_MUL,            "Mul",         CAT_FLUID,  RES_BRANCH_IN, 0.0f, NULL, NULL },
    { OP_SOFTMAX,         "Softmax",     CAT_ANCHOR, RES_NONE, 0.0f, NULL, NULL },
    { OP_SOFTMAX_CE,      "SoftmaxCE",   CAT_ANCHOR, RES_NONE, 0.0f, NULL, NULL },
    { OP_SOFTMAX_FOCAL,   "SoftmaxFocal",CAT_ANCHOR, RES_NONE, 2.0f, NULL, NULL },
    { OP_SOFTMAX_MSE,     "SoftmaxMSE",  CAT_ANCHOR, RES_NONE, 0.0f, NULL, NULL },
    { OP_MSE_LOSS,        "MSELoss",     CAT_ANCHOR, RES_NONE, 0.0f, NULL, NULL },
    /* --- Formula-Defined Research Operators (OP_USER_FLUID: Zero-CUDA, Auto-Fused & Richardson-Verified) --- */
    {
        OP_USER_FLUID, "Softplus", CAT_FLUID, RES_NONE, 0.0f, NULL, NULL,
        "max(x, 0.0) + log(1.0 + exp(-abs(x)))",
        "exp(min(x, 0.0)) / (1.0 + exp(-abs(x)))",
        NULL,
        "Dugas et al. (NeurIPS 2000, Incorporating Second-Order Functional Knowledge)"
    },
    /* Snake activation as used in BigVGAN (Lee et al., ICLR 2023; arXiv:2206.04658). */
    {
        OP_USER_FLUID, "Snake", CAT_FLUID, RES_NONE, 1.0f, NULL, NULL,
        "x + sin(fval * x) * sin(fval * x) / fval",
        "1.0 + sin(2.0 * fval * x)",
        NULL,
        "Ziyin et al. (NeurIPS 2020, arXiv:2006.08195); Lee et al. (ICLR 2023, BigVGAN, arXiv:2206.04658)"
    },
    /* Learnable per-channel Beta-Swish (Ramachandran et al., arXiv:1710.05941): formula-only with learnable w! */
    {
        OP_USER_FLUID, "SwishW", CAT_FLUID, RES_PARAM_WEIGHT, 1.0f, NULL, NULL,
        "x * exp(min(w * x, 0.0)) / (1.0 + exp(-abs(w * x)))",
        "(exp(min(w * x, 0.0)) / (1.0 + exp(-abs(w * x)))) + (w * x * exp(-abs(w * x))) / pow(1.0 + exp(-abs(w * x)), 2.0)",
        "(x * x * exp(-abs(w * x))) / pow(1.0 + exp(-abs(w * x)), 2.0)",
        "Ramachandran et al. (2017, Searching for Activation Functions, arXiv:1710.05941)"
    },
    /* CELU: Continuously Differentiable Exponential Linear Unit (Barron, arXiv:1704.07483). */
    {
        OP_USER_FLUID, "CELU", CAT_FLUID, RES_NONE, 1.0f, NULL, NULL,
        "max(x, 0.0) + fval * (exp(min(x, 0.0) / fval) - 1.0)",
        "exp(min(x, 0.0) / fval)",
        NULL,
        "Barron (2017, Continuously Differentiable Exponential Linear Units, arXiv:1704.07483)"
    },
    /* SELU: Scaled Exponential Linear Unit (Klambauer et al., NeurIPS 2017; arXiv:1706.02515). */
    {
        OP_USER_FLUID, "SELU", CAT_FLUID, RES_NONE, 0.0f, NULL, NULL,
        "1.0507009873554805 * (max(x, 0.0) + 1.6732632423543773 * (exp(min(x, 0.0)) - 1.0))",
        "1.0507009873554805 * (max(x, 0.0) / max(abs(x), 1e-30) + 1.6732632423543773 * (1.0 - max(x, 0.0) / max(abs(x), 1e-30)) * exp(min(x, 0.0)))",
        NULL,
        "Klambauer et al. (NeurIPS 2017, Self-Normalizing Neural Networks, arXiv:1706.02515)"
    },
    /* QuickGELU: Fast Sigmoid-approximated GELU used in OpenAI CLIP (Radford et al., ICML 2021). */
    {
        OP_USER_FLUID, "QuickGELU", CAT_FLUID, RES_NONE, 1.702f, NULL, NULL,
        "x * exp(min(fval * x, 0.0)) / (1.0 + exp(-abs(fval * x)))",
        "(exp(min(fval * x, 0.0)) / (1.0 + exp(-abs(fval * x)))) + (fval * x * exp(-abs(fval * x))) / pow(1.0 + exp(-abs(fval * x)), 2.0)",
        NULL,
        "Hendrycks & Gimpel (2016, arXiv:1606.08415); Radford et al. (ICML 2021, CLIP, arXiv:2103.00020)"
    },
    /* Exact erf-based GELU (Hendrycks & Gimpel, arXiv:1606.08415). */
    {
        OP_USER_FLUID, "GELUExact", CAT_FLUID, RES_NONE, 0.0f, NULL, NULL,
        "0.5 * x * (1.0 + erf(x * 0.7071067811865475))",
        "0.5 * (1.0 + erf(x * 0.7071067811865475)) + x * 0.3989422804014327 * exp(-0.5 * x * x)",
        NULL,
        "Hendrycks & Gimpel (2016, Gaussian Error Linear Units, arXiv:1606.08415)"
    },
    /* StarReLU: Variance-preserving squared ReLU from MetaFormer Baselines (Yu et al., TPAMI 2023). */
    {
        OP_USER_FLUID, "StarReLU", CAT_FLUID, RES_NONE, 0.0f, NULL, NULL,
        "0.8944271909999159 * max(x, 0.0) * max(x, 0.0) - 0.4472135954999579",
        "1.7888543819998317 * max(x, 0.0)",
        NULL,
        "Yu et al. (IEEE TPAMI 2023, MetaFormer Baselines for Vision, arXiv:2210.13452)"
    },
    /* TeLU: Hyperbolic Tangent Exponential Linear Unit (Fernandez & Mali, arXiv:2412.20269). */
    {
        OP_USER_FLUID, "TeLU", CAT_FLUID, RES_NONE, 0.0f, NULL, NULL,
        "x * tanh(exp(min(x, 10.0)))",
        "tanh(exp(min(x, 10.0))) + x * exp(min(x, 10.0)) * (1.0 - tanh(exp(min(x, 10.0))) * tanh(exp(min(x, 10.0))))",
        NULL,
        "Fernandez & Mali (2024, TeLU Activation Function for Fast and Stable Deep Learning, arXiv:2412.20269)"
    },
    /* Smish: x * tanh(ln(1 + sigmoid(x))) (Wang et al., Electronics 2022). */
    {
        OP_USER_FLUID, "Smish", CAT_FLUID, RES_NONE, 0.0f, NULL, NULL,
        "x * tanh(log1p(exp(min(x, 0.0)) / (1.0 + exp(-abs(x)))))",
        "tanh(log1p(exp(min(x, 0.0)) / (1.0 + exp(-abs(x))))) + x * (1.0 - pow(tanh(log1p(exp(min(x, 0.0)) / (1.0 + exp(-abs(x))))), 2.0)) * (exp(-abs(x)) / (pow(1.0 + exp(-abs(x)), 2.0) * (1.0 + exp(min(x, 0.0)) / (1.0 + exp(-abs(x))))))",
        NULL,
        "Wang et al. (2022, Smish: A Novel Activation Function for Deep Learning, Electronics 11(4):540)"
    },
    /* Serf: x * erf(softplus(x)) (Nag et al., IEEE WACV 2023; arXiv:2108.09598). */
    {
        OP_USER_FLUID, "Serf", CAT_FLUID, RES_NONE, 0.0f, NULL, NULL,
        "x * erf(max(x, 0.0) + log1p(exp(-abs(x))))",
        "erf(max(x, 0.0) + log1p(exp(-abs(x)))) + x * 1.1283791670955126 * exp(-pow(max(x, 0.0) + log1p(exp(-abs(x))), 2.0)) * (exp(min(x, 0.0)) / (1.0 + exp(-abs(x))))",
        NULL,
        "Nag et al. (IEEE WACV 2023, Serf: Log-Softplus Error Activation Function, arXiv:2108.09598)"
    },
    /* Logish: x * ln(1 + sigmoid(x)) (Zhu et al., arXiv:2102.07850). */
    {
        OP_USER_FLUID, "Logish", CAT_FLUID, RES_NONE, 0.0f, NULL, NULL,
        "x * log1p(exp(min(x, 0.0)) / (1.0 + exp(-abs(x))))",
        "log1p(exp(min(x, 0.0)) / (1.0 + exp(-abs(x)))) + x * exp(-abs(x)) / (pow(1.0 + exp(-abs(x)), 2.0) * (1.0 + exp(min(x, 0.0)) / (1.0 + exp(-abs(x)))))",
        NULL,
        "Zhu et al. (2021, Logish: A New Nonlinear Nonmonotonic Activation Function, arXiv:2102.07850)"
    },
    /* ISRU: Inverse Square Root Unit (Carlile et al., arXiv:1710.09967). */
    {
        OP_USER_FLUID, "ISRU", CAT_FLUID, RES_NONE, 1.0f, NULL, NULL,
        "x / sqrt(1.0 + fval * x * x)",
        "1.0 / ((1.0 + fval * x * x) * sqrt(1.0 + fval * x * x))",
        NULL,
        "Carlile et al. (2017, Inverse Square Root Linear Units, arXiv:1710.09967)"
    },
    /* ISRLU: Inverse Square Root Linear Unit (Carlile et al., arXiv:1710.09967). */
    {
        OP_USER_FLUID, "ISRLU", CAT_FLUID, RES_NONE, 1.0f, NULL, NULL,
        "max(x, 0.0) + min(x, 0.0) / sqrt(1.0 + fval * min(x, 0.0) * min(x, 0.0))",
        "1.0 / ((1.0 + fval * min(x, 0.0) * min(x, 0.0)) * sqrt(1.0 + fval * min(x, 0.0) * min(x, 0.0)))",
        NULL,
        "Carlile et al. (2017, Inverse Square Root Linear Units, arXiv:1710.09967)"
    },
    /* Softsign: Smooth polynomial alternative to tanh (Bergstra et al., 2009; Glorot & Bengio, 2010). */
    {
        OP_USER_FLUID, "Softsign", CAT_FLUID, RES_NONE, 0.0f, NULL, NULL,
        "x / (1.0 + abs(x))",
        "1.0 / pow(1.0 + abs(x), 2.0)",
        NULL,
        "Bergstra et al. (2009); Glorot & Bengio (AISTATS 2010)"
    },
    /* ArcTan: Smooth bounded inverse-tangent activation. */
    {
        OP_USER_FLUID, "ArcTan", CAT_FLUID, RES_NONE, 0.0f, NULL, NULL,
        "atan(x)",
        "1.0 / (1.0 + x * x)",
        NULL,
        "Standard smooth bounded activation (atan)"
    },
    /* LogSigmoid: Overflow-safe log(sigmoid(x)). */
    {
        OP_USER_FLUID, "LogSigmoid", CAT_FLUID, RES_NONE, 0.0f, NULL, NULL,
        "-max(-x, 0.0) - log1p(exp(-abs(x)))",
        "exp(min(-x, 0.0)) / (1.0 + exp(-abs(x)))",
        NULL,
        "Standard numerically stable log-sigmoid"
    },
    /* SirenW: Learnable per-channel frequency SIREN (Sitzmann et al., NeurIPS 2020; arXiv:2006.09661). */
    {
        OP_USER_FLUID, "SirenW", CAT_FLUID, RES_PARAM_WEIGHT, 1.0f, NULL, NULL,
        "sin(w * x)",
        "w * cos(w * x)",
        "x * cos(w * x)",
        "Sitzmann et al. (NeurIPS 2020, SIREN, arXiv:2006.09661)"
    },
    /* SnakeW: Learnable log-frequency Snake (a = exp(w) > 0, division-by-zero safe). */
    {
        OP_USER_FLUID, "SnakeW", CAT_FLUID, RES_PARAM_WEIGHT, 1.0f, NULL, NULL,
        "x + exp(-w) * sin(exp(w) * x) * sin(exp(w) * x)",
        "1.0 + sin(2.0 * exp(w) * x)",
        "x * sin(2.0 * exp(w) * x) - exp(-w) * sin(exp(w) * x) * sin(exp(w) * x)",
        "Ziyin et al. (NeurIPS 2020, arXiv:2006.08195); Lee et al. (ICLR 2023, BigVGAN, arXiv:2206.04658)"
    },
    /* MishW: Learnable per-channel beta-Mish (Misra, BMVC 2020; arXiv:1908.08681). */
    {
        OP_USER_FLUID, "MishW", CAT_FLUID, RES_PARAM_WEIGHT, 1.0f, NULL, NULL,
        "x * tanh(max(w * x, 0.0) + log1p(exp(-abs(w * x))))",
        "tanh(max(w * x, 0.0) + log1p(exp(-abs(w * x)))) + w * x * (1.0 - pow(tanh(max(w * x, 0.0) + log1p(exp(-abs(w * x)))), 2.0)) * (exp(min(w * x, 0.0)) / (1.0 + exp(-abs(w * x))))",
        "x * x * (1.0 - pow(tanh(max(w * x, 0.0) + log1p(exp(-abs(w * x)))), 2.0)) * (exp(min(w * x, 0.0)) / (1.0 + exp(-abs(w * x))))",
        "Misra (BMVC 2020, Mish, arXiv:1908.08681; learnable per-channel beta)"
    },
    /* ErfAct: Trainable non-monotonic x * erf(exp(w * x)) activation (Biswas et al., arXiv:2109.04386). */
    {
        OP_USER_FLUID, "ErfAct", CAT_FLUID, RES_PARAM_WEIGHT, 1.0f, NULL, NULL,
        "x * erf(exp(min(w * x, 10.0)))",
        "erf(exp(min(w * x, 10.0))) + 1.1283791670955126 * w * x * exp(min(w * x, 10.0)) * exp(-exp(min(w * x, 10.0)) * exp(min(w * x, 10.0)))",
        "1.1283791670955126 * x * x * exp(min(w * x, 10.0)) * exp(-exp(min(w * x, 10.0)) * exp(min(w * x, 10.0)))",
        "Biswas et al. (2021, ErfAct and PSerf, arXiv:2109.04386)"
    },
    /* PSerf: Parametric Serf with learnable per-channel slope w (Biswas et al., arXiv:2109.04386). */
    {
        OP_USER_FLUID, "PSerf", CAT_FLUID, RES_PARAM_WEIGHT, 1.0f, NULL, NULL,
        "x * erf(max(w * x, 0.0) + log1p(exp(-abs(w * x))))",
        "erf(max(w * x, 0.0) + log1p(exp(-abs(w * x)))) + 1.1283791670955126 * w * x * exp(-pow(max(w * x, 0.0) + log1p(exp(-abs(w * x))), 2.0)) * (exp(min(w * x, 0.0)) / (1.0 + exp(-abs(w * x))))",
        "1.1283791670955126 * x * x * exp(-pow(max(w * x, 0.0) + log1p(exp(-abs(w * x))), 2.0)) * (exp(min(w * x, 0.0)) / (1.0 + exp(-abs(w * x))))",
        "Biswas et al. (2021, ErfAct and PSerf, arXiv:2109.04386)"
    }
};

#define NUM_OP_SPECS (sizeof(TKM_OP_REGISTRY) / sizeof(TKM_OP_REGISTRY[0]))
#define TKM_MAX_CUSTOM_OPS 128

static TkmOpSpec g_custom_ops[TKM_MAX_CUSTOM_OPS];
static int       g_num_custom_ops = 0;

static char *tkm_reg_strdup(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s) + 1;
    char *p = (char*)malloc(n);
    if (p) memcpy(p, s, n);
    return p;
}

static void tkm_custom_spec_free_fields(TkmOpSpec *sp) {
    if (!sp) return;
    free((void*)sp->dsl_name);
    free((void*)sp->fwd_expr);
    if (sp->bwd_expr && sp->bwd_expr != sp->bwd_input_exprs[0]) {
        free((void*)sp->bwd_expr);
    }
    for (int i = 0; i < 3; i++) free((void*)sp->bwd_input_exprs[i]);
    free((void*)sp->bwd_w_expr);
    free((void*)sp->citation);
    memset(sp, 0, sizeof(*sp));
}

void tkm_graph_free_custom_ops(struct TkmGraph *g) {
    if (!g || !g->custom_ops) return;
    for (int i = 0; i < g->num_custom_ops; i++) {
        tkm_custom_spec_free_fields(&g->custom_ops[i]);
    }
    free(g->custom_ops);
    g->custom_ops     = NULL;
    g->num_custom_ops = 0;
    g->custom_ops_cap = 0;
}

int tkm_graph_clone_custom_ops(struct TkmGraph *dst, const struct TkmGraph *src) {
    if (!dst || !src) return 0;
    dst->custom_ops     = NULL;
    dst->num_custom_ops = 0;
    dst->custom_ops_cap = 0;
    if (src->num_custom_ops <= 0 || !src->custom_ops) return 1;
    int cap = (src->custom_ops_cap >= src->num_custom_ops) ? src->custom_ops_cap : src->num_custom_ops;
    TkmOpSpec *arr = (TkmOpSpec*)calloc((size_t)cap, sizeof(TkmOpSpec));
    if (!arr) return 0;
    for (int i = 0; i < src->num_custom_ops; i++) {
        arr[i] = src->custom_ops[i];
        arr[i].dsl_name   = tkm_reg_strdup(src->custom_ops[i].dsl_name);
        arr[i].fwd_expr   = tkm_reg_strdup(src->custom_ops[i].fwd_expr);
        arr[i].bwd_w_expr = tkm_reg_strdup(src->custom_ops[i].bwd_w_expr);
        arr[i].citation   = tkm_reg_strdup(src->custom_ops[i].citation);
        for (int k = 0; k < 3; k++) {
            arr[i].bwd_input_exprs[k] = tkm_reg_strdup(src->custom_ops[i].bwd_input_exprs[k]);
        }
        if (src->custom_ops[i].bwd_expr == src->custom_ops[i].bwd_input_exprs[0]) {
            arr[i].bwd_expr = arr[i].bwd_input_exprs[0];
        } else {
            arr[i].bwd_expr = tkm_reg_strdup(src->custom_ops[i].bwd_expr);
        }
        int clone_fail = (src->custom_ops[i].dsl_name && !arr[i].dsl_name) ||
                         (src->custom_ops[i].fwd_expr && !arr[i].fwd_expr) ||
                         (src->custom_ops[i].bwd_expr && !arr[i].bwd_expr) ||
                         (src->custom_ops[i].bwd_w_expr && !arr[i].bwd_w_expr) ||
                         (src->custom_ops[i].citation && !arr[i].citation);
        for (int k = 0; k < 3; k++) {
            if (src->custom_ops[i].bwd_input_exprs[k] && !arr[i].bwd_input_exprs[k]) clone_fail = 1;
        }
        if (clone_fail) {
            for (int j = 0; j <= i; j++) tkm_custom_spec_free_fields(&arr[j]);
            free(arr);
            return 0;
        }
    }
    dst->custom_ops     = arr;
    dst->num_custom_ops = src->num_custom_ops;
    dst->custom_ops_cap = cap;
    return 1;
}

#define TKM_MAX_CUSTOM_OP_NAME_LEN 63

static int g_custom_op_active_owners = 0;

int tkm_is_global_custom_spec_id(int spec_id) {
    return (spec_id >= (int)NUM_OP_SPECS);
}

void tkm_custom_ops_retain(void) {
    g_custom_op_active_owners++;
}

void tkm_custom_ops_release(void) {
    if (g_custom_op_active_owners > 0) g_custom_op_active_owners--;
}

int tkm_custom_ops_active_owners(void) {
    return g_custom_op_active_owners;
}

static int tkm_is_valid_dsl_name(const char *name) {
    if (!name || !name[0]) return 0;
    unsigned char c0 = (unsigned char)name[0];
    if (!((c0 >= 'A' && c0 <= 'Z') || (c0 >= 'a' && c0 <= 'z') || c0 == '_')) return 0;
    size_t len = 0;
    for (const char *p = name; *p; p++) {
        unsigned char c = (unsigned char)*p;
        if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
              (c >= '0' && c <= '9') || c == '_')) {
            return 0;
        }
        if (++len > TKM_MAX_CUSTOM_OP_NAME_LEN) return 0;
    }
    return 1;
}

static int tkm_custom_spec_build_ex(TkmOpSpec *out,
                                    const char *dsl_name,
                                    const char *const *param_names,
                                    int num_params,
                                    const char *fwd_expr,
                                    const char *bwd_expr,
                                    const char *bwd_w_expr,
                                    int has_weight,
                                    float default_fval,
                                    const char *citation) {
    if (!out || !dsl_name || !dsl_name[0] || !fwd_expr || !fwd_expr[0]) {
        fprintf(stderr, "[TKM CustomOp Error] dsl_name and fwd_expr must be non-empty.\n");
        return 0;
    }
    if (!tkm_is_valid_dsl_name(dsl_name)) {
        fprintf(stderr,
                "[TKM CustomOp Error] Invalid operator name (must match [A-Za-z_][A-Za-z0-9_]*, max %d chars).\n",
                TKM_MAX_CUSTOM_OP_NAME_LEN);
        return 0;
    }
    if (num_params < 0 || num_params > TKM_FORMULA_MAX_VARS) {
        fprintf(stderr, "[TKM CustomOp Error] Invalid parameter count %d for '%s' (max %d).\n",
                num_params, dsl_name, TKM_FORMULA_MAX_VARS);
        return 0;
    }

    const char *vars[TKM_FORMULA_MAX_VARS];
    char norm_params[TKM_FORMULA_MAX_VARS][16];
    int n_vars = 0;
    int n_data_inputs = 0;
    if (num_params == 0 || !param_names) {
        snprintf(norm_params[0], sizeof(norm_params[0]), "x");
        vars[0] = norm_params[0];
        n_vars = 1;
        n_data_inputs = 1;
        if (has_weight) {
            snprintf(norm_params[1], sizeof(norm_params[1]), "w");
            vars[1] = norm_params[1];
            n_vars = 2;
        }
    } else {
        int seen_w = 0;
        for (int i = 0; i < num_params; i++) {
            if (!param_names[i] || !tkm_is_valid_dsl_name(param_names[i]) || strlen(param_names[i]) >= 16) {
                fprintf(stderr, "[TKM CustomOp Error] Invalid parameter name in '%s'.\n", dsl_name);
                return 0;
            }
            if (strcmp(param_names[i], "fval") == 0 ||
                strcmp(param_names[i], "default") == 0 ||
                strcmp(param_names[i], "pi") == 0) {
                fprintf(stderr, "[TKM CustomOp Error] Reserved identifier '%s' cannot be used as a parameter in '%s'.\n",
                        param_names[i], dsl_name);
                return 0;
            }
            for (int j = 0; j < n_vars; j++) {
                if (strcmp(norm_params[j], param_names[i]) == 0) {
                    fprintf(stderr, "[TKM CustomOp Error] Duplicate parameter '%s' in '%s'.\n", param_names[i], dsl_name);
                    return 0;
                }
            }
            snprintf(norm_params[n_vars], sizeof(norm_params[n_vars]), "%s", param_names[i]);
            vars[n_vars] = norm_params[n_vars];
            if (strcmp(param_names[i], "w") == 0) seen_w = 1;
            else n_data_inputs++;
            n_vars++;
        }
        if (has_weight && !seen_w) {
            if (n_vars >= TKM_FORMULA_MAX_VARS) {
                fprintf(stderr, "[TKM CustomOp Error] Too many parameters (with 'w') in '%s'.\n", dsl_name);
                return 0;
            }
            snprintf(norm_params[n_vars], sizeof(norm_params[n_vars]), "w");
            vars[n_vars] = norm_params[n_vars];
            n_vars++;
        } else if (seen_w) {
            has_weight = 1;
        }
    }

    char err[160];
    if (!tkm_formula_validate_vars(fwd_expr, vars, n_vars, err, sizeof(err))) {
        fprintf(stderr, "[TKM CustomOp Error] Invalid fwd_expr for '%s': %s\n", dsl_name, err);
        return 0;
    }

    /* Differentiate with respect to up to 3 data inputs (for pointwise / multi-input epilogue) */
    char *bwd_in[3] = { NULL, NULL, NULL };
    char *auto_bwd_w = NULL;
    int diff_cnt = (n_data_inputs > 3) ? 3 : n_data_inputs;
    int di_idx = 0;
    for (int i = 0; i < n_vars && di_idx < diff_cnt; i++) {
        if (strcmp(vars[i], "w") == 0) continue;
        if (di_idx == 0 && bwd_expr && bwd_expr[0]) {
            if (!tkm_formula_validate_vars(bwd_expr, vars, n_vars, err, sizeof(err))) {
                fprintf(stderr, "[TKM CustomOp Error] Invalid bwd_expr for '%s': %s\n", dsl_name, err);
                for (int k = 0; k < 3; k++) free(bwd_in[k]);
                return 0;
            }
            bwd_in[0] = tkm_reg_strdup(bwd_expr);
        } else {
            bwd_in[di_idx] = tkm_formula_diff_vars_string(fwd_expr, vars, n_vars, vars[i], err, sizeof(err));
            if (!bwd_in[di_idx]) {
                fprintf(stderr, "[TKM CustomOp Error] Auto-diff df/d%s failed for '%s': %s\n", vars[i], dsl_name, err);
                for (int k = 0; k < 3; k++) free(bwd_in[k]);
                return 0;
            }
        }
        di_idx++;
    }
    if (has_weight) {
        if (bwd_w_expr && bwd_w_expr[0]) {
            if (!tkm_formula_validate_vars(bwd_w_expr, vars, n_vars, err, sizeof(err))) {
                fprintf(stderr, "[TKM CustomOp Error] Invalid bwd_w_expr for '%s': %s\n", dsl_name, err);
                for (int k = 0; k < 3; k++) free(bwd_in[k]);
                return 0;
            }
            auto_bwd_w = tkm_reg_strdup(bwd_w_expr);
        } else {
            auto_bwd_w = tkm_formula_diff_vars_string(fwd_expr, vars, n_vars, "w", err, sizeof(err));
            if (!auto_bwd_w) {
                fprintf(stderr, "[TKM CustomOp Error] Auto-diff df/dw failed for '%s': %s\n", dsl_name, err);
                for (int k = 0; k < 3; k++) free(bwd_in[k]);
                return 0;
            }
        }
    }

    const double probes[] = { -0.73, 0.37, 1.29 };
    double w_probe = (default_fval != 0.0f) ? (double)default_fval : 0.8;
    double fv_probe = (default_fval != 0.0f) ? (double)default_fval : 1.0;
    int finite_probes = 0;
    for (size_t i = 0; i < sizeof(probes) / sizeof(probes[0]); i++) {
        double pvals[TKM_FORMULA_MAX_VARS];
        for (int vi = 0; vi < n_vars; vi++) {
            if (strcmp(vars[vi], "w") == 0)        pvals[vi] = w_probe;
            else if (strcmp(vars[vi], "nh") == 0)  pvals[vi] = 8.0;
            else if (strcmp(vars[vi], "seq") == 0) pvals[vi] = 16.0;
            else if (strcmp(vars[vi], "q") == 0)   pvals[vi] = 4.0 + (double)i;
            else if (strcmp(vars[vi], "k") == 0)   pvals[vi] = 2.0 + 0.5 * (double)i;
            else if (strcmp(vars[vi], "h") == 0)   pvals[vi] = (double)i;
            else                                   pvals[vi] = probes[i] + 0.13 * (double)vi;
        }
        double y = 0.0;
        if (!tkm_formula_eval_vars_f64(fwd_expr, vars, pvals, n_vars, fv_probe, &y)) {
            fprintf(stderr, "[TKM CustomOp Error] Probe evaluation failed for '%s'.\n", dsl_name);
            for (int k = 0; k < 3; k++) free(bwd_in[k]);
            free(auto_bwd_w);
            return 0;
        }
        if (!isfinite(y)) continue;
        int deriv_ok = 1;
        for (int k = 0; k < diff_cnt; k++) {
            double dk = 0.0;
            if (!tkm_formula_eval_vars_f64(bwd_in[k], vars, pvals, n_vars, fv_probe, &dk) || !isfinite(dk)) {
                deriv_ok = 0;
                break;
            }
        }
        if (deriv_ok && has_weight) {
            double dw = 0.0;
            if (!tkm_formula_eval_vars_f64(auto_bwd_w, vars, pvals, n_vars, fv_probe, &dw) || !isfinite(dw)) {
                deriv_ok = 0;
            }
        }
        if (!deriv_ok) {
            fprintf(stderr, "[TKM CustomOp Error] Non-finite derivative for '%s' (where y=%.4g).\n", dsl_name, y);
            for (int k = 0; k < 3; k++) free(bwd_in[k]);
            free(auto_bwd_w);
            return 0;
        }
        finite_probes++;
    }
    if (finite_probes == 0) {
        fprintf(stderr, "[TKM CustomOp Error] No finite probe values found for '%s' across test domain.\n", dsl_name);
        for (int k = 0; k < 3; k++) free(bwd_in[k]);
        free(auto_bwd_w);
        return 0;
    }

    char *dup_name = tkm_reg_strdup(dsl_name);
    char *dup_fwd  = tkm_reg_strdup(fwd_expr);
    char *dup_cit  = tkm_reg_strdup((citation && citation[0]) ? citation : "User-defined formula operator (auto-diff)");
    if (!dup_name || !dup_fwd || (diff_cnt > 0 && !bwd_in[0]) || (has_weight && !auto_bwd_w) || !dup_cit) {
        free(dup_name); free(dup_fwd); free(dup_cit); free(auto_bwd_w);
        for (int k = 0; k < 3; k++) free(bwd_in[k]);
        return 0;
    }

    memset(out, 0, sizeof(*out));
    out->op           = OP_USER_FLUID;
    out->dsl_name     = dup_name;
    out->cat          = CAT_FLUID;
    out->res_flags    = (has_weight ? RES_PARAM_WEIGHT : RES_NONE) |
                        ((n_data_inputs >= 2 && n_data_inputs <= 3) ? RES_BRANCH_IN : RES_NONE);
    out->default_fval = default_fval;
    out->fwd_cuda     = NULL;
    out->bwd_cuda     = NULL;
    out->fwd_expr     = dup_fwd;
    out->bwd_expr     = bwd_in[0];
    out->bwd_w_expr   = auto_bwd_w;
    out->citation     = dup_cit;
    out->num_inputs   = n_data_inputs;
    out->num_params   = n_vars;
    for (int i = 0; i < n_vars; i++) {
        snprintf(out->param_names[i], sizeof(out->param_names[i]), "%s", norm_params[i]);
    }
    for (int k = 0; k < 3; k++) out->bwd_input_exprs[k] = bwd_in[k];
    return 1;
}

static int tkm_custom_spec_build(TkmOpSpec *out,
                                 const char *dsl_name,
                                 const char *fwd_expr,
                                 const char *bwd_expr,
                                 const char *bwd_w_expr,
                                 int has_weight,
                                 float default_fval,
                                 const char *citation) {
    return tkm_custom_spec_build_ex(out, dsl_name, NULL, 0, fwd_expr, bwd_expr, bwd_w_expr,
                                    has_weight, default_fval, citation);
}

static int tkm_str_eq_opt(const char *a, const char *b) {
    if (!a && !b) return 1;
    if (!a || !b) return 0;
    return strcmp(a, b) == 0;
}

static int tkm_custom_spec_equal(const TkmOpSpec *a, const TkmOpSpec *b) {
    if (!a || !b) return 0;
    if (a->res_flags != b->res_flags || a->default_fval != b->default_fval ||
        a->num_inputs != b->num_inputs || a->num_params != b->num_params) return 0;
    for (int i = 0; i < a->num_params; i++) {
        if (strcmp(a->param_names[i], b->param_names[i]) != 0) return 0;
    }
    return tkm_str_eq_opt(a->fwd_expr, b->fwd_expr) &&
           tkm_str_eq_opt(a->bwd_expr, b->bwd_expr) &&
           tkm_str_eq_opt(a->bwd_w_expr, b->bwd_w_expr);
}

int tkm_register_multivar_op(const char *dsl_name,
                             const char *const *param_names,
                             int num_params,
                             const char *fwd_expr,
                             int has_weight,
                             float default_fval,
                             const char *citation) {
    if (!dsl_name || !dsl_name[0]) {
        fprintf(stderr, "[TKM CustomOp Error] dsl_name must be non-empty.\n");
        return -1;
    }
    for (size_t i = 0; i < NUM_OP_SPECS; i++) {
        if (!strcmp(TKM_OP_REGISTRY[i].dsl_name, dsl_name)) {
            fprintf(stderr, "[TKM CustomOp Error] Cannot overwrite built-in operator '%s'.\n", dsl_name);
            return -1;
        }
    }
    TkmOpSpec built;
    if (!tkm_custom_spec_build_ex(&built, dsl_name, param_names, num_params, fwd_expr,
                                  NULL, NULL, has_weight, default_fval, citation)) {
        return -1;
    }
    for (int i = 0; i < g_num_custom_ops; i++) {
        if (g_custom_ops[i].dsl_name && !strcmp(g_custom_ops[i].dsl_name, dsl_name)) {
            if (tkm_custom_spec_equal(&g_custom_ops[i], &built)) {
                tkm_custom_spec_free_fields(&built);
                return (int)NUM_OP_SPECS + i;
            }
            fprintf(stderr,
                    "[TKM CustomOp Error] Operator '%s' is already registered with a different definition. "
                    "Call tkm_reset_custom_ops() when no graphs/runtimes are active, or use graph-scoped defop.\n",
                    dsl_name);
            tkm_custom_spec_free_fields(&built);
            return -1;
        }
    }
    if (g_num_custom_ops >= TKM_MAX_CUSTOM_OPS) {
        fprintf(stderr, "[TKM CustomOp Error] Exceeded max global custom ops (%d).\n", TKM_MAX_CUSTOM_OPS);
        tkm_custom_spec_free_fields(&built);
        return -1;
    }
    int slot = g_num_custom_ops++;
    g_custom_ops[slot] = built;
    return (int)NUM_OP_SPECS + slot;
}

int tkm_graph_register_multivar_op(TkmGraph *g,
                                   const char *dsl_name,
                                   const char *const *param_names,
                                   int num_params,
                                   const char *fwd_expr,
                                   int has_weight,
                                   float default_fval,
                                   const char *citation) {
    if (!g) return -1;
    TkmOpSpec built;
    if (!tkm_custom_spec_build_ex(&built, dsl_name, param_names, num_params, fwd_expr,
                                  NULL, NULL, has_weight, default_fval, citation)) {
        return -1;
    }
    for (int i = 0; i < g->num_custom_ops; i++) {
        if (g->custom_ops[i].dsl_name && !strcmp(g->custom_ops[i].dsl_name, dsl_name)) {
            if (tkm_custom_spec_equal(&g->custom_ops[i], &built)) {
                tkm_custom_spec_free_fields(&built);
                return i;
            }
            fprintf(stderr,
                    "[TKM CustomOp Error] Graph-local operator '%s' is already defined with a different formula.\n",
                    dsl_name);
            tkm_custom_spec_free_fields(&built);
            return -1;
        }
    }
    if (g->num_custom_ops >= g->custom_ops_cap) {
        int ncap = (g->custom_ops_cap > 0) ? (g->custom_ops_cap * 2) : 16;
        TkmOpSpec *nc = (TkmOpSpec*)realloc(g->custom_ops, (size_t)ncap * sizeof(TkmOpSpec));
        if (!nc) {
            tkm_custom_spec_free_fields(&built);
            return -1;
        }
        g->custom_ops = nc;
        g->custom_ops_cap = ncap;
    }
    int slot = g->num_custom_ops++;
    g->custom_ops[slot] = built;
    return slot;
}

int tkm_register_formula_op(const char *dsl_name,
                            const char *fwd_expr,
                            const char *bwd_expr,
                            const char *bwd_w_expr,
                            int has_weight,
                            float default_fval,
                            const char *citation) {
    if (!dsl_name || !dsl_name[0]) {
        fprintf(stderr, "[TKM CustomOp Error] dsl_name must be non-empty.\n");
        return -1;
    }
    for (size_t i = 0; i < NUM_OP_SPECS; i++) {
        if (!strcmp(TKM_OP_REGISTRY[i].dsl_name, dsl_name)) {
            fprintf(stderr, "[TKM CustomOp Error] Cannot overwrite built-in operator '%s'.\n", dsl_name);
            return -1;
        }
    }
    TkmOpSpec built;
    if (!tkm_custom_spec_build(&built, dsl_name, fwd_expr, bwd_expr, bwd_w_expr,
                               has_weight, default_fval, citation)) {
        return -1;
    }
    for (int i = 0; i < g_num_custom_ops; i++) {
        if (g_custom_ops[i].dsl_name && !strcmp(g_custom_ops[i].dsl_name, dsl_name)) {
            if (tkm_custom_spec_equal(&g_custom_ops[i], &built)) {
                tkm_custom_spec_free_fields(&built);
                return (int)NUM_OP_SPECS + i;
            }
            fprintf(stderr,
                    "[TKM CustomOp Error] Operator '%s' is already registered with a different definition. "
                    "Call tkm_reset_custom_ops() when no graphs/runtimes are active, or use graph-scoped defop.\n",
                    dsl_name);
            tkm_custom_spec_free_fields(&built);
            return -1;
        }
    }
    if (g_num_custom_ops >= TKM_MAX_CUSTOM_OPS) {
        fprintf(stderr, "[TKM CustomOp Error] Exceeded max global custom ops (%d).\n", TKM_MAX_CUSTOM_OPS);
        tkm_custom_spec_free_fields(&built);
        return -1;
    }
    int slot = g_num_custom_ops++;
    g_custom_ops[slot] = built;
    return (int)NUM_OP_SPECS + slot;
}

void tkm_reset_custom_ops(void) {
    if (g_custom_op_active_owners > 0) {
        fprintf(stderr,
                "[TKM CustomOp Error] Refusing tkm_reset_custom_ops() while %d active graph(s)/runtime(s) "
                "reference global custom operators. Free them first to avoid dangling TkmOpSpec pointers.\n",
                g_custom_op_active_owners);
        return;
    }
    for (int i = 0; i < g_num_custom_ops; i++) {
        tkm_custom_spec_free_fields(&g_custom_ops[i]);
    }
    g_num_custom_ops = 0;
}

int tkm_graph_register_formula_op(TkmGraph *g,
                                  const char *dsl_name,
                                  const char *fwd_expr,
                                  const char *bwd_expr,
                                  const char *bwd_w_expr,
                                  int has_weight,
                                  float default_fval,
                                  const char *citation) {
    if (!g) return -1;
    TkmOpSpec built;
    if (!tkm_custom_spec_build(&built, dsl_name, fwd_expr, bwd_expr, bwd_w_expr,
                               has_weight, default_fval, citation)) {
        return -1;
    }
    for (int i = 0; i < g->num_custom_ops; i++) {
        if (g->custom_ops[i].dsl_name && !strcmp(g->custom_ops[i].dsl_name, dsl_name)) {
            if (tkm_custom_spec_equal(&g->custom_ops[i], &built)) {
                tkm_custom_spec_free_fields(&built);
                return i;
            }
            fprintf(stderr,
                    "[TKM CustomOp Error] Graph-local operator '%s' is already defined with a different formula.\n",
                    dsl_name);
            tkm_custom_spec_free_fields(&built);
            return -1;
        }
    }
    if (g->num_custom_ops >= g->custom_ops_cap) {
        int ncap = (g->custom_ops_cap > 0) ? (g->custom_ops_cap * 2) : 16;
        TkmOpSpec *nc = (TkmOpSpec*)realloc(g->custom_ops, (size_t)ncap * sizeof(TkmOpSpec));
        if (!nc) {
            tkm_custom_spec_free_fields(&built);
            return -1;
        }
        g->custom_ops = nc;
        g->custom_ops_cap = ncap;
    }
    int slot = g->num_custom_ops++;
    g->custom_ops[slot] = built;
    return slot;
}

const TkmOpSpec *tkm_find_spec_by_op(TkmOpType op) {
    for (size_t i = 0; i < NUM_OP_SPECS; i++) {
        if (TKM_OP_REGISTRY[i].op == op) return &TKM_OP_REGISTRY[i];
    }
    return NULL;
}

const TkmOpSpec *tkm_find_spec_by_index(int index) {
    if (index < 0) return NULL;
    if ((size_t)index < NUM_OP_SPECS) return &TKM_OP_REGISTRY[index];
    int ci = index - (int)NUM_OP_SPECS;
    if (ci >= 0 && ci < g_num_custom_ops) return &g_custom_ops[ci];
    return NULL;
}

const TkmOpSpec *tkm_find_spec_by_node(const TkmNode *node) {
    if (!node) return NULL;
    if (node->op == OP_USER_FLUID) return tkm_find_spec_by_index(node->spec_id);
    return tkm_find_spec_by_op(node->op);
}

const TkmOpSpec *tkm_find_spec_for_node(const TkmGraph *g, const TkmNode *node) {
    if (!node) return NULL;
    if (node->op == OP_USER_FLUID) {
        if (node->spec_id < 0) {
            int ci = -(node->spec_id + 1);
            if (g && g->custom_ops && ci >= 0 && ci < g->num_custom_ops) {
                return &g->custom_ops[ci];
            }
            return NULL;
        }
        return tkm_find_spec_by_index(node->spec_id);
    }
    return tkm_find_spec_by_op(node->op);
}

int tkm_get_spec_index(const TkmOpSpec *spec) {
    if (!spec) return -1;
    for (size_t i = 0; i < NUM_OP_SPECS; i++) {
        if (spec == &TKM_OP_REGISTRY[i]) return (int)i;
    }
    for (int i = 0; i < g_num_custom_ops; i++) {
        if (spec == &g_custom_ops[i]) return (int)NUM_OP_SPECS + i;
    }
    return -1;
}

int tkm_get_spec_count(void) {
    return (int)NUM_OP_SPECS + g_num_custom_ops;
}

int tkm_eval_math_expr_w_f64(const char *expr, double x, double w, double fval, double *out_value) {
    return tkm_formula_eval_f64(expr, x, w, fval, out_value);
}

int tkm_eval_math_expr_w(const char *expr, float x, float w, float fval, float *out_value) {
    if (!out_value) return 0;
    double val = 0.0;
    if (!tkm_eval_math_expr_w_f64(expr, (double)x, (double)w, (double)fval, &val)) return 0;
    *out_value = (float)val;
    return 1;
}

int tkm_eval_math_expr(const char *expr, float x, float fval, float *out_value) {
    return tkm_eval_math_expr_w(expr, x, 1.0f, fval, out_value);
}

const TkmOpSpec *tkm_find_spec_by_name(const char *dsl_name) {
    if (!dsl_name) return NULL;
    if (!strcmp(dsl_name, "PatchMerge") || !strcmp(dsl_name, "PatchMerger"))
        return tkm_find_spec_by_op(OP_PIXEL_SHUFFLE);
    if (!strcmp(dsl_name, "PosEmbed1D") || !strcmp(dsl_name, "PosEmbed"))
        return tkm_find_spec_by_op(OP_POS_EMBED_2D);
    if (!strcmp(dsl_name, "SparseMoE"))
        return tkm_find_spec_by_op(OP_MOE_FFN);
    if (!strcmp(dsl_name, "CrossAttn") || !strcmp(dsl_name, "CrossAttention"))
        return tkm_find_spec_by_op(OP_CROSS_ATTN);
    if (!strcmp(dsl_name, "DeltaNet") || !strcmp(dsl_name, "SSM"))
        return tkm_find_spec_by_op(OP_GATED_DELTANET);
    if (!strcmp(dsl_name, "SinusoidalEmbed") || !strcmp(dsl_name, "TimestepEmbed") || !strcmp(dsl_name, "CondInput"))
        return tkm_find_spec_by_op(OP_TIME_EMBED);
    if (!strcmp(dsl_name, "ChannelToSpace") || !strcmp(dsl_name, "DepthToSpace") || !strcmp(dsl_name, "PixelUnshuffle"))
        return tkm_find_spec_by_op(OP_PIXEL_UNSHUFFLE);
    if (!strcmp(dsl_name, "Upsample"))
        return tkm_find_spec_by_op(OP_UPSAMPLE2D);
    if (!strcmp(dsl_name, "GN"))
        return tkm_find_spec_by_op(OP_GROUPNORM);
    if (!strcmp(dsl_name, "AdaRMSNorm"))
        return tkm_find_spec_by_op(OP_ADALN);
    if (!strcmp(dsl_name, "L2Loss") || !strcmp(dsl_name, "FlowLoss"))
        return tkm_find_spec_by_op(OP_MSE_LOSS);
    for (int i = 0; i < g_num_custom_ops; i++) {
        if (g_custom_ops[i].dsl_name && !strcmp(g_custom_ops[i].dsl_name, dsl_name))
            return &g_custom_ops[i];
    }
    for (size_t i = 0; i < NUM_OP_SPECS; i++) {
        if (!strcmp(TKM_OP_REGISTRY[i].dsl_name, dsl_name)) return &TKM_OP_REGISTRY[i];
    }
    return NULL;
}

const TkmOpSpec *tkm_find_spec_by_id(const TkmGraph *g, int spec_id) {
    if (spec_id < 0) {
        int idx = -(spec_id + 1);
        if (g && g->custom_ops && idx >= 0 && idx < g->num_custom_ops) {
            return &g->custom_ops[idx];
        }
        return NULL;
    }
    return tkm_find_spec_by_index(spec_id);
}

const TkmOpSpec *tkm_find_spec_in_graph(const TkmGraph *g, const char *dsl_name, int *out_spec_id) {
    if (!dsl_name) return NULL;
    if (g && g->custom_ops) {
        for (int i = 0; i < g->num_custom_ops; i++) {
            if (g->custom_ops[i].dsl_name && !strcmp(g->custom_ops[i].dsl_name, dsl_name)) {
                if (out_spec_id) *out_spec_id = -(i + 1);
                return &g->custom_ops[i];
            }
        }
    }
    const TkmOpSpec *s = tkm_find_spec_by_name(dsl_name);
    if (s && out_spec_id) *out_spec_id = tkm_get_spec_index(s);
    return s;
}

/* =========================================================================
   PART 2: Contributor Peephole Fusion Rule Table (4 Rules!)
   ========================================================================= */
static int trace_fc_chain(const TkmGraph *g, int end_id, int *out_fc_id, int *chain_nodes, int *len) {
    int stack[TKM_MAX_CHAIN], cnt = 0, cur = end_id;
    int target_ckpt = (end_id >= 0 && end_id < g->num_nodes) ? g->nodes[end_id].ckpt_id : 0;
    while (cur >= 0 && cnt < TKM_MAX_CHAIN) {
        const TkmNode *n = &g->nodes[cur];
        if (n->dead || n->users != 1 || n->ckpt_id != target_ckpt) return 0;
        if (n->op == OP_FC) {
            *out_fc_id = cur;
            *len = cnt;
            for (int i = 0; i < cnt; i++) chain_nodes[i] = stack[cnt - 1 - i];
            return 1;
        }
        if (n->in1 >= 0 || n->in2 >= 0 || (n->cat != CAT_FLUID && n->op != OP_QKNORM)) return 0;
        stack[cnt++] = cur;
        cur = n->in0;
    }
    return 0;
}

static void kill_chain_exclude(TkmGraph *g, int end_id, int stop_id) {
    int cur = end_id;
    while (cur >= 0 && cur != stop_id) {
        g->nodes[cur].dead = 1;
        cur = g->nodes[cur].in0;
    }
}

/* --- Rule 1: Generalized 2-Way Twin-Branch Horizontal GEMM + Dual-Register Fusion --- */
static int match_twin_branch_rule(const TkmGraph *g, int nid) {
    const TkmNode *n = &g->nodes[nid];
    int is_twin_merge = (n->op == OP_MUL);
    if (!is_twin_merge && n->op == OP_USER_FLUID) {
        const TkmOpSpec *sp = tkm_find_spec_for_node(g, n);
        if (sp && sp->num_inputs == 2 && n->in2 < 0) is_twin_merge = 1;
    }
    if (!is_twin_merge || n->in0 < 0 || n->in1 < 0) return 0;
    int l_fc = -1, r_fc = -1, l_c[TKM_MAX_CHAIN], r_c[TKM_MAX_CHAIN], ll = 0, rl = 0;
    if (trace_fc_chain(g, n->in0, &l_fc, l_c, &ll) &&
        trace_fc_chain(g, n->in1, &r_fc, r_c, &rl)) {
        /* Twin epilogues replay pointwise operations only. */
        for (int j = 0; j < ll; ++j) if (g->nodes[l_c[j]].op == OP_QKNORM) return 0;
        for (int j = 0; j < rl; ++j) if (g->nodes[r_c[j]].op == OP_QKNORM) return 0;
        if (g->nodes[l_fc].tie_nid >= 0 || g->nodes[r_fc].tie_nid >= 0 ||
            g->nodes[l_fc].tie_target[0] || g->nodes[r_fc].tie_target[0]) return 0;
        if (g->nodes[l_fc].quant_type != g->nodes[r_fc].quant_type ||
            g->nodes[l_fc].quant_group_size != g->nodes[r_fc].quant_group_size ||
            g->nodes[l_fc].lora_r != g->nodes[r_fc].lora_r ||
            g->nodes[l_fc].lora_alpha != g->nodes[r_fc].lora_alpha) return 0;
        if (g->nodes[l_fc].ckpt_id != n->ckpt_id || g->nodes[r_fc].ckpt_id != n->ckpt_id) return 0;
        return (g->nodes[l_fc].in0 == g->nodes[r_fc].in0 &&
                g->nodes[l_fc].c_out == g->nodes[r_fc].c_out &&
                (g->nodes[l_fc].c_out % 2) == 0);
    }
    return 0;
}

extern int tkm_core_diag_printf(const char *fmt, ...);

static void apply_twin_branch_rule(TkmGraph *g, int nid) {
    TkmNode *n = &g->nodes[nid];
    int l_fc = -1, r_fc = -1;
    trace_fc_chain(g, n->in0, &l_fc, n->left_nodes,  &n->left_len);
    trace_fc_chain(g, n->in1, &r_fc, n->right_nodes, &n->right_len);

    TkmNode *fc0 = &g->nodes[l_fc];
    int src_in = fc0->in0, half_c = fc0->c_out;
    tkm_core_diag_printf("  [Rule Hit: Horizontal Twin-Branch Merge] #%d + #%d -> 1x GEMM(%d) + Dual-Track Kernel\n",
                         l_fc, r_fc, half_c * 2);

    kill_chain_exclude(g, n->in0, src_in);
    kill_chain_exclude(g, n->in1, src_in);
    fc0->dead = 0;
    fc0->op = OP_FC_TWIN_FUSED;
    fc0->cat = CAT_ANCHOR;
    fc0->c_out = half_c * 2;
    fc0->orig_fc_ids[0] = l_fc;
    fc0->orig_fc_ids[1] = r_fc;
    fc0->orig_fc_ids[2] = -1;
    snprintf(fc0->tag, sizeof(fc0->tag), "twin_gemm2x_%d", fc0->id);

    n->in0 = fc0->id; n->in1 = -1; n->c_out = half_c;
}

/* --- Rule 2: 3-Way GQA QKV + Optional QKNorm + RoPE Horizontal Merge --- */
/* The prep emitter implements exactly Bias? -> QKNorm? -> RoPE? on Q/K,
   and Bias? on V. Leave all other chains intact for ordinary codegen. */
static int qkv_chain_supported(const TkmGraph *g, int fc, const int *chain, int len,
                               int hd, int is_v, const TkmNode **norm, const TkmNode **rope) {
    /* Prep uses the FC bias flag. An explicit Bias after a biasless FC
       owns a separate parameter and must survive as an ordinary operation. */
    int has_bias = len > 0 && g->nodes[chain[0]].op == OP_BIAS;
    if (has_bias != (g->nodes[fc].no_bias == 0)) return 0;
    int i = has_bias;
    if (is_v) return i == len;
    if (i < len && g->nodes[chain[i]].op == OP_QKNORM) {
        *norm = &g->nodes[chain[i++]];
        if ((*norm)->head_dim != hd || (hd != 64 && hd != 128)) return 0;
    }
    if (i < len && g->nodes[chain[i]].op == OP_ROPE) {
        *rope = &g->nodes[chain[i++]];
        if ((*rope)->head_dim != hd) return 0;
    }
    return i == len;
}

/* QKV prep stores one RoPE configuration for both branches. */
static int qkv_rope_matches(const TkmNode *q, const TkmNode *k) {
    if (!q || !k) return q == k;
    return q->rope_theta == k->rope_theta &&
           q->rope_scale == k->rope_scale &&
           q->rope_low_freq_factor == k->rope_low_freq_factor &&
           q->rope_high_freq_factor == k->rope_high_freq_factor &&
           q->rope_original_context_length == k->rope_original_context_length &&
           q->rope_2d == k->rope_2d &&
           memcmp(q->mrope_sections, k->mrope_sections, sizeof(q->mrope_sections)) == 0;
}

static int match_qkv_3way_rule(const TkmGraph *g, int nid) {
    const TkmNode *n = &g->nodes[nid];
    if (n->op != OP_GQA_ATTN || n->in0 < 0 || n->in1 < 0 || n->in2 < 0) return 0;
    int qf = -1, kf = -1, vf = -1, qc[TKM_MAX_CHAIN], kc[TKM_MAX_CHAIN], vc[TKM_MAX_CHAIN], ql, kl, vl;
    if (trace_fc_chain(g, n->in0, &qf, qc, &ql) &&
        trace_fc_chain(g, n->in1, &kf, kc, &kl) &&
        trace_fc_chain(g, n->in2, &vf, vc, &vl)) {
        const TkmNode *qn = NULL, *kn = NULL, *qr = NULL, *kr = NULL;
        if (!qkv_chain_supported(g, qf, qc, ql, n->head_dim, 0, &qn, &qr) ||
            !qkv_chain_supported(g, kf, kc, kl, n->head_dim, 0, &kn, &kr) ||
            !qkv_chain_supported(g, vf, vc, vl, n->head_dim, 1, NULL, NULL) ||
            (qn == NULL) != (kn == NULL) || (qn && qn->fval != kn->fval) ||
            !qkv_rope_matches(qr, kr)) return 0;
        if (g->nodes[qf].tie_nid >= 0 || g->nodes[kf].tie_nid >= 0 || g->nodes[vf].tie_nid >= 0 ||
            g->nodes[qf].tie_target[0] || g->nodes[kf].tie_target[0] || g->nodes[vf].tie_target[0]) return 0;
        if (g->nodes[qf].no_bias != g->nodes[kf].no_bias || g->nodes[kf].no_bias != g->nodes[vf].no_bias) return 0;
        if (g->nodes[qf].quant_type != g->nodes[kf].quant_type || g->nodes[kf].quant_type != g->nodes[vf].quant_type ||
            g->nodes[qf].quant_group_size != g->nodes[kf].quant_group_size || g->nodes[kf].quant_group_size != g->nodes[vf].quant_group_size ||
            g->nodes[qf].lora_r != g->nodes[kf].lora_r || g->nodes[kf].lora_r != g->nodes[vf].lora_r ||
            g->nodes[qf].lora_alpha != g->nodes[kf].lora_alpha || g->nodes[kf].lora_alpha != g->nodes[vf].lora_alpha) return 0;
        if ((g->nodes[qf].c_out % 2) != 0 || (g->nodes[kf].c_out % 2) != 0 || (g->nodes[vf].c_out % 2) != 0)
            return 0;
        if (g->nodes[qf].ckpt_id != n->ckpt_id || g->nodes[kf].ckpt_id != n->ckpt_id || g->nodes[vf].ckpt_id != n->ckpt_id)
            return 0;
        return (g->nodes[qf].in0 == g->nodes[kf].in0 && g->nodes[kf].in0 == g->nodes[vf].in0);
    }
    return 0;
}

static void apply_qkv_3way_rule(TkmGraph *g, int nid) {
    TkmNode *n = &g->nodes[nid];
    int qf = -1, kf = -1, vf = -1, qc[TKM_MAX_CHAIN], kc[TKM_MAX_CHAIN], vc[TKM_MAX_CHAIN], ql, kl, vl;
    trace_fc_chain(g, n->in0, &qf, qc, &ql);
    trace_fc_chain(g, n->in1, &kf, kc, &kl);
    trace_fc_chain(g, n->in2, &vf, vc, &vl);

    int q_qkn_id = -1, k_qkn_id = -1;
    const TkmNode *q_rope_cfg = NULL;
    for (int m = 0; m < ql; m++) {
        if (g->nodes[qc[m]].op == OP_QKNORM) q_qkn_id = qc[m];
        if (g->nodes[qc[m]].op == OP_ROPE) q_rope_cfg = &g->nodes[qc[m]];
    }
    for (int m = 0; m < kl; m++) {
        if (g->nodes[kc[m]].op == OP_QKNORM) k_qkn_id = kc[m];
    }
    int has_qkn = q_qkn_id >= 0, has_rp = q_rope_cfg != NULL;
    TkmNode rope_cfg_copy;
    if (q_rope_cfg) rope_cfg_copy = *q_rope_cfg;
    const TkmNode *rope_cfg = has_rp ? &rope_cfg_copy : NULL;

    TkmNode *fq = &g->nodes[qf], *fk = &g->nodes[kf], *fv = &g->nodes[vf];
    int tot = fq->c_out + fk->c_out + fv->c_out;
    tkm_core_diag_printf("  [Rule Hit: Horizontal 3-Way GQA QKV%s%s Merge] Q(%d)+K(%d)+V(%d) -> 1x GEMM(%d) + Fused QKV-Prep Kernel\n",
                         has_qkn ? "+QKNorm" : "", has_rp ? "+RoPE" : "", fq->c_out, fk->c_out, fv->c_out, tot);

    int src_in = fq->in0;
    int q_no_bias = fq->no_bias;
    int qb_id = (ql > 0 && g->nodes[qc[0]].op == OP_BIAS) ? qc[0] : -1;
    int kb_id = (kl > 0 && g->nodes[kc[0]].op == OP_BIAS) ? kc[0] : -1;
    int vb_id = (vl > 0 && g->nodes[vc[0]].op == OP_BIAS) ? vc[0] : -1;
    if (!has_qkn && !has_rp && q_no_bias) {
        /* Pure biasless 3-Way QKV GEMM with no QKNorm/RoPE: no QKV-Prep kernel needed! */
        kill_chain_exclude(g, n->in0, src_in);
        kill_chain_exclude(g, n->in1, src_in);
        kill_chain_exclude(g, n->in2, src_in);
        fq->dead = 0; fq->op = OP_FC_QKV_FUSED; fq->cat = CAT_ANCHOR;
        fq->q_c = fq->c_out; fq->k_c = fk->c_out; fq->v_c = fv->c_out;
        fq->c_out = tot;
        fq->orig_fc_ids[0] = qf; fq->orig_fc_ids[1] = kf; fq->orig_fc_ids[2] = vf;
        snprintf(fq->tag, sizeof(fq->tag), "qkv3x_gemm_%d", fq->id);
        n->in0 = fq->id; n->in1 = -1; n->in2 = -1;
        return;
    }

    int prep_nid = (ql > 0) ? qc[0] : tkm_graph_alloc_node(g);
    if (prep_nid == qb_id) {
        int bak = tkm_graph_alloc_node(g);
        g->nodes[bak] = g->nodes[qb_id];
        g->nodes[bak].id = bak;
        g->nodes[bak].dead = 1;
        qb_id = bak;
    }
    if (prep_nid == q_qkn_id) {
        int bak = tkm_graph_alloc_node(g);
        g->nodes[bak] = g->nodes[q_qkn_id];
        g->nodes[bak].id = bak;
        g->nodes[bak].dead = 1;
        q_qkn_id = bak;
    }
    /* Re-bind pointers in case tkm_graph_alloc_node reallocated g->nodes */
    n  = &g->nodes[nid];
    fq = &g->nodes[qf];
    fk = &g->nodes[kf];
    fv = &g->nodes[vf];
    kill_chain_exclude(g, n->in0, src_in);
    kill_chain_exclude(g, n->in1, src_in);
    kill_chain_exclude(g, n->in2, src_in);

    fq->dead = 0; fq->op = OP_FC_QKV_FUSED; fq->cat = CAT_ANCHOR;
    fq->q_c = fq->c_out; fq->k_c = fk->c_out; fq->v_c = fv->c_out;
    fq->c_out = tot;
    fq->orig_fc_ids[0] = qf; fq->orig_fc_ids[1] = kf; fq->orig_fc_ids[2] = vf;

    TkmNode *prep = &g->nodes[prep_nid];
    memset(prep, 0, sizeof(*prep));
    prep->id = prep_nid;
    prep->ckpt_id = n->ckpt_id;
    prep->spec_id = tkm_get_spec_index(tkm_find_spec_by_op(OP_QKNORM));
    prep->plasma_grp = -1; prep->out_buf_id = -1; prep->tie_nid = -1;
    prep->dead = 0;
    prep->op = OP_QKNORM;
    prep->cat = CAT_FLUID;
    prep->in0 = fq->id; prep->in1 = -1; prep->in2 = -1;
    prep->q_c = fq->q_c; prep->k_c = fq->k_c; prep->v_c = fq->v_c;
    prep->c_out = tot;
    prep->no_bias = q_no_bias;
    prep->orig_fc_ids[0] = qf; prep->orig_fc_ids[1] = kf; prep->orig_fc_ids[2] = vf;
    prep->orig_bias_ids[0] = qb_id; prep->orig_bias_ids[1] = kb_id; prep->orig_bias_ids[2] = vb_id;
    prep->left_nodes[0] = q_qkn_id; prep->right_nodes[0] = k_qkn_id;
    prep->q_heads = n->q_heads; prep->kv_heads = n->kv_heads; prep->head_dim = n->head_dim;
    prep->has_qknorm = has_qkn; prep->has_rope = has_rp;
    prep->fval = (q_qkn_id >= 0 && g->nodes[q_qkn_id].fval > 0.0f) ? g->nodes[q_qkn_id].fval : 1e-5f;
    if (rope_cfg) {
        prep->rope_theta = rope_cfg->rope_theta;
        prep->rope_scale = rope_cfg->rope_scale;
        prep->rope_low_freq_factor = rope_cfg->rope_low_freq_factor;
        prep->rope_high_freq_factor = rope_cfg->rope_high_freq_factor;
        prep->rope_original_context_length = rope_cfg->rope_original_context_length;
        prep->mrope_sections[0] = rope_cfg->mrope_sections[0];
        prep->mrope_sections[1] = rope_cfg->mrope_sections[1];
        prep->mrope_sections[2] = rope_cfg->mrope_sections[2];
        prep->rope_2d = rope_cfg->rope_2d;
    }
    snprintf(prep->scope_name, sizeof(prep->scope_name), "%.110s.qkv_prep",
             fq->scope_name[0] ? fq->scope_name : "qkv");
    snprintf(prep->tag, sizeof(prep->tag), "qkv_prep_%d", prep->id);
    snprintf(fq->tag, sizeof(fq->tag), "qkv3x_gemm_%d", fq->id);

    n->in0 = prep->id; n->in1 = -1; n->in2 = -1;
}

/* --- Rule 3: Algebraic Consecutive Scale Folding: Scale(a) -> Scale(b) ==> Scale(a*b) --- */
static int match_scale_fold_rule(const TkmGraph *g, int nid) {
    const TkmNode *n = &g->nodes[nid];
    if (n->op != OP_SCALE || n->in0 < 0) return 0;
    const TkmNode *prev = &g->nodes[n->in0];
    return (!prev->dead && prev->users == 1 && prev->op == OP_SCALE && prev->ckpt_id == n->ckpt_id);
}

static void apply_scale_fold_rule(TkmGraph *g, int nid) {
    TkmNode *n = &g->nodes[nid];
    TkmNode *prev = &g->nodes[n->in0];
    float combined = prev->fval * n->fval;
    tkm_core_diag_printf("  [Rule Hit: Algebraic Scale Fold] #%d(Scale %.3f) * #%d(Scale %.3f) -> Scale(%.4f)\n",
                         prev->id, prev->fval, n->id, n->fval, combined);
    prev->dead = 1;
    n->in0  = prev->in0;
    n->fval = combined;
}

/* --- Rule 4: Dead No-Op Elimination: Drop(0.0) or Scale(1.0) ==> Bypassed! --- */
static int match_noop_elim_rule(const TkmGraph *g, int nid) {
    const TkmNode *n = &g->nodes[nid];
    if (n->op == OP_DROP  && fabsf(n->fval) < 1e-6f) return 1;
    if (n->op == OP_SCALE && fabsf(n->fval - 1.0f) < 1e-6f) return 1;
    return 0;
}

static void apply_noop_elim_rule(TkmGraph *g, int nid) {
    TkmNode *n = &g->nodes[nid];
    tkm_core_diag_printf("  [Rule Hit: Dead No-Op Elimination] Bypassed identity operator #%d(%s)\n", n->id, n->tag);
    int upstream = n->in0;
    n->dead = 1;
    for (int k = nid + 1; k < g->num_nodes; k++) {
        if (g->nodes[k].in0 == nid) g->nodes[k].in0 = upstream;
        if (g->nodes[k].in1 == nid) g->nodes[k].in1 = upstream;
        if (g->nodes[k].in2 == nid) g->nodes[k].in2 = upstream;
    }
}

static const TkmFusionRule TKM_FUSION_RULES[] = {
    { "Horizontal_Twin_Branch_Merge", match_twin_branch_rule, apply_twin_branch_rule },
    { "Horizontal_3Way_QKV_Merge",    match_qkv_3way_rule,    apply_qkv_3way_rule    },
    { "Algebraic_Scale_Fold",         match_scale_fold_rule,  apply_scale_fold_rule  },
    { "Dead_NoOp_Elimination",        match_noop_elim_rule,   apply_noop_elim_rule   }
};

const TkmFusionRule *tkm_get_fusion_rules(int *out_count) {
    *out_count = (int)(sizeof(TKM_FUSION_RULES) / sizeof(TKM_FUSION_RULES[0]));
    return TKM_FUSION_RULES;
}