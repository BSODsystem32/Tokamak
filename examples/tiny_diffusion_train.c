// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/*
 * examples/tiny_diffusion_train.c -- Zero-Dependency Pure-C Conditional Diffusion & Flow-Matching Trainer
 *   Trains a class-conditioned Rectified-Flow DiT or UNet in a single captured cudaGraphExec_t
 *   on procedural RGB geometric sprites (circles, squares, crosses, rings), supports LoRA/QLoRA,
 *   and renders a multi-class Classifier-Free Guidance (CFG) sample grid directly to PNG!
 *
 *   Usage:
 *     tiny_diffusion_train.exe [--arch dit|unet] [--steps 300] [--sample-steps 25]
 *                              [--cfg 3.0] [--lora 0] [--out diffusion_grid.png]
 */
#include "tkm.h"
#include "tkm_image.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static double now_ms(void) {
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart * 1000.0 / (double)f.QuadPart;
}
#else
#include <time.h>
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}
#endif

/* Synthesize crisp 16x16x3 procedural RGB sprites in [-1, 1] for 4 classes (0..3) */
static void make_procedural_sprite(int cls, uint32_t jitter, float *out_hwc) {
    const int H = 16, W = 16;
    float cx = 7.5f + ((float)((int)(jitter & 3u) - 1) * 0.6f);
    float cy = 7.5f + ((float)((int)((jitter >> 2) & 3u) - 1) * 0.6f);
    static const float pal[4][3] = {
        {  0.95f, -0.65f, -0.55f }, /* 0: Coral Filled Circle */
        { -0.65f,  0.85f,  0.95f }, /* 1: Cyan Square */
        {  0.95f,  0.85f, -0.65f }, /* 2: Gold Plus Cross */
        {  0.55f, -0.55f,  0.95f }  /* 3: Violet Ring */
    };
    const float bg[3] = { -0.85f, -0.85f, -0.80f };
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            float dx = (float)x - cx, dy = (float)y - cy;
            float r  = sqrtf(dx * dx + dy * dy);
            float fg = 0.0f;
            if (cls == 0) {
                fg = fminf(fmaxf(5.2f - r, 0.0f), 1.0f);
            } else if (cls == 1) {
                float m = fmaxf(fabsf(dx), fabsf(dy));
                fg = fminf(fmaxf(4.8f - m, 0.0f), 1.0f);
            } else if (cls == 2) {
                int bar_h = (fabsf(dy) <= 1.6f && fabsf(dx) <= 5.2f);
                int bar_v = (fabsf(dx) <= 1.6f && fabsf(dy) <= 5.2f);
                fg = (bar_h || bar_v) ? 1.0f : 0.0f;
            } else {
                fg = fminf(fmaxf(1.6f - fabsf(r - 4.4f), 0.0f), 1.0f);
            }
            for (int c = 0; c < 3; c++) {
                out_hwc[(y * W + x) * 3 + c] = bg[c] + fg * (pal[cls & 3][c] - bg[c]);
            }
        }
    }
}

/* One-hot class conditioning vector [cond_dim=16]; cls < 0 => unconditional null vector */
static void make_class_cond(int cls, float *out_cond) {
    memset(out_cond, 0, 16 * sizeof(float));
    if (cls >= 0 && cls < 4) {
        for (int k = 0; k < 4; k++) out_cond[cls * 4 + k] = 1.0f;
    }
}

static void print_train_usage(const char *prog) {
    printf("Usage: %s [options]\n", prog);
    printf("Options:\n");
    printf("  --arch <dit|unet>     Denoiser backbone architecture (default: dit)\n");
    printf("  --steps <N>           Training steps in captured cudaGraphExec_t (default: 300)\n");
    printf("  --sample-steps <N>    Rectified-Flow ODE sampling steps (default: 25)\n");
    printf("  --batch <B>           Even training batch size >= 2 (default: 8)\n");
    printf("  --cfg <scale>         Classifier-Free Guidance scale (default: 2.5)\n");
    printf("  --lr <float>          AdamW learning rate (default: 2e-3)\n");
    printf("  --lora <rank>         Optional LoRA rank r > 0 (default: 0 = full fine-tune)\n");
    printf("  --out <file.png>      Output PNG sample grid path (default: diffusion_grid.png)\n");
    printf("  --save-st <file>      Optional .safetensors checkpoint export path\n");
}

int main(int argc, char **argv) {
    const char *arch    = "dit";
    const char *out_png = "diffusion_grid.png";
    const char *save_st = NULL;
    int   steps         = 300;
    int   sample_steps  = 25;
    int   batch_sz      = 8;
    int   lora_r        = 0;
    float cfg_scale     = 2.5f;
    float lr            = 2e-3f;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            print_train_usage(argv[0]);
            return 0;
        } else if (!strcmp(argv[i], "--arch") && i + 1 < argc) arch = argv[++i];
        else if (!strcmp(argv[i], "--steps") && i + 1 < argc) steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--sample-steps") && i + 1 < argc) sample_steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--batch") && i + 1 < argc) batch_sz = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--lora") && i + 1 < argc) lora_r = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cfg") && i + 1 < argc) cfg_scale = strtof(argv[++i], NULL);
        else if (!strcmp(argv[i], "--lr") && i + 1 < argc) lr = strtof(argv[++i], NULL);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out_png = argv[++i];
        else if (!strcmp(argv[i], "--save-st") && i + 1 < argc) save_st = argv[++i];
    }
    if (batch_sz < 2 || (batch_sz % 2) != 0) batch_sz = 8;

    char dsl[4096];
    char lora_line[64] = "";
    if (lora_r > 0) snprintf(lora_line, sizeof(lora_line), "lora: r=%d, alpha=%d\n", lora_r, lora_r * 2);

    if (!strcmp(arch, "unet")) {
        snprintf(dsl, sizeof(dsl),
            "input: 16x16x3\n"
            "prng: pcg32\n"
            "%s"
            "optimizer: AdamW(beta1=0.9, beta2=0.99, wd=0.01, grad_clip=1.0, init_scale=1.0)\n"
            "flow:\n"
            "  t_raw: @input -> TimeEmbed(32, 10000) -> FC(64) -> SiLU -> FC(64)\n"
            "  c_raw: @input -> CondInput(16) -> FC(64) -> SiLU -> FC(64)\n"
            "  temb:  { a: @t_raw, b: @c_raw } -> Add\n"
            "  cin:   @input -> Conv(c=64, k=3, s=1, p=1)\n"
            "  d0:    { h: GroupNorm(8, 1e-5) -> SiLU -> Conv(c=64, k=3, s=1, p=1), t: @temb -> SiLU -> FC(64) } -> Add\n"
            "  ds:    Conv(c=128, k=3, s=2, p=1)\n"
            "  mid:   { h: GroupNorm(8, 1e-5) -> SiLU -> Conv(c=128, k=3, s=1, p=1), t: @temb -> SiLU -> FC(128) } -> Add\n"
            "  matt:  { b: GroupNorm(8, 1e-5) -> { q: FC(128), k: FC(128), v: FC(128) } -> GQA(q=2, kv=2, d=64, causal=false) -> FC(128), s: Identity } -> Add\n"
            "  up:    Upsample2D(2, mode=nearest) -> Conv(c=64, k=3, s=1, p=1)\n"
            "  u0:    { cur: Identity, skip: @d0 } -> Concat -> Conv(c=64, k=3, s=1, p=1)\n"
            "  out:   GroupNorm(8, 1e-5) -> SiLU -> Conv(c=3, k=3, s=1, p=1) -> MSELoss\n",
            lora_line);
    } else {
        snprintf(dsl, sizeof(dsl),
            "input: 16x16x3\n"
            "prng: pcg32\n"
            "%s"
            "optimizer: AdamW(beta1=0.9, beta2=0.99, wd=0.01, grad_clip=1.0, init_scale=1.0)\n"
            "flow:\n"
            "  t_raw: @input -> TimeEmbed(32, 10000) -> FC(64) -> SiLU -> FC(64)\n"
            "  c_raw: @input -> CondInput(16) -> FC(64) -> SiLU -> FC(64)\n"
            "  temb:  { a: @t_raw, b: @c_raw } -> Add\n"
            "  patch: @input -> Conv(c=64, k=2, s=2, p=0) -> PosEmbed2D(grid=8, mode=bilinear)\n"
            "  blk x 3: {\n"
            "    cur_x: Identity\n"
            "    msa_g: { sub: { x: Identity, mod: @temb -> SiLU -> FC(128) } -> AdaLN(1e-6) -> { q: FC(64)->RoPE(d=64, mode=2d), k: FC(64)->RoPE(d=64, mode=2d), v: FC(64) } -> GQA(q=1, kv=1, d=64, causal=false) -> FC(64), g: @temb -> SiLU -> FC(64) } -> Mul\n"
            "    p_a:   { a: @cur_x, b: Identity } -> Add\n"
            "    mlp_g: { sub: { x: Identity, mod: @temb -> SiLU -> FC(128) } -> AdaLN(1e-6) -> { gate: FC(128, bias=false)->SiLU, up: FC(128, bias=false) } -> Mul -> FC(64), g: @temb -> SiLU -> FC(64) } -> Mul\n"
            "    p_m:   { a: @p_a, b: Identity } -> Add\n"
            "  }\n"
            "  head: { x: Identity, mod: @temb -> SiLU -> FC(128) } -> AdaLN(1e-6) -> FC(12) -> Unpatchify(2) -> MSELoss\n",
            lora_line);
    }

    printf("=== [Tokamak v12] Pure-C Conditional Rectified-Flow Trainer (%s, B=%d, steps=%d) ===\n",
           arch, batch_sz, steps);
    TkmRuntime *rt = tkm_load_string(dsl, batch_sz);
    if (!rt) return 1;

    const int L = 16 * 16 * 3;
    float *h_clean = (float*)malloc((size_t)batch_sz * (size_t)L * sizeof(float));
    float *h_cond  = (float*)malloc((size_t)batch_sz * 16u * sizeof(float));

    TkmDiffusionCfg dcfg = tkm_diffusion_cfg_default();
    dcfg.sched_type = TKM_SCHED_RECTIFIED_FLOW;
    dcfg.pred_type  = TKM_PRED_FLOW_MATCH;
    dcfg.seed       = 20261211ULL;

    double t0 = now_ms();
    float loss_ema = 0.0f;
    for (int s = 0; s < steps; s++) {
        for (int b = 0; b < batch_sz; b++) {
            uint32_t h = (uint32_t)(s * 131u + b * 17u);
            int cls = (s + b) & 3;
            make_procedural_sprite(cls, h, h_clean + (size_t)b * (size_t)L);
            /* 15% unconditional dropout for Classifier-Free Guidance training */
            int drop_uncond = (((s * 7 + b * 3) % 7) == 0);
            make_class_cond(drop_uncond ? -1 : cls, h_cond + (size_t)b * 16u);
        }
        tkm_runtime_set_cond_vector(rt, h_cond, 16);
        float loss = tkm_runtime_step_diffusion(rt, h_clean, &dcfg, lr);
        loss_ema = (s == 0) ? loss : (0.92f * loss_ema + 0.08f * loss);
        if (s == 0 || (s + 1) % 50 == 0 || s + 1 == steps) {
            printf("  [Step %4d/%4d] Flow-MSE Loss: %.5f (EMA: %.5f)\n", s + 1, steps, loss, loss_ema);
        }
    }
    double train_ms = now_ms() - t0;
    printf("  [Train Done] %d steps in %.1f ms (%.3f ms/step)\n",
           steps, train_ms, steps > 0 ? (train_ms / (double)steps) : 0.0);

    if (save_st) {
        tkm_save_safetensors(rt, save_st);
        printf("  [Saved] Exported model weights to '%s'\n", save_st);
    }

    /* Sample 4 classes in parallel using CFG if batch_sz == 8 ([uncond 0..3, cond 0..3]) */
    int n_gen = batch_sz / 2;
    if (n_gen > 4) n_gen = 4;
    for (int b = 0; b < batch_sz; b++) {
        if (b < batch_sz / 2) make_class_cond(-1, h_cond + (size_t)b * 16u);
        else                  make_class_cond((b - batch_sz / 2) & 3, h_cond + (size_t)b * 16u);
    }
    tkm_runtime_set_cond_vector(rt, h_cond, 16);

    TkmDiffusionCfg scfg = tkm_diffusion_cfg_default();
    scfg.sched_type      = TKM_SCHED_RECTIFIED_FLOW;
    scfg.pred_type       = TKM_PRED_FLOW_MATCH;
    scfg.num_infer_steps = sample_steps;
    scfg.guidance_scale  = cfg_scale;
    scfg.seed            = 7777ULL;

    int B_lat = (cfg_scale > 1.0001f) ? (batch_sz / 2) : batch_sz;
    float *h_samples = (float*)calloc((size_t)B_lat * (size_t)L, sizeof(float));
    double s0 = now_ms();
    tkm_runtime_sample_diffusion(rt, &scfg, NULL, h_samples, (size_t)B_lat * (size_t)L);
    double samp_ms = now_ms() - s0;

    /* Tile generated 16x16 samples upscaled 4x (64x64 per tile) into a horizontal PNG strip */
    const int scale_px = 4, tile_w = 16 * scale_px, tile_h = 16 * scale_px;
    int grid_w = n_gen * tile_w, grid_h = tile_h;
    float *grid_nhwc = (float*)calloc((size_t)grid_w * (size_t)grid_h * 3u, sizeof(float));
    for (int g = 0; g < n_gen; g++) {
        const float *src = h_samples + (size_t)g * (size_t)L;
        for (int ty = 0; ty < tile_h; ty++) {
            int sy = ty / scale_px;
            for (int tx = 0; tx < tile_w; tx++) {
                int sx = tx / scale_px;
                int gx = g * tile_w + tx;
                for (int c = 0; c < 3; c++) {
                    grid_nhwc[((size_t)ty * (size_t)grid_w + (size_t)gx) * 3u + (size_t)c] =
                        src[(sy * 16 + sx) * 3 + c];
                }
            }
        }
    }
    TkmImage out_img = {0};
    if (tkm_image_from_float_nhwc(grid_nhwc, grid_w, grid_h, NULL, NULL, &out_img)) {
        if (tkm_image_save_png(out_png, &out_img)) {
            printf("  [Sampled] %d steps (CFG=%.2f) in %.2f ms -> wrote %dx%d PNG '%s'\n",
                   sample_steps, cfg_scale, samp_ms, grid_w, grid_h, out_png);
        }
        tkm_image_free(&out_img);
    }

    free(grid_nhwc);
    free(h_samples);
    free(h_cond);
    free(h_clean);
    tkm_runtime_free(rt);
    return 0;
}
