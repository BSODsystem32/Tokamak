// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/*
 * examples/hf_diffusion.c -- Zero-Python Pure-C HuggingFace Diffusers CLI Runner
 *   Loads multi-folder Diffusers pipelines (CLIP Text Encoder + UNet2DConditionModel / DiT +
 *   AutoencoderKL VAE Decoder) directly from .safetensors, runs captured-CUDA-Graph denoising
 *   (DDIM / DPM-Solver++ 2M / Euler / Rectified Flow), and writes generated PNGs.
 *
 *   Usage:
 *     hf_diffusion.exe --model ./tiny-sd --prompt "a futuristic neon tokamak reactor" \
 *                      --steps 20 --cfg 7.5 --scheduler dpm++ --size 512x512 --low-vram --out out.png
 */
#include "hf_diffusion_common.h"

static void print_diff_usage(const char *prog) {
    printf("Usage: %s --model <diffusers_dir> --prompt \"...\" [options]\n", prog);
    printf("Options:\n");
    printf("  --neg <text>          Negative prompt for Classifier-Free Guidance (default: \"\")\n");
    printf("  --steps <N>           Denoising steps (default: 20)\n");
    printf("  --cfg <scale>         Classifier-Free Guidance scale (default: 7.5; 1.0 = unguided)\n");
    printf("  --scheduler <name>    dpm++ (default for eps/v), ddim, euler, flow\n");
    printf("  --size <WxH>          Output resolution multiple of 64 (default: from config, e.g. 512x512)\n");
    printf("  --seed <uint64>       Deterministic Philox RNG seed (default: 42)\n");
    printf("  --quant <mode>        fp16 (default), w8a16, w4a16\n");
    printf("  --group-size <G>      Quantization group size (default: 64)\n");
    printf("  --lora <path>         Optional PEFT / Diffusers LoRA .safetensors\n");
    printf("  --low-vram            Stage CLIP -> Denoiser -> VAE sequentially for 6 GB GPUs\n");
    printf("  --out <file.png>      Output PNG path (default: generated.png)\n");
}

static TkmDiffusionSchedType parse_sched_name(const char *s, TkmDiffusionPredType ptype) {
    if (!s || !s[0]) {
        return (ptype == TKM_PRED_FLOW_MATCH) ? TKM_SCHED_RECTIFIED_FLOW : TKM_SCHED_DPMSOLVER_2M;
    }
    if (!strcmp(s, "flow") || !strcmp(s, "rf")) return TKM_SCHED_RECTIFIED_FLOW;
    if (!strcmp(s, "ddim"))                     return TKM_SCHED_DDIM;
    if (!strcmp(s, "euler"))                    return TKM_SCHED_EULER_DISCRETE;
    return TKM_SCHED_DPMSOLVER_2M;
}

int main(int argc, char **argv) {
    hf_setup_utf8_console(&argc, &argv);
    const char *model_dir  = NULL;
    const char *prompt     = "a glowing plasma tokamak fusion chamber, cinematic lighting";
    const char *neg_prompt = "";
    const char *sched_str  = NULL;
    const char *quant_str  = NULL;
    const char *lora_path  = NULL;
    const char *out_path   = "generated.png";
    int         steps      = 20;
    float       cfg_scale  = 7.5f;
    int         img_w      = 0, img_h = 0;
    int         group_size = 64;
    int         low_vram   = 0;
    uint64_t    seed       = 42ULL;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc) model_dir = argv[++i];
        else if (!strcmp(argv[i], "--prompt") && i + 1 < argc) prompt = argv[++i];
        else if (!strcmp(argv[i], "--neg") && i + 1 < argc) neg_prompt = argv[++i];
        else if (!strcmp(argv[i], "--steps") && i + 1 < argc) steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cfg") && i + 1 < argc) cfg_scale = strtof(argv[++i], NULL);
        else if (!strcmp(argv[i], "--scheduler") && i + 1 < argc) sched_str = argv[++i];
        else if (!strcmp(argv[i], "--quant") && i + 1 < argc) quant_str = argv[++i];
        else if (!strcmp(argv[i], "--group-size") && i + 1 < argc) group_size = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--lora") && i + 1 < argc) lora_path = argv[++i];
        else if (!strcmp(argv[i], "--low-vram")) low_vram = 1;
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = (uint64_t)strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out_path = argv[++i];
        else if (!strcmp(argv[i], "--size") && i + 1 < argc) {
            const char *sz = argv[++i];
            const char *xp = strchr(sz, 'x');
            if (!xp) xp = strchr(sz, 'X');
            if (xp) {
                img_w = atoi(sz);
                img_h = atoi(xp + 1);
            } else {
                img_w = img_h = atoi(sz);
            }
        } else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            print_diff_usage(argv[0]);
            return 0;
        }
    }

    if (!model_dir) {
        print_diff_usage(argv[0]);
        return 1;
    }
    if ((img_w != 0 && (img_w < HF_DIFF_MIN_IMAGE_DIM || img_w > HF_DIFF_MAX_IMAGE_DIM)) ||
        (img_h != 0 && (img_h < HF_DIFF_MIN_IMAGE_DIM || img_h > HF_DIFF_MAX_IMAGE_DIM))) {
        fprintf(stderr, "[hf_diffusion] --size must be within [%d, %d] (got %dx%d)\n",
                HF_DIFF_MIN_IMAGE_DIM, HF_DIFF_MAX_IMAGE_DIM, img_w, img_h);
        return 1;
    }

    HfDiffusionPipeline pipe;
    double t0 = hf_now_ms();
    if (!hf_diffusion_pipeline_init(&pipe, model_dir, img_w, img_h, quant_str, group_size, lora_path, low_vram)) {
        fprintf(stderr, "[hf_diffusion] Failed to initialize Diffusers pipeline from '%s'\n", model_dir);
        return 1;
    }
    double load_ms = hf_now_ms() - t0;

    TkmDiffusionSchedType sched = parse_sched_name(sched_str, pipe.cfg.pred_type);
    printf("=== [Tokamak v12] HF Diffusers Pure-C Runner (%s, %dx%d, steps=%d, CFG=%.1f, low_vram=%d) ===\n",
           pipe.cfg.is_dit ? "DiT" : "UNet2D", pipe.img_w, pipe.img_h, steps, cfg_scale, low_vram);
    printf("  Pipeline Init: %.1f ms | Prompt: \"%s\"\n", load_ms, prompt);

    TkmImage img = {0};
    double g0 = hf_now_ms();
    if (!hf_diffusion_generate_image(&pipe, prompt, neg_prompt, img_w, img_h,
                                     steps, cfg_scale, sched, seed, &img)) {
        fprintf(stderr, "[hf_diffusion] Image generation failed.\n");
        hf_diffusion_pipeline_free(&pipe);
        return 1;
    }
    double gen_ms = hf_now_ms() - g0;

    if (!tkm_image_save_png(out_path, &img)) {
        fprintf(stderr, "[hf_diffusion] Failed to write PNG '%s'\n", out_path);
        tkm_image_free(&img);
        hf_diffusion_pipeline_free(&pipe);
        return 1;
    }
    printf("  [Done] Generated %dx%d image in %.1f ms -> '%s'\n", img.width, img.height, gen_ms, out_path);

    tkm_image_free(&img);
    hf_diffusion_pipeline_free(&pipe);
    return 0;
}
