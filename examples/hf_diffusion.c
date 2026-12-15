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
    printf("  --tiled-vae           Decode/encode high-res latents via 64x64 feathered VAE tiles\n");
    printf("  --vae-tile <px>       Tiled VAE tile size in pixels (default: 512)\n");
    printf("  --init-image <path>   Initial image (PNG/JPEG/BMP/PPM) for Img2Img / Inpainting\n");
    printf("  --mask <path>         Optional mask image (white=inpaint, black=keep) for Inpainting\n");
    printf("  --strength <0..1>     Img2Img denoising strength (default: 0.75 for img2img, 1.0 for inpaint)\n");
    printf("  --batch <N>           Parallel GPU batch count (1..16, default: 1)\n");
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
    const char *init_path  = NULL;
    const char *mask_path  = NULL;
    const char *out_path   = "generated.png";
    int         steps      = 20;
    float       cfg_scale  = 7.5f;
    float       strength   = -1.0f;
    int         batch_cnt  = 1;
    int         img_w      = 0, img_h = 0;
    int         group_size = 64;
    int         low_vram   = 0;
    int         tiled_vae  = 0;
    int         vae_tile_px = 512;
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
        else if (!strcmp(argv[i], "--tiled-vae")) tiled_vae = 1;
        else if (!strcmp(argv[i], "--vae-tile") && i + 1 < argc) { vae_tile_px = atoi(argv[++i]); tiled_vae = 1; }
        else if (!strcmp(argv[i], "--init-image") && i + 1 < argc) init_path = argv[++i];
        else if (!strcmp(argv[i], "--mask") && i + 1 < argc) mask_path = argv[++i];
        else if (!strcmp(argv[i], "--strength") && i + 1 < argc) strength = strtof(argv[++i], NULL);
        else if (!strcmp(argv[i], "--batch") && i + 1 < argc) batch_cnt = atoi(argv[++i]);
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
    if (tiled_vae) {
        pipe.tiled_vae    = 1;
        pipe.vae_tile_lat = (vae_tile_px >= 128) ? (vae_tile_px / 8) : 64;
    }
    double load_ms = hf_now_ms() - t0;

    if (batch_cnt < 1)  batch_cnt = 1;
    if (batch_cnt > 16) batch_cnt = 16;

    TkmImage init_img = {0}, mask_img = {0};
    int has_init = 0, has_mask = 0;
    if (init_path) {
        if (!tkm_image_load_file(init_path, &init_img)) {
            fprintf(stderr, "[hf_diffusion] Failed to load --init-image '%s'\n", init_path);
            hf_diffusion_pipeline_free(&pipe);
            return 1;
        }
        has_init = 1;
    }
    if (mask_path) {
        if (!has_init) {
            fprintf(stderr, "[hf_diffusion] --mask requires --init-image\n");
            hf_diffusion_pipeline_free(&pipe);
            return 1;
        }
        if (!tkm_image_load_file(mask_path, &mask_img)) {
            fprintf(stderr, "[hf_diffusion] Failed to load --mask '%s'\n", mask_path);
            tkm_image_free(&init_img);
            hf_diffusion_pipeline_free(&pipe);
            return 1;
        }
        has_mask = 1;
    }
    if (strength < 0.0f) {
        strength = (has_init && !has_mask) ? 0.75f : 1.0f;
    }

    TkmDiffusionSchedType sched = parse_sched_name(sched_str, pipe.cfg.pred_type);
    printf("=== [Tokamak v12] HF Diffusers Pure-C Runner (%s, %dx%d, steps=%d, CFG=%.1f, batch=%d, low_vram=%d) ===\n",
           pipe.cfg.is_dit ? "DiT" : "UNet2D", pipe.img_w, pipe.img_h, steps, cfg_scale, batch_cnt, low_vram);
    printf("  Pipeline Init: %.1f ms | Mode: %s | Prompt: \"%s\"\n",
           load_ms, has_mask ? "Inpainting" : (has_init ? "Img2Img" : "Text2Img"), prompt);

    TkmImage *imgs = (TkmImage*)calloc((size_t)batch_cnt, sizeof(TkmImage));
    double g0 = hf_now_ms();
    int ok_gen = imgs && hf_diffusion_generate_images_ex(
        &pipe, prompt, neg_prompt, img_w, img_h, steps, cfg_scale, sched, seed,
        has_init ? &init_img : NULL, has_mask ? &mask_img : NULL, strength, batch_cnt, imgs);
    double gen_ms = hf_now_ms() - g0;
    if (has_init) tkm_image_free(&init_img);
    if (has_mask) tkm_image_free(&mask_img);

    if (!ok_gen) {
        fprintf(stderr, "[hf_diffusion] Image generation failed.\n");
        free(imgs);
        hf_diffusion_pipeline_free(&pipe);
        return 1;
    }

    for (int b = 0; b < batch_cnt; b++) {
        char cur_out[768];
        if (batch_cnt == 1) {
            snprintf(cur_out, sizeof(cur_out), "%s", out_path);
        } else {
            const char *dot = strrchr(out_path, '.');
            if (dot) {
                size_t pfx = (size_t)(dot - out_path);
                if (pfx > sizeof(cur_out) - 32) pfx = sizeof(cur_out) - 32;
                memcpy(cur_out, out_path, pfx);
                snprintf(cur_out + pfx, sizeof(cur_out) - pfx, "_%d%s", b, dot);
            } else {
                snprintf(cur_out, sizeof(cur_out), "%s_%d.png", out_path, b);
            }
        }
        if (!tkm_image_save_png(cur_out, &imgs[b])) {
            fprintf(stderr, "[hf_diffusion] Failed to write PNG '%s'\n", cur_out);
            for (int k = b; k < batch_cnt; k++) tkm_image_free(&imgs[k]);
            free(imgs);
            hf_diffusion_pipeline_free(&pipe);
            return 1;
        }
        printf("  [Done %d/%d] Generated %dx%d image (total %.1f ms) -> '%s'\n",
               b + 1, batch_cnt, imgs[b].width, imgs[b].height, gen_ms, cur_out);
        tkm_image_free(&imgs[b]);
    }
    free(imgs);
    hf_diffusion_pipeline_free(&pipe);
    return 0;
}
