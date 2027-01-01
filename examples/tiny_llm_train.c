// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/*
 * examples/tiny_llm_train.c -- End-to-End Pure-C Tiny-Llama Pre-Training, Resume & Generation
 *   Demonstrates Tokamak's zero-Python LLM lifecycle through the pure C ABI:
 *     1. Reads any .txt corpus (or falls back to an embedded systems/Shakespeare corpus)
 *     2. Supports Byte-level (vocab=256) or HuggingFace BPE (--tokenizer tokenizer.json)
 *     3. Trains Tiny-Llama with In-Graph AdamW + Dynamic Loss Scaling + Cosine LR
 *     4. Exports / resumes lossless .safetensors checkpoints (--save / --resume)
 *     5. Switches directly into Stateful KV-Cache + In-Graph GPU Sampling to generate text
 */
#include "tkm.h"
#include "tkm_tokenizer.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shellapi.h>
#pragma comment(lib, "shell32.lib")
static double tl_now_ms(void) {
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart * 1000.0 / (double)freq.QuadPart;
}
static void tl_setup_utf8(int *io_argc, char ***io_argv) {
    SetConsoleOutputCP(65001);
    SetConsoleCP(65001);
    int wargc = 0;
    LPWSTR *wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
    if (wargv && wargc > 0) {
        char **u8_argv = (char**)malloc((size_t)(wargc + 1) * sizeof(char*));
        if (u8_argv) {
            for (int i = 0; i < wargc; i++) {
                int n = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, NULL, 0, NULL, NULL);
                u8_argv[i] = (char*)malloc((size_t)(n > 0 ? n : 1));
                if (n > 0) WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, u8_argv[i], n, NULL, NULL);
                else u8_argv[i][0] = '\0';
            }
            u8_argv[wargc] = NULL;
            *io_argc = wargc;
            *io_argv = u8_argv;
        }
        LocalFree(wargv);
    }
}
#else
#include <time.h>
static double tl_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}
static void tl_setup_utf8(int *io_argc, char ***io_argv) {
    (void)io_argc; (void)io_argv;
}
#endif

static const char *FALLBACK_CORPUS =
    "TOKAMAK PURE C JIT COMPILER:\n"
    "First principles endure: write clean math, fuse memory traffic into registers, "
    "and capture the entire forward, backward, and AdamW step inside a single CUDA Graph.\n"
    "To be, or not to be, that is the question:\n"
    "Whether 'tis nobler in the mind to suffer the slings and arrows of outrageous frameworks,\n"
    "Or to take arms against a sea of Python wrappers, and by compiling end them.\n"
    "In Tokamak, every activation flows through half2 registers, every GQA head tiles in Tensor Cores, "
    "and every token decodes from a stateful KV-Cache without touching host logits.\n";

static char *load_corpus_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    char *buf = (char*)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return NULL; }
    buf[sz] = '\0';
    fclose(f);
    if (out_len) *out_len = (size_t)sz;
    return buf;
}

static char *build_tiny_llama_dsl(int seq_len, int vocab_size, int dim, int layers) {
    char *dsl = (char*)malloc(4096);
    if (!dsl) return NULL;
    int q_heads  = (dim >= 256) ? (dim / 64) : 2;
    int kv_heads = (q_heads >= 2) ? (q_heads / 2) : 1;
    int hd       = dim / q_heads;
    int ffn_dim  = dim * 2;

    snprintf(dsl, 4096,
        "input: tokens %d\n"
        "prng: pcg32\n"
        "optimizer: AdamW(beta1=0.9, beta2=0.95, wd=0.01, grad_clip=1.0, loss_scale=dynamic)\n\n"
        "flow:\n"
        "  embed: Embedding(vocab=%d, dim=%d)\n\n"
        "  layer x %d: {\n"
        "    attn: {\n"
        "      branch: RMSNorm(1e-5) -> {\n"
        "        q: FC(%d, bias=false) -> RoPE(theta=10000)\n"
        "        k: FC(%d, bias=false) -> RoPE(theta=10000)\n"
        "        v: FC(%d, bias=false)\n"
        "      } -> GQA(q=%d, kv=%d, d=%d, causal=true) -> FC(%d, bias=false)\n"
        "      skip: Identity\n"
        "    } -> Add\n\n"
        "    ffn: {\n"
        "      branch: RMSNorm(1e-5) -> {\n"
        "        gate: FC(%d, bias=false) -> SiLU\n"
        "        up: FC(%d, bias=false)\n"
        "      } -> Mul -> FC(%d, bias=false)\n"
        "      skip: Identity\n"
        "    } -> Add\n"
        "  }\n\n"
        "  norm: RMSNorm(1e-5)\n"
        "  head: FC(%d, tie=embed, bias=false) -> SoftmaxCE\n",
        seq_len, vocab_size, dim, layers,
        q_heads * hd, kv_heads * hd, kv_heads * hd,
        q_heads, kv_heads, hd, dim,
        ffn_dim, ffn_dim, dim, vocab_size);
    return dsl;
}

static float cosine_lr(int step, int total_steps, int warmup_steps, float peak_lr, float min_lr) {
    if (warmup_steps > 0 && step < warmup_steps) {
        return peak_lr * ((float)(step + 1) / (float)warmup_steps);
    }
    if (total_steps <= warmup_steps) return peak_lr;
    float prog = (float)(step - warmup_steps) / (float)(total_steps - warmup_steps);
    if (prog > 1.0f) prog = 1.0f;
    float c = 0.5f * (1.0f + cosf(3.14159265358979323846f * prog));
    return min_lr + (peak_lr - min_lr) * c;
}

static uint32_t xorshift_u32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static void print_usage(const char *prog) {
    printf("Usage: %s [options]\n"
           "Options:\n"
           "  --data <file.txt>         Training text file (default: built-in embedded corpus)\n"
           "  --tokenizer <tok.json>    Optional HuggingFace BPE tokenizer.json (default: Byte-level 256)\n"
           "  --tkm <model.tkm>         Optional .tkm model path (used in Byte-level default mode)\n"
           "  --seq <N>                 Context window for training (default: 64)\n"
           "  --dim <N>                 Model hidden dimension (default: 256)\n"
           "  --layers <N>              Transformer block count (default: 4)\n"
           "  --batch <B>               Batch size (default: 8)\n"
           "  --steps <N>               Training steps (default: 100)\n"
           "  --lr <float>              Peak AdamW learning rate (default: 3e-3)\n"
           "  --warmup <N>              LR warmup steps (default: 10)\n"
           "  --save <out.safetensors>  Save trained checkpoint as .safetensors\n"
           "  --resume <in.safetensors> Load existing .safetensors checkpoint before training/eval\n"
           "  --bench-train            Time byte training with explicit --tkm and skip generation\n"
           "  --eval-only               Skip training and jump straight to KV-Cache generation\n"
           "  --prompt <text>           Generation seed prompt (default: \"TOKAMAK \")\n"
           "  --max-tokens <N>          Tokens to generate after training (default: 120)\n"
           "  --temp <float>            Sampling temperature; <= 0 for greedy (default: 0.5)\n"
           "  --top-k <int>             Top-k sampling cutoff (default: 16)\n"
           "  --top-p <float>           Top-p nucleus cutoff (default: 0.9)\n"
           "  --seed <uint64>           Sampler RNG seed (default: 42)\n", prog);
}

/* Validate both host buffer sizes before the new benchmark path stages
   byte windows. A matching input size alone says nothing about label count. */
static TkmRuntime *load_byte_benchmark(const char *path, int batch_size) {
    size_t size = 0;
    char *text = load_corpus_file(path, &size);
    if (!text) return NULL;
    TkmGraph *graph = (TkmGraph *)calloc(1, sizeof(TkmGraph));
    char error[512] = {0};
    if (!graph || strlen(text) != size ||
        !tkm_parse_dsl_safe(graph, text, batch_size, error, sizeof(error))) {
        free(graph);
        free(text);
        return NULL;
    }
    free(text);
    int valid = graph->num_nodes > 2 && graph->nodes[0].is_token_input &&
                graph->nodes[0].H == 1 && graph->nodes[0].W == 64 && graph->nodes[0].C == 1 &&
                graph->nodes[1].op == OP_EMBEDDING && graph->nodes[1].vocab_size == 256 &&
                tkm_optimize_and_bind_safe(graph, error, sizeof(error));
    int loss = -1, last = 0;
    for (int i = 1; valid && i < graph->num_nodes; ++i) {
        const TkmNode *node = &graph->nodes[i];
        if (node->dead) continue;
        last = i;
        if (node->op == OP_SOFTMAX_CE) {
            if (loss >= 0 || node->in0 < 0 || node->in0 >= i) {
                valid = 0;
                break;
            }
            const TkmNode *head = &graph->nodes[node->in0];
            valid = head->H == 1 && head->W == 64 && head->C == 256;
            loss = i;
        } else if (node->op == OP_SOFTMAX_FOCAL || node->op == OP_SOFTMAX_MSE ||
                   node->op == OP_MSE_LOSS) {
            valid = 0;
        }
    }
    TkmRuntime *rt = NULL;
    if (valid && loss == last) {
        tkm_plan_memory_ex(graph, 1);
        char *code = tkm_codegen_cuda_string(graph);
        if (code) rt = tkm_runtime_ignite(graph, code);
        tkm_free_string(code);
    }
    tkm_graph_free(graph);
    free(graph);
    return rt;
}

int main(int argc, char **argv) {
    tl_setup_utf8(&argc, &argv);

    const char *data_path   = NULL;
    const char *tok_path    = NULL;
    const char *tkm_path    = NULL;
    const char *save_path   = NULL;
    const char *resume_path = NULL;
    const char *prompt_str  = "TOKAMAK ";
    int seq_len             = 64;
    int dim                 = 256;
    int layers              = 4;
    int batch_size          = 8;
    int steps               = 100;
    int warmup              = 10;
    int eval_only           = 0;
    int bench_train         = 0;
    int max_gen_tokens      = 120;
    float peak_lr           = 3e-3f;

    TkmSampleCfg scfg = tkm_sample_cfg_default();
    scfg.temperature = 0.5f;
    scfg.top_k       = 16;
    scfg.top_p       = 0.9f;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--data") && i + 1 < argc)        data_path = argv[++i];
        else if (!strcmp(argv[i], "--tokenizer") && i + 1 < argc) tok_path = argv[++i];
        else if (!strcmp(argv[i], "--tkm") && i + 1 < argc)    tkm_path = argv[++i];
        else if (!strcmp(argv[i], "--seq") && i + 1 < argc)    seq_len = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dim") && i + 1 < argc)    dim = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--layers") && i + 1 < argc) layers = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--batch") && i + 1 < argc)  batch_size = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--steps") && i + 1 < argc)  steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--lr") && i + 1 < argc)     peak_lr = strtof(argv[++i], NULL);
        else if (!strcmp(argv[i], "--warmup") && i + 1 < argc) warmup = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--save") && i + 1 < argc)   save_path = argv[++i];
        else if (!strcmp(argv[i], "--resume") && i + 1 < argc) resume_path = argv[++i];
        else if (!strcmp(argv[i], "--eval-only"))              eval_only = 1;
        else if (!strcmp(argv[i], "--bench-train"))             bench_train = 1;
        else if (!strcmp(argv[i], "--prompt") && i + 1 < argc) prompt_str = argv[++i];
        else if (!strcmp(argv[i], "--max-tokens") && i + 1 < argc) max_gen_tokens = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--temp") && i + 1 < argc)   scfg.temperature = strtof(argv[++i], NULL);
        else if (!strcmp(argv[i], "--top-k") && i + 1 < argc)  scfg.top_k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--top-p") && i + 1 < argc)  scfg.top_p = strtof(argv[++i], NULL);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc)   scfg.seed = (uint64_t)strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            print_usage(argv[0]);
            return 0;
        }
    }

    if (bench_train && (!tkm_path || tok_path || eval_only || seq_len != 64 || dim != 256 ||
                        layers != 4 || steps < 2 || steps > 1000000 || batch_size < 1 ||
                        batch_size > 4096 || warmup < 0 || !isfinite(peak_lr) || peak_lr <= 0)) {
        fprintf(stderr, "[Error] --bench-train requires --tkm, 64-token byte windows and at least two steps.\n");
        return 1;
    }

    TkmTokenizer *tok = NULL;
    int vocab_size = 256;
    if (tok_path) {
        tok = tkm_tokenizer_load(tok_path);
        if (!tok) {
            fprintf(stderr, "[Error] Failed to load tokenizer: %s\n", tok_path);
            return 1;
        }
        int raw_v = tkm_tokenizer_vocab_size(tok);
        vocab_size = (raw_v + 15) & ~15; /* Align to 16 for Tensor Core & half2 kernels */
    }

    size_t raw_text_len = 0;
    char *owned_text = data_path ? load_corpus_file(data_path, &raw_text_len) : NULL;
    if (data_path && !owned_text) {
        fprintf(stderr, "[Error] Failed to read corpus file: %s\n", data_path);
        tkm_tokenizer_free(tok);
        return 1;
    }

    /* Repeat short corpora so random windows of (seq_len + 1) always fit cleanly */
    const char *src_text = owned_text ? owned_text : FALLBACK_CORPUS;
    if (!owned_text) raw_text_len = strlen(FALLBACK_CORPUS);

    int32_t *corpus_ids = NULL;
    size_t   corpus_len = 0;
    if (tok) {
        size_t est = tkm_tokenizer_encode(tok, src_text, 0, 0, NULL, 0);
        size_t rep = 1;
        while (est * rep < (size_t)(seq_len * 4 + 64)) rep++;
        corpus_ids = (int32_t*)malloc((est * rep + 16) * sizeof(int32_t));
        size_t single = tkm_tokenizer_encode(tok, src_text, 0, 0, corpus_ids, est + 4);
        for (size_t r = 1; r < rep; r++) {
            memcpy(corpus_ids + r * single, corpus_ids, single * sizeof(int32_t));
        }
        corpus_len = single * rep;
    } else {
        size_t rep = 1;
        if (bench_train && (!raw_text_len || raw_text_len > UINT32_MAX)) { free(owned_text); return 1; }
        while (raw_text_len * rep < (size_t)(seq_len * 4 + 64)) rep++;
        corpus_len = raw_text_len * rep;
        corpus_ids = (int32_t*)malloc(corpus_len * sizeof(int32_t));
        if (!corpus_ids) { free(owned_text); return 1; }
        for (size_t r = 0; r < rep; r++) {
            for (size_t k = 0; k < raw_text_len; k++) {
                corpus_ids[r * raw_text_len + k] = (int32_t)(uint8_t)src_text[k];
            }
        }
    }
    free(owned_text);

    printf("=== [Tokamak v6.1 Pure-C Tiny-Llama Trainer & Generator] ===\n");
    printf("  Mode       : %s (vocab=%d) | Corpus: %zu tokens | Batch=%d, Seq=%d\n",
           tok ? "HuggingFace BPE" : "Byte-Level", vocab_size, corpus_len, batch_size, seq_len);

    TkmRuntime *rt = NULL;
    if (tkm_path && !tok && seq_len == 64 && dim == 256 && layers == 4) {
        rt = bench_train ? load_byte_benchmark(tkm_path, batch_size) : tkm_load_file(tkm_path, batch_size);
    } else if (!tok && !tkm_path && seq_len == 64 && dim == 256 && layers == 4) {
        /* Try default models/tiny_llama_lm.tkm if running from repo root, else synthesize */
        FILE *probe = fopen("models/tiny_llama_lm.tkm", "rb");
        if (probe) {
            fclose(probe);
            rt = tkm_load_file("models/tiny_llama_lm.tkm", batch_size);
        }
    }
    if (!rt && !bench_train) {
        char *dsl = build_tiny_llama_dsl(seq_len, vocab_size, dim, layers);
        rt = tkm_load_string(dsl, batch_size);
        free(dsl);
    }
    if (bench_train && rt && tkm_runtime_input_elements(rt) != (size_t)batch_size * seq_len) {
        tkm_runtime_free(rt);
        rt = NULL;
    }
    if (!rt) {
        fprintf(stderr, "[Error] Failed to compile Tiny-Llama runtime.\n");
        free(corpus_ids);
        tkm_tokenizer_free(tok);
        return 1;
    }

    if (resume_path) {
        if (!tkm_load_safetensors(rt, resume_path, NULL, 0)) {
            fprintf(stderr, "[Error] Failed to load checkpoint: %s\n", resume_path);
            tkm_runtime_free(rt);
            free(corpus_ids);
            tkm_tokenizer_free(tok);
            return 1;
        }
    }

    if (!eval_only && steps > 0) {
        int32_t *h_in  = (int32_t*)malloc((size_t)batch_size * seq_len * sizeof(int32_t));
        int32_t *h_lbl = (int32_t*)malloc((size_t)batch_size * seq_len * sizeof(int32_t));
        if (!h_in || !h_lbl) {
            free(h_in);
            free(h_lbl);
            tkm_runtime_free(rt);
            free(corpus_ids);
            tkm_tokenizer_free(tok);
            return 1;
        }
        uint32_t rng   = 0xC0FFEE11u;
        size_t max_off = corpus_len - (size_t)seq_len - 1;

        double first_end = 0.0;
        double t_start = tl_now_ms();
        float first_loss = 0.0f, last_loss = 0.0f;
        int log_every = (steps >= 10) ? (steps / 10) : 1;

        for (int s = 0; s < steps; s++) {
            for (int b = 0; b < batch_size; b++) {
                size_t off = (max_off > 0) ? (size_t)(xorshift_u32(&rng) % (uint32_t)max_off) : 0;
                memcpy(h_in  + (size_t)b * seq_len, corpus_ids + off,     (size_t)seq_len * sizeof(int32_t));
                memcpy(h_lbl + (size_t)b * seq_len, corpus_ids + off + 1, (size_t)seq_len * sizeof(int32_t));
            }
            float lr = cosine_lr(s, steps, warmup, peak_lr, peak_lr * 0.1f);
            float loss = tkm_runtime_step_tokens(rt, h_in, h_lbl, lr);
            if (bench_train) {
                if (!isfinite(loss) || loss < 0.0f) {
                    fprintf(stderr, "[Error] Invalid training loss at step %d.\n", s + 1);
                    free(h_in);
                    free(h_lbl);
                    tkm_runtime_free(rt);
                    free(corpus_ids);
                    return 1;
                }
                if (s == 0) first_end = tl_now_ms();
            }
            if (s == 0) first_loss = loss;
            last_loss = loss;

            if (!bench_train && (s == 0 || (s + 1) % log_every == 0 || s + 1 == steps)) {
                double elapsed = tl_now_ms() - t_start;
                double tok_sec = (elapsed > 0.0)
                    ? ((double)(s + 1) * batch_size * seq_len * 1000.0 / elapsed)
                    : 0.0;
                printf("  [Step %4d/%4d] Loss: %.4f | LR: %.2e | LossScale: %.0f | %.0f tok/s\n",
                       s + 1, steps, loss, lr, tkm_runtime_get_loss_scale(rt), tok_sec);
            }
        }
        const double train_end = tl_now_ms();
        printf("  [Train Summary] Loss %.4f -> %.4f across %d steps\n", first_loss, last_loss, steps);
        free(h_in);
        free(h_lbl);

        if (save_path) {
            if (!tkm_save_safetensors(rt, save_path)) {
                fprintf(stderr, "[Error] Failed to export checkpoint: %s\n", save_path);
                tkm_runtime_free(rt);
                free(corpus_ids);
                tkm_tokenizer_free(tok);
                return 1;
            }
        }
        if (bench_train) {
            const double elapsed = train_end - t_start;
            const double steady = train_end - first_end;
            tkm_runtime_free(rt);
            free(corpus_ids);
            if (!(elapsed > steady && steady > 0.0)) return 1;
            printf("TKM_WORK {\"schema\":1,\"batch\":%d,\"steps\":%d,\"tokens\":%lld,"
                   "\"train_ms\":%.12g,\"steady_ms\":%.12g,\"steady_tokens\":%lld,"
                   "\"first_loss\":%.9g,\"last_loss\":%.9g,\"lr_warmup\":%d}\n",
                   batch_size, steps, (long long)steps * batch_size * seq_len, elapsed, steady,
                   (long long)(steps - 1) * batch_size * seq_len, first_loss, last_loss, warmup);
            return fflush(stdout) ? 1 : 0;
        }
    }

    /* Switch directly into Stateful KV-Cache + In-Graph GPU Sampler for live generation */
    int max_kv = seq_len + max_gen_tokens + 64;
    if (!tkm_runtime_enable_kv_cache(rt, max_kv)) {
        fprintf(stderr, "[Error] Failed to enable KV-Cache for generation.\n");
        tkm_runtime_free(rt);
        free(corpus_ids);
        tkm_tokenizer_free(tok);
        return 1;
    }
    tkm_runtime_set_sample_cfg(rt, &scfg);

    int32_t single_prompt[512];
    int plen = 0;
    if (tok) {
        plen = (int)tkm_tokenizer_encode(tok, prompt_str, 0, 0, single_prompt, 512);
    } else {
        size_t sl = strlen(prompt_str);
        if (sl > 512) sl = 512;
        for (size_t i = 0; i < sl; i++) single_prompt[i] = (int32_t)(uint8_t)prompt_str[i];
        plen = (int)sl;
    }
    if (plen <= 0) { single_prompt[0] = (int32_t)'T'; plen = 1; }

    int32_t *batch_prompt = (int32_t*)malloc((size_t)batch_size * plen * sizeof(int32_t));
    int32_t *next_toks    = (int32_t*)malloc((size_t)batch_size * sizeof(int32_t));
    for (int b = 0; b < batch_size; b++) {
        memcpy(batch_prompt + (size_t)b * plen, single_prompt, (size_t)plen * sizeof(int32_t));
    }

    printf("\n=== [KV-Cache Live Generation (prompt=\"%s\")] ===\n%s", prompt_str, prompt_str);
    fflush(stdout);

    TkmUtf8Stream utf8;
    tkm_utf8_stream_init(&utf8);
    char piece[256];

    if (tkm_runtime_prefill_sample_tokens(rt, batch_prompt, plen, next_toks)) {
        for (int g = 0; g < max_gen_tokens; g++) {
            int32_t t0 = next_toks[0];
            if (tok) {
                if (t0 == tkm_tokenizer_eos_id(tok)) break;
                if (tkm_tokenizer_decode_stream(tok, &utf8, t0, 1, piece, sizeof(piece)) > 0 && piece[0]) {
                    fputs(piece, stdout);
                }
            } else {
                uint8_t ch = (uint8_t)(t0 & 0xFF);
                if (ch == '\n' || ch == '\t' || (ch >= 32 && ch < 127)) fputc((int)ch, stdout);
                else fputc('?', stdout);
            }
            fflush(stdout);
            if (g + 1 >= max_gen_tokens) break;
            if (!tkm_runtime_decode_sample_token(rt, NULL, next_toks)) break;
        }
    }
    if (tok && tkm_utf8_stream_flush(&utf8, piece, sizeof(piece)) > 0 && piece[0]) {
        fputs(piece, stdout);
    }
    printf("\n==================================================\n");

    free(batch_prompt);
    free(next_toks);
    free(corpus_ids);
    tkm_runtime_free(rt);
    tkm_tokenizer_free(tok);
    return 0;
}
