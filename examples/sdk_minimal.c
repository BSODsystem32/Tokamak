// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32
//
// examples/sdk_minimal.c -- Minimal Pure-C SDK Integration Example
//
// Demonstrates embedding Tokamak via Pure-C ABI (zero Python, zero runtime lock-in):
//   1. Parse a .tkm architecture (built-in or file)
//   2. Optimize, fuse, and plan the static VRAM Arena
//   3. Export standalone CUDA C++ (.cu) + static Arena layout JSON (lifetimes & byte offsets)
//
// Build with pkg-config (after `make install`):
//   cc -O2 examples/sdk_minimal.c $(pkg-config --cflags --libs tokamak) -o sdk_minimal
//
// Build with CMake:
//   find_package(Tokamak REQUIRED)
//   target_link_libraries(sdk_minimal PRIVATE Tokamak::tokamak)

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "tkm.h"

static const char *BUILTIN_DSL =
    "input: tokens 32\n"
    "flow:\n"
    "  embed: Embedding(vocab=128, dim=128)\n"
    "  block x 2: {\n"
    "    ffn: {\n"
    "      branch: RMSNorm(1e-5) -> {\n"
    "        gate: FC(256, bias=false) -> SiLU\n"
    "        up:   FC(256, bias=false)\n"
    "      } -> Mul -> FC(128, bias=false)\n"
    "      skip: Identity\n"
    "    } -> Add\n"
    "  }\n"
    "  norm: RMSNorm(1e-5)\n"
    "  head: FC(128, tie=embed, bias=false) -> SoftmaxCE\n";

static void print_usage(const char *prog) {
    printf("Tokamak Pure-C SDK Minimal Example (v%s)\n\n", tkm_version());
    printf("Usage:\n");
    printf("  %s [model.tkm] [--batch N] [--infer] [--out-cu FILE] [--out-json FILE]\n", prog);
    printf("  %s --help\n", prog);
}

static char *read_text_file(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); return NULL; }
    rewind(fp);
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(fp); return NULL; }
    if (sz > 0 && fread(buf, 1, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    buf[sz] = '\0';
    fclose(fp);
    return buf;
}

static int write_text_file(const char *path, const char *text) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return 0;
    size_t n = strlen(text);
    int ok = (n == 0 || fwrite(text, 1, n, fp) == n);
    fclose(fp);
    return ok;
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *out_cu = NULL;
    const char *out_json = NULL;
    int batch = 2;
    int train_mode = 1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc) {
            batch = atoi(argv[++i]);
            if (batch < 1) batch = 1;
        } else if (strcmp(argv[i], "--infer") == 0) {
            train_mode = 0;
        } else if (strcmp(argv[i], "--out-cu") == 0 && i + 1 < argc) {
            out_cu = argv[++i];
        } else if (strcmp(argv[i], "--out-json") == 0 && i + 1 < argc) {
            out_json = argv[++i];
        } else if (argv[i][0] != '-' && !model_path) {
            model_path = argv[i];
        } else {
            fprintf(stderr, "[Error] Unknown argument: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }

    char *owned_dsl = NULL;
    const char *dsl = BUILTIN_DSL;
    if (model_path) {
        owned_dsl = read_text_file(model_path);
        if (!owned_dsl) {
            fprintf(stderr, "[Error] Failed to read '%s'\n", model_path);
            return 1;
        }
        dsl = owned_dsl;
    }

    TkmGraph *g = (TkmGraph *)calloc(1, sizeof(TkmGraph));
    if (!g) {
        fprintf(stderr, "[Error] Out of memory\n");
        free(owned_dsl);
        return 1;
    }
    tkm_graph_init(g);

    char err[512] = {0};
    if (!tkm_parse_dsl_safe(g, dsl, batch, err, sizeof(err))) {
        fprintf(stderr, "[Error] DSL parse failed: %s\n", err);
        tkm_graph_free(g);
        free(g);
        free(owned_dsl);
        return 1;
    }
    free(owned_dsl);

    if (!tkm_optimize_and_bind_safe(g, err, sizeof(err))) {
        fprintf(stderr, "[Error] Graph optimize failed: %s\n", err);
        tkm_graph_free(g);
        free(g);
        return 1;
    }

    tkm_plan_memory_ex(g, train_mode);

    char *cuda_src = tkm_codegen_cuda_string_ex(g, train_mode);
    char *arena_json = tkm_graph_export_arena_json(g, train_mode);
    if (!cuda_src || !arena_json) {
        fprintf(stderr, "[Error] Codegen or arena JSON export failed\n");
        tkm_free_string(cuda_src);
        tkm_free_string(arena_json);
        tkm_graph_free(g);
        free(g);
        return 1;
    }

    printf("[Tokamak SDK v%s] Compiled %s (batch=%d, mode=%s)\n",
           tkm_version(), model_path ? model_path : "<built-in>",
           batch, train_mode ? "train" : "inference");
    printf("  IR nodes:       %d\n", g->num_nodes);
    printf("  Fused groups:   %d\n", g->num_groups);
    printf("  CUDA source:    %zu bytes\n", strlen(cuda_src));
    printf("  Arena JSON:     %zu bytes\n", strlen(arena_json));

    int rc = 0;
    if (out_cu) {
        if (!write_text_file(out_cu, cuda_src)) {
            fprintf(stderr, "[Error] Failed to write '%s'\n", out_cu);
            rc = 1;
        } else {
            printf("  Wrote CUDA:     %s\n", out_cu);
        }
    }
    if (out_json) {
        if (!write_text_file(out_json, arena_json)) {
            fprintf(stderr, "[Error] Failed to write '%s'\n", out_json);
            rc = 1;
        } else {
            printf("  Wrote Arena:    %s\n", out_json);
        }
    }

    tkm_free_string(cuda_src);
    tkm_free_string(arena_json);
    tkm_graph_free(g);
    free(g);
    return rc;
}
