// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/* src/tkm_lora_moe_audit.cu -- Quant/LoRA/MoE Serialization Bridges, Offload & Audit Probes */
#include "tkm_gpu_internal.cuh"

/* =========================================================================
   Audit & Introspection C Hooks (Used by tests/tkm_audit_*)
   ========================================================================= */
extern "C" {

const TkmGraph *tkm_runtime_get_graph(const TkmRuntime *rt) {
    return rt ? &rt->graph : NULL;
}

/* Re-query the real per-specialization attributes independently of the graph walk. */
int tkm_audit_check_mma64_caps(TkmRuntime *rt, int wanted, int training) {
    if (!rt || !!rt->training_enabled != !!training) return 0;
    TKM_SET_DEV(rt);
    int major;
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, rt->device_id));
    bool bf16 = rt->compute_dtype == TKM_DTYPE_BF16;
    for (int slot = 0; slot < 2; ++slot) {
        int hd = slot ? 128 : 64;
        bool active = major >= 8 && (wanted & (1 << slot));
        const TkmMma64Caps &cap = rt->mma64[slot];
        if (cap.fwd != (active && tkm_probe_mma64_fwd(hd, bf16)) ||
            cap.dq != (active && training && tkm_probe_mma64_bwd_dq(hd, bf16)) ||
            cap.dkv != (active && training && tkm_probe_mma64_bwd_dkv(hd, bf16))) return 0;
    }
    return 1;
}

/* Check the published state independently of attention output. Inactive rows
   are invalid until allocation and are deliberately excluded. */
int tkm_audit_paged_publication(TkmRuntime *rt, int packed, const int *ids,
                                const int32_t *tokens, int batch) {
    if (!rt || !rt->paged.enabled) return 0;
    TKM_SET_DEV(rt);
    const TkmPagedKv *pk = &rt->paged;
    cudaDeviceProp prop = {};
    if (cudaGetDeviceProperties(&prop, rt->device_id) != cudaSuccess ||
        !!pk->h_steps != (packed && prop.unifiedAddressing) ||
        cudaStreamSynchronize(rt->stream) != cudaSuccess) return 0;
    size_t bytes = pk->max_blocks_per_seq * sizeof(int32_t);
    int32_t *row = (int32_t *)malloc(bytes);
    if (!row) return 0;
    int ok = 1;
    for (int s = 0; s < pk->max_sequences && ok; ++s) {
        if (!pk->seq_active[s]) continue;
        size_t off = (size_t)s * pk->max_blocks_per_seq;
        ok = cudaMemcpy(row, pk->d_block_table + off, bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
             !memcmp(row, pk->h_block_table + off, bytes);
    }
    free(row);
    for (int b = 0; b < batch && ok; ++b) {
        int sid = ids[b], len = pk->seq_len[sid];
        int32_t actual, last;
        ok = len > 0 &&
             cudaMemcpy(&actual, pk->d_hist_lens + b, sizeof(actual), cudaMemcpyDeviceToHost) == cudaSuccess &&
             actual == len &&
             cudaMemcpy(&last, pk->d_history + (size_t)sid * pk->max_seq_len + len - 1,
                        sizeof(last), cudaMemcpyDeviceToHost) == cudaSuccess &&
             last == tokens[b];
    }
    return ok;
}

int tkm_audit_runtime_strict(const TkmRuntime *rt) {
    return rt ? rt->strict_ieee : -1;
}

void tkm_audit_trace_fc(TkmRuntime *rt, int *counts) {
    rt->audit_fc_counts = counts;
}

int tkm_audit_check_runtime_pointers(const TkmRuntime *rt) {
    if (!rt) return 1;
    int errs = 0;
    const TkmGraph *g = &rt->graph;
    /* Inference keeps h_sgd entries for loading/saving weights. Only the
       activation gradient arena and training graph must be absent. */
    if (!rt->d_arena || (!rt->training_enabled &&
        (rt->d_grad_arena || g->grad_arena_bytes || rt->step_exec))) ++errs;
    for (int i = 1; i < g->num_nodes; i++) {
        const TkmNode *n = &g->nodes[i];
        if (n->dead) continue;
        if ((n->op == OP_CONV || n->op == OP_CONV1D || n->op == OP_POS_EMBED_2D || n->op == OP_CROSS_ATTN) &&
            rt->nstate[i].d_W_h == NULL) errs++;
        if (n->op == OP_GATED_DELTANET) {
            const NodeGpuState *st = &rt->nstate[i];
            if (!st->d_W_h || !st->d_bias || !st->d_gdn_state) errs++;
            if (n->quant_type == TKM_QUANT_W4A16 && (!st->d_W_q4 || !st->d_moe_down_q4)) errs++;
            if (n->quant_type == TKM_QUANT_W8A16 && (!st->d_W_q8 || !st->d_moe_down_q8)) errs++;
        }
        if (n->op == OP_EMBEDDING) {
            const NodeGpuState *st = &rt->nstate[i];
            if (n->quant_type == TKM_QUANT_W4A16) {
                if (!st->d_W_q4 || !st->d_W_qscales || !st->d_W_qzeros) errs++;
            } else if (n->quant_type == TKM_QUANT_W8A16) {
                if (!st->d_W_q8 || !st->d_W_qscales) errs++;
            } else if (!st->d_W_h) {
                errs++;
            }
        }
        if (n->op == OP_FC || n->op == OP_FC_TWIN_FUSED || n->op == OP_FC_QKV_FUSED) {
            const NodeGpuState *st = &rt->nstate[i];
            if (n->quant_type == TKM_QUANT_W4A16) {
                if (!st->d_W_q4 || !st->d_W_qscales || !st->d_W_qzeros) errs++;
            } else if (n->quant_type == TKM_QUANT_W8A16) {
                if (!st->d_W_q8 || !st->d_W_qscales) errs++;
            } else if (!st->d_W_h) {
                errs++;
            }
            if (n->lora_r > 0) {
                if (!st->d_lora_scale || st->lora_slices <= 0) errs++;
                for (int s = 0; s < st->lora_slices; s++) {
                    if (!st->d_lora_A_h[s] || !st->d_lora_B_h[s]) errs++;
                    if (rt->training_enabled && (!st->d_lora_dA[s] || !st->d_lora_dB[s])) errs++;
                }
            }
        }
    }
    return errs;
}

TkmRuntime *tkm_audit_compile_dsl(const char *dsl_text, int batch_size,
                                  int enable_peephole, int enable_vertical_fusion,
                                  int training_enabled, int strict_ieee) {
    if (!dsl_text || batch_size <= 0) return NULL;
    TkmGraph *g = (TkmGraph*)calloc(1, sizeof(TkmGraph));
    if (!g) return NULL;
    tkm_parse_dsl(g, dsl_text, batch_size);
    tkm_optimize_and_bind_ex(g, enable_peephole, enable_vertical_fusion);
    tkm_plan_memory_ex(g, training_enabled);
    char *cuda_src = tkm_codegen_cuda_string(g);
    TkmRuntime *rt = tkm_runtime_ignite_ex(g, cuda_src, training_enabled, strict_ieee);
    if (rt && rt->strict_ieee != strict_ieee) {
        fprintf(stderr, "[Audit runtime] expected strict_ieee=%d, got %d\n", strict_ieee, rt->strict_ieee);
        exit(EXIT_FAILURE);
    }
    free(cuda_src);
    tkm_graph_free(g);
    free(g);
    return rt;
}

int tkm_audit_get_node_dims(const TkmRuntime *rt, int nid, int *in_dim, int *out_dim) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    if (in_dim)  *in_dim  = rt->nstate[nid].in_dim;
    if (out_dim) *out_dim = rt->nstate[nid].out_dim;
    return 1;
}

int tkm_audit_read_node_weights(TkmRuntime *rt, int nid, float *h_W, float *h_bias,
                                float *h_w_vec, float *h_beta, int from_fp16_w) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    CUDA_CHECK(cudaSetDevice(rt->device_id));
    NodeGpuState *st = &rt->nstate[nid];
    int C = rt->graph.nodes[nid].C;
    int bn = st->bias_elems > 0 ? st->bias_elems : C;
    size_t wn = (st->in_dim > 0 && st->out_dim > 0) ? ((size_t)st->in_dim * (size_t)st->out_dim) : 0;
    int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    if (h_W && wn > 0) {
        if ((st->quant_type == TKM_QUANT_FP8_E4M3 || st->quant_type == TKM_QUANT_FP8_E5M2) && st->d_W_fp8) {
            int K = st->in_dim, N = st->out_dim;
            int is_e5m2 = (st->quant_type == TKM_QUANT_FP8_E5M2) ? 1 : 0;
            uint8_t *h_q = (uint8_t*)malloc(wn);
            float t_sc = 1.0f;
            float *h_rs = (float*)malloc((size_t)N * sizeof(float));
            if (!h_q || !h_rs) {
                free(h_q);
                free(h_rs);
                return 0;
            }
            CUDA_CHECK(cudaMemcpy(h_q, st->d_W_fp8, wn, cudaMemcpyDeviceToHost));
            if (st->d_W_fp8_scale) CUDA_CHECK(cudaMemcpy(&t_sc, st->d_W_fp8_scale, sizeof(float), cudaMemcpyDeviceToHost));
            if (st->d_W_fp8_row_scales) CUDA_CHECK(cudaMemcpy(h_rs, st->d_W_fp8_row_scales, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost));
            else for (int n = 0; n < N; n++) h_rs[n] = 1.0f;
            for (int n = 0; n < N; n++) {
                float sc = t_sc * h_rs[n];
                for (int k = 0; k < K; k++) {
                    h_W[(size_t)k * (size_t)N + (size_t)n] = tkm_fp8_to_f32(h_q[(size_t)n * (size_t)K + (size_t)k], is_e5m2) * sc;
                }
            }
            free(h_q);
            free(h_rs);
        } else if ((from_fp16_w || !st->d_W_master) && st->d_W_h) {
            float *d_tmp = NULL;
            CUDA_CHECK(cudaMalloc(&d_tmp, wn * sizeof(float)));
            k_f16_to_f32<<<(int)((wn + 255) / 256), 256, 0, rt->stream>>>(st->d_W_h, d_tmp, (int)wn, is_bf16);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpyAsync(h_W, d_tmp, wn * sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
            CUDA_CHECK(cudaStreamSynchronize(rt->stream));
            CUDA_CHECK(cudaFree(d_tmp));
        } else if (st->d_W_master) {
            CUDA_CHECK(cudaMemcpy(h_W, st->d_W_master, wn * sizeof(float), cudaMemcpyDeviceToHost));
        }
    }
    if (h_bias  && st->d_bias  && bn > 0) CUDA_CHECK(cudaMemcpy(h_bias,  st->d_bias,  (size_t)bn * sizeof(float), cudaMemcpyDeviceToHost));
    if (h_w_vec && st->d_w_vec && C > 0)  CUDA_CHECK(cudaMemcpy(h_w_vec, st->d_w_vec, (size_t)C  * sizeof(float), cudaMemcpyDeviceToHost));
    if (h_beta  && st->d_beta  && C > 0)  CUDA_CHECK(cudaMemcpy(h_beta,  st->d_beta,  (size_t)C  * sizeof(float), cudaMemcpyDeviceToHost));
    return 1;
}

int tkm_audit_write_node_weights(TkmRuntime *rt, int nid, const float *h_W, const float *h_bias,
                                 const float *h_w_vec, const float *h_beta) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    CUDA_CHECK(cudaSetDevice(rt->device_id));
    NodeGpuState *st = &rt->nstate[nid];
    int C = rt->graph.nodes[nid].C;
    int bn = st->bias_elems > 0 ? st->bias_elems : C;
    size_t wn = (st->in_dim > 0 && st->out_dim > 0) ? ((size_t)st->in_dim * (size_t)st->out_dim) : 0;
    int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
    if (h_W && wn > 0) {
        if ((st->quant_type == TKM_QUANT_FP8_E4M3 || st->quant_type == TKM_QUANT_FP8_E5M2) && st->d_W_fp8) {
            int K = st->in_dim, N = st->out_dim;
            int is_e5m2 = (st->quant_type == TKM_QUANT_FP8_E5M2) ? 1 : 0;
            float fp8_max = is_e5m2 ? 57344.0f : 448.0f;
            float amax = 0.0f;
            for (size_t i = 0; i < wn; i++) {
                float a = fabsf(h_W[i]);
                if (isfinite(a) && a > amax) amax = a;
            }
            float t_sc = (amax > 1e-12f) ? (amax / fp8_max) : 1.0f;
            float inv_sc = 1.0f / t_sc;
            uint8_t *h_q = (uint8_t*)malloc(wn);
            float *h_rs = (float*)malloc((size_t)N * sizeof(float));
            if (!h_q || !h_rs) {
                free(h_q);
                free(h_rs);
                return 0;
            }
            for (int n = 0; n < N; n++) {
                h_rs[n] = 1.0f;
                for (int k = 0; k < K; k++) {
                    float v = h_W[(size_t)k * (size_t)N + (size_t)n] * inv_sc;
                    h_q[(size_t)n * (size_t)K + (size_t)k] = tkm_f32_to_fp8(v, is_e5m2);
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(st->d_W_fp8, h_q, wn, cudaMemcpyHostToDevice, rt->stream));
            if (st->d_W_fp8_scale)
                CUDA_CHECK(cudaMemcpyAsync(st->d_W_fp8_scale, &t_sc, sizeof(float), cudaMemcpyHostToDevice, rt->stream));
            if (st->d_W_fp8_row_scales)
                CUDA_CHECK(cudaMemcpyAsync(st->d_W_fp8_row_scales, h_rs, (size_t)N * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
            CUDA_CHECK(cudaStreamSynchronize(rt->stream));
            free(h_q);
            free(h_rs);
        }
        if (st->d_W_master)
            CUDA_CHECK(cudaMemcpyAsync(st->d_W_master, h_W, wn * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
        if (st->d_W_h) {
            float *d_src = st->d_W_master;
            float *d_tmp = NULL;
            if (!d_src) {
                CUDA_CHECK(cudaMalloc(&d_tmp, wn * sizeof(float)));
                CUDA_CHECK(cudaMemcpyAsync(d_tmp, h_W, wn * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
                d_src = d_tmp;
            }
            k_f32_to_f16<<<(int)((wn + 255) / 256), 256, 0, rt->stream>>>(d_src, st->d_W_h, (int)wn, is_bf16);
            CUDA_CHECK(cudaGetLastError());
            if (d_tmp) {
                CUDA_CHECK(cudaStreamSynchronize(rt->stream));
                CUDA_CHECK(cudaFree(d_tmp));
            }
        }
    }
    if (h_bias  && st->d_bias  && bn > 0) {
        CUDA_CHECK(cudaMemcpyAsync(st->d_bias,  h_bias,  (size_t)bn * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
        if (st->d_bias_h) {
            int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
            k_f32_to_f16<<<(bn + 255) / 256, 256, 0, rt->stream>>>(st->d_bias, st->d_bias_h, bn, is_bf16);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    if (h_w_vec && st->d_w_vec && C > 0)  CUDA_CHECK(cudaMemcpyAsync(st->d_w_vec, h_w_vec, (size_t)C  * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
    if (h_beta  && st->d_beta  && C > 0)  CUDA_CHECK(cudaMemcpyAsync(st->d_beta,  h_beta,  (size_t)C  * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_audit_read_node_grads(TkmRuntime *rt, int nid, float *h_dW, float *h_dbias,
                              float *h_dw_vec, float *h_dbeta) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    NodeGpuState *st = &rt->nstate[nid];
    int C = rt->graph.nodes[nid].C;
    int bn = st->bias_elems > 0 ? st->bias_elems : C;
    size_t wn = (st->in_dim > 0 && st->out_dim > 0) ? ((size_t)st->in_dim * (size_t)st->out_dim) : 0;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    if (h_dW     && st->d_dW     && wn > 0) CUDA_CHECK(cudaMemcpy(h_dW,     st->d_dW,     wn * sizeof(float), cudaMemcpyDeviceToHost));
    if (h_dbias  && st->d_dbias  && bn > 0) CUDA_CHECK(cudaMemcpy(h_dbias,  st->d_dbias,  (size_t)bn * sizeof(float), cudaMemcpyDeviceToHost));
    if (h_dw_vec && st->d_dw_vec && C > 0)  CUDA_CHECK(cudaMemcpy(h_dw_vec, st->d_dw_vec, (size_t)C  * sizeof(float), cudaMemcpyDeviceToHost));
    if (h_dbeta  && st->d_dbeta  && C > 0)  CUDA_CHECK(cudaMemcpy(h_dbeta,  st->d_dbeta,  (size_t)C  * sizeof(float), cudaMemcpyDeviceToHost));
    return 1;
}

int tkm_audit_read_node_mask(TkmRuntime *rt, int nid, uint16_t *h_mask, size_t count) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes || !h_mask) return 0;
    if (!rt->nstate[nid].d_save_mask) return 0;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    CUDA_CHECK(cudaMemcpy(h_mask, rt->nstate[nid].d_save_mask, count * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    return 1;
}

int tkm_audit_pull_save_istd(TkmRuntime *rt, int nid, float *dst, size_t max_elems, size_t *out_elems) {
    if (out_elems) *out_elems = 0;
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes || !rt->nstate[nid].d_save_istd) return 0;
    const TkmNode *n = &rt->graph.nodes[nid];
    size_t rows = (size_t)rt->graph.batch_size * n->H * n->W;
    size_t safe_elems = rows;
    if (n->op == OP_GQA_ATTN) safe_elems = rows * (size_t)n->q_heads;
    if (safe_elems > max_elems) safe_elems = max_elems;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    CUDA_CHECK(cudaMemcpy(dst, rt->nstate[nid].d_save_istd, safe_elems * sizeof(float), cudaMemcpyDeviceToHost));
    if (out_elems) *out_elems = safe_elems;
    return 1;
}

int tkm_audit_read_arena_f32(TkmRuntime *rt, int nid, int is_grad, float *dst, size_t elems) {
    if (!rt || !dst || nid < 0 || nid >= rt->graph.num_nodes || !elems ||
        elems > INT_MAX || elems > SIZE_MAX / sizeof(float)) return 0;
    const TkmNode *n = &rt->graph.nodes[nid];
    const size_t capacity = is_grad ? rt->graph.grad_arena_bytes : rt->graph.total_arena_bytes;
    const size_t offset = is_grad ? n->grad_offset : n->out_offset;
    if (n->dead || n->out_buf_id < 0 || rt->graph.batch_size <= 0 || offset % alignof(__half) ||
        offset > capacity || n->out_bytes > capacity - offset ||
        elems > n->out_bytes / sizeof(__half) || n->H <= 0 || n->W <= 0 || n->C <= 0 ||
        (elems - 1) / n->C / n->W / n->H >= (size_t)rt->graph.batch_size) return 0;
    uint8_t *base = is_grad ? rt->d_grad_arena : rt->d_arena;
    if (!base) return 0;
    const __half *src_h = (const __half*)(base + (is_grad ? n->grad_offset : n->out_offset));
    float *d_tmp = NULL;
    CUDA_CHECK(cudaMalloc(&d_tmp, elems * sizeof(float)));
    k_f16_to_f32<<<1 + (elems - 1) / 256, 256, 0, rt->stream>>>(src_h, d_tmp, (int)elems, (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(dst, d_tmp, elems * sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    CUDA_CHECK(cudaFree(d_tmp));
    return 1;
}

int tkm_audit_fill_grad_arena(TkmRuntime *rt, float fill_val) {
    if (!rt || !rt->d_grad_arena) return 0;
    int n_halves = (int)(rt->graph.grad_arena_bytes / sizeof(__half));
    k_fill_f16<<<(n_halves + 255) / 256, 256, 0, rt->stream>>>((__half*)rt->d_grad_arena, n_halves, fill_val, (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_audit_exec_fwd_bwd_only(TkmRuntime *rt, const float *h_input, const uint8_t *h_labels,
                                const float *h_ext_dout, int freeze_seed, uint32_t seed_val,
                                float *out_loss) {
    if (!rt || !rt->training_enabled) return 0;
    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;
    int in_elems = B * g->nodes[0].H * g->nodes[0].W * g->nodes[0].C;

    if (freeze_seed) {
        CUDA_CHECK(cudaMemcpyAsync(rt->d_seed, &seed_val, sizeof(uint32_t), cudaMemcpyHostToDevice, rt->stream));
    }
    if (h_input) {
        CUDA_CHECK(cudaMemcpyAsync(rt->d_input_f32, h_input, (size_t)in_elems * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
        k_f32_to_f16<<<(in_elems + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_input_f32, (__half*)(rt->d_arena + g->nodes[0].out_offset), in_elems, (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0);
        CUDA_CHECK(cudaGetLastError());
        int emb_v = tkm_gpu_graph_first_embedding_vocab(g);
        if (emb_v > 0) {
            k_f32_to_i32_clamp<<<(in_elems + 255) / 256, 256, 0, rt->stream>>>(
                rt->d_input_f32, rt->d_tokens_i32, in_elems, emb_v);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    if (h_labels) {
        size_t lbl_elems = (size_t)B * g->nodes[0].H * g->nodes[0].W;
        CUDA_CHECK(cudaMemcpyAsync(rt->d_labels, h_labels, lbl_elems * sizeof(uint8_t), cudaMemcpyHostToDevice, rt->stream));
    }

    CUDA_CHECK(cudaMemsetAsync(rt->d_loss_buf, 0, sizeof(float), rt->stream));
    CUDA_CHECK(cudaMemsetAsync(rt->d_grad_arena, 0, g->grad_arena_bytes, rt->stream));
    for (int i = 0; i < rt->h_sgd.count; i++) {
        CUDA_CHECK(cudaMemsetAsync((void*)rt->h_sgd.grad[i], 0, (size_t)rt->h_sgd.size[i] * sizeof(float), rt->stream));
    }

    tkm_gpu_execute_forward_pass(rt, 0, B);

    int last_id = g->num_nodes - 1;
    while (last_id > 0 && g->nodes[last_id].dead) last_id--;
    int is_loss = (g->nodes[last_id].op == OP_SOFTMAX_CE ||
                   g->nodes[last_id].op == OP_SOFTMAX_FOCAL ||
                   g->nodes[last_id].op == OP_SOFTMAX_MSE);
    if (!is_loss && h_ext_dout) {
        int out_elems = B * g->nodes[last_id].H * g->nodes[last_id].W * g->nodes[last_id].C;
        float *d_dout_f32 = NULL;
        CUDA_CHECK(cudaMalloc(&d_dout_f32, (size_t)out_elems * sizeof(float)));
        CUDA_CHECK(cudaMemcpyAsync(d_dout_f32, h_ext_dout, (size_t)out_elems * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
        k_f32_to_f16<<<(out_elems + 255) / 256, 256, 0, rt->stream>>>(
            d_dout_f32, (__half*)(rt->d_grad_arena + g->nodes[last_id].grad_offset), out_elems, (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
        CUDA_CHECK(cudaFree(d_dout_f32));
    }

    tkm_gpu_execute_backward_pass(rt);

    float loss = 0.0f;
    CUDA_CHECK(cudaMemcpyAsync(&loss, rt->d_loss_buf, sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    if (out_loss) *out_loss = loss;
    return 1;
}

/* Only for a fresh, uncaptured, parameter-free audit graph. Guard both
   real arena bases, poison the payload, execute, and restore ownership. */
int tkm_audit_guard_arenas(TkmRuntime *rt, const float *x, const float *dy,
                           float *y, float *dx, size_t n) {
    if (!rt || !rt->training_enabled || rt->graph_captured || rt->step_exec ||
        !rt->d_arena || !rt->d_grad_arena || !n || !x || !dy || !y || !dx) return 0;
    const TkmGraph *g = &rt->graph;
    const size_t lengths[] = {g->total_arena_bytes, g->grad_arena_bytes};
    const size_t pad = 256;
    uint8_t *base[2] = {}, *saved[] = {rt->d_arena, rt->d_grad_arena};
    for (size_t bytes : lengths) if (!bytes || bytes > SIZE_MAX - 2 * pad) return 0;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    for (int a = 0; a < 2; ++a) {
        CUDA_CHECK(cudaMalloc(&base[a], lengths[a] + 2 * pad));
        CUDA_CHECK(cudaMemsetAsync(base[a], 0xA5, lengths[a] + 2 * pad, rt->stream));
        CUDA_CHECK(cudaMemsetAsync(base[a] + pad, 0xFF, lengths[a], rt->stream));
    }
    rt->d_arena = base[0] + pad;
    rt->d_grad_arena = base[1] + pad;
    int ok = g->num_groups > 0;
    for (int i = 0; i < g->num_groups && ok; ++i) {
        const PlasmaGroup &pg = g->groups[i];
        const TkmKernelSig *sigs[] = {&pg.fwd_sig, &pg.bwd_sig};
        for (auto sig : sigs) {
            if (sig->num_args <= 0 || sig->num_args > TKM_MAX_KARGS) { ok = 0; break; }
            for (int k = 0; k < sig->num_args; ++k) {
                const TkmKernelArg *arg = &sig->args[k];
                if (arg->node_id < 0 || arg->node_id >= g->num_nodes) { ok = 0; break; }
                // This fixture has only activation and gradient args. Verify
                // each binding before letting the kernel use the new bases.
                const bool grad = arg->kind == KARG_DOUT_MAIN || arg->kind == KARG_DIN_MAIN ||
                                  arg->kind == KARG_DBRANCH_OUT;
                if (!grad && arg->kind != KARG_IN_MAIN && arg->kind != KARG_OUT_MAIN &&
                    arg->kind != KARG_BRANCH_IN) { ok = 0; break; }
                const TkmNode &node = g->nodes[arg->node_id];
                const size_t off = grad ? node.grad_offset : node.out_offset;
                if (off % pad || off > lengths[grad] || !node.out_bytes ||
                    node.out_bytes > lengths[grad] - off ||
                    tkm_gpu_resolve_arg_ptr(rt, arg) != base[grad] + pad + off) {
                    fprintf(stderr, "[Arena] group=%d %s arg=%d binding outside its slice\n",
                            i, grad ? "gradient" : "output", k);
                    ok = 0;
                    break;
                }
            }
        }
    }
    if (ok) ok = tkm_audit_exec_fwd_bwd_only(rt, x, NULL, dy, 1, 77, NULL) &&
                 tkm_audit_read_arena_f32(rt, g->num_nodes - 1, 0, y, n) &&
                 tkm_audit_read_arena_f32(rt, 0, 1, dx, n);
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    rt->d_arena = saved[0];
    rt->d_grad_arena = saved[1];
    for (int a = 0; a < 2; ++a) {
        uint8_t guard[2 * pad];
        CUDA_CHECK(cudaMemcpy(guard, base[a], pad, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(guard + pad, base[a] + pad + lengths[a], pad, cudaMemcpyDeviceToHost));
        for (size_t j = 0; j < sizeof(guard); ++j) {
            if (guard[j] != 0xA5) {
                fprintf(stderr, "[Arena] %s %s guard byte %zu changed\n",
                        a ? "gradient" : "output", j >= pad ? "suffix" : "prefix", j % pad);
                ok = 0;
                break;
            }
        }
        CUDA_CHECK(cudaFree(base[a]));
    }
    return ok;
}

int tkm_audit_exec_fwd_bwd_i32(TkmRuntime *rt, const float *h_input, const int32_t *h_tokens,
                               const int32_t *h_labels_i32, float *out_loss) {
    if (!rt || !rt->training_enabled) return 0;
    tkm_gpu_ensure_step_label_mode(rt, 1);
    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;
    int in_elems = B * g->nodes[0].H * g->nodes[0].W * g->nodes[0].C;
    size_t lbl_elems = tkm_gpu_runtime_label_elements(g);

    if (h_input) {
        CUDA_CHECK(cudaMemcpyAsync(rt->d_input_f32, h_input, (size_t)in_elems * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
        k_f32_to_f16<<<(in_elems + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_input_f32, (__half*)(rt->d_arena + g->nodes[0].out_offset), in_elems, (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0);
        CUDA_CHECK(cudaGetLastError());
    }
    if (h_tokens) {
        size_t tok_elems = (size_t)B * g->nodes[0].H * g->nodes[0].W;
        CUDA_CHECK(cudaMemcpyAsync(rt->d_tokens_i32, h_tokens, tok_elems * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    }
    if (h_labels_i32) {
        CUDA_CHECK(cudaMemcpyAsync(rt->d_labels_i32, h_labels_i32, lbl_elems * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    }

    CUDA_CHECK(cudaMemsetAsync(rt->d_loss_buf, 0, sizeof(float), rt->stream));
    CUDA_CHECK(cudaMemsetAsync(rt->d_grad_arena, 0, g->grad_arena_bytes, rt->stream));
    for (int i = 0; i < rt->h_sgd.count; i++) {
        CUDA_CHECK(cudaMemsetAsync((void*)rt->h_sgd.grad[i], 0, (size_t)rt->h_sgd.size[i] * sizeof(float), rt->stream));
    }

    tkm_gpu_execute_forward_pass(rt, 0, B);
    tkm_gpu_execute_backward_pass(rt);

    float loss = 0.0f;
    CUDA_CHECK(cudaMemcpyAsync(&loss, rt->d_loss_buf, sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    if (out_loss) *out_loss = loss;
    return 1;
}

float tkm_audit_step_eager(TkmRuntime *rt, const float *h_input, const uint8_t *h_labels, float lr) {
    int B = rt->graph.batch_size;
    int in_elems = B * rt->graph.nodes[0].H * rt->graph.nodes[0].W * rt->graph.nodes[0].C;
    tkm_gpu_stage_step_lr(rt, lr);
    if (h_input) {
        CUDA_CHECK(cudaMemcpyAsync(rt->d_input_f32, h_input, (size_t)in_elems * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
        k_f32_to_f16<<<(in_elems + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_input_f32, (__half*)(rt->d_arena + rt->graph.nodes[0].out_offset), in_elems, (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0);
        CUDA_CHECK(cudaGetLastError());
    }
    if (h_labels) {
        CUDA_CHECK(cudaMemcpyAsync(rt->d_labels, h_labels, tkm_gpu_runtime_label_elements(&rt->graph) * sizeof(uint8_t), cudaMemcpyHostToDevice, rt->stream));
    }
    tkm_gpu_record_full_step_stream(rt, 1);
    float h_loss = 0.0f;
    if (h_input) {
        CUDA_CHECK(cudaMemcpyAsync(rt->h_pin_loss, rt->d_loss_buf, sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
        h_loss = *rt->h_pin_loss;
    } else {
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    }
    return h_loss;
}

/* The two-step AdamW guard runs on the same device with the same initial
   tensors. Verify the optimizer update as well as the reported loss. */
int tkm_audit_compare_adamw_step(TkmRuntime *graph, TkmRuntime *eager, int step,
                                 const void **first_exec) {
    if (!graph || !eager || graph == eager || eager->graph_captured || eager->step_exec ||
        !graph->graph_captured || !graph->step_exec || !graph->step_graph ||
        graph->d_arena == eager->d_arena || graph->d_grad_arena == eager->d_grad_arena ||
        graph->d_seed == eager->d_seed ||
        !graph->d_seed || !eager->d_seed || !first_exec ||
        graph->h_sgd.count <= 0 || graph->h_sgd.count != eager->h_sgd.count) return 0;
    if (step == 1) *first_exec = graph->step_exec;
    if (*first_exec != graph->step_exec) return 0;
    CUDA_CHECK(cudaStreamSynchronize(graph->stream));
    CUDA_CHECK(cudaStreamSynchronize(eager->stream));
    uint32_t s1, s2;
    CUDA_CHECK(cudaMemcpy(&s1, graph->d_seed, sizeof(s1), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&s2, eager->d_seed, sizeof(s2), cudaMemcpyDeviceToHost));
    if (s1 != s2) return 0;

    const SgdTensorList *a = &graph->h_sgd, *b = &eager->h_sgd;
    for (int i = 0; i < a->count; ++i) {
        if (a->size[i] <= 0 || a->size[i] != b->size[i]) return 0;
        const float *left[] = {a->master[i], a->grad[i], a->vel[i], a->var[i]};
        const float *right[] = {b->master[i], b->grad[i], b->vel[i], b->var[i]};
        const char *names[] = {"weight", "gradient", "m", "v"};
        const float atol[] = {1e-4f, 1e-3f, 1e-4f, 1e-5f};
        size_t bytes = (size_t)a->size[i] * sizeof(float);
        float *values = (float*)malloc(2 * bytes);
        if (!values) return 0;
        float *other = values + a->size[i];
        for (int k = 0; k < 4; ++k) {
            if (!left[k] || !right[k] || left[k] == right[k]) { free(values); return 0; }
            CUDA_CHECK(cudaMemcpy(values, left[k], bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(other, right[k], bytes, cudaMemcpyDeviceToHost));
            for (int j = 0; j < a->size[i]; ++j) {
                if (!isfinite(values[j]) || !isfinite(other[j]) ||
                    fabsf(values[j] - other[j]) > atol[k]) {
                    fprintf(stderr, "[L1.24b] step %d tensor %d %s[%d]: graph=%g eager=%g\n",
                            step, i, names[k], j, values[j], other[j]);
                    free(values);
                    return 0;
                }
            }
        }
        free(values);
    }
    return 1;
}

static int ptr_in_range(const void *p, const void *base, size_t bytes) {
    if (!p || !base || bytes == 0) return 0;
    uintptr_t up = (uintptr_t)p, ub = (uintptr_t)base;
    return (up >= ub) && (up < ub + bytes);
}

int tkm_audit_inspect_step_graph(TkmRuntime *rt, int verbose) {
    if (!rt || !rt->graph_captured || !rt->step_graph) return 1;
    size_t num_nodes = 0;
    CUDA_CHECK(cudaGraphGetNodes(rt->step_graph, NULL, &num_nodes));
    if (num_nodes == 0) return 1;

    cudaGraphNode_t *gnodes = (cudaGraphNode_t*)calloc(num_nodes, sizeof(cudaGraphNode_t));
    CUDA_CHECK(cudaGraphGetNodes(rt->step_graph, gnodes, &num_nodes));

    int errors = 0, n_kernels = 0, n_memsets = 0, matched_nvrtc = 0;
    for (size_t k = 0; k < num_nodes; k++) {
        cudaGraphNodeType ntype;
        CUDA_CHECK(cudaGraphNodeGetType(gnodes[k], &ntype));
        if (ntype == cudaGraphNodeTypeMemset) {
            n_memsets++;
        } else if (ntype == cudaGraphNodeTypeKernel) {
            n_kernels++;
            CUDA_KERNEL_NODE_PARAMS ckp;
            memset(&ckp, 0, sizeof(ckp));
            if (cuGraphKernelNodeGetParams((CUgraphNode)gnodes[k], &ckp) != CUDA_SUCCESS) {
                continue;
            }
            for (int gid = 0; gid < rt->graph.num_groups; gid++) {
                int is_fwd = (ckp.func == rt->fwd_funcs[gid]);
                int is_bwd = (ckp.func == rt->bwd_funcs[gid]);
                if (!is_fwd && !is_bwd) continue;
                matched_nvrtc++;
                const TkmKernelSig *sig = is_fwd ? &rt->graph.groups[gid].fwd_sig : &rt->graph.groups[gid].bwd_sig;
                if ((int)ckp.gridDimX != sig->grid_x || (int)ckp.blockDimX != sig->block_x) {
                    fprintf(stderr, "  [Graph-Audit FAIL] %s grid/block mismatch: got (%u,%u), expected (%d,%d)\n",
                            sig->func_name, ckp.gridDimX, ckp.blockDimX, sig->grid_x, sig->block_x);
                    errors++;
                }
                if (!ckp.kernelParams) {
                    fprintf(stderr, "  [Graph-Audit FAIL] %s has NULL kernelParams in captured graph!\n", sig->func_name);
                    errors++;
                    continue;
                }
                for (int a = 0; a < sig->num_args; a++) {
                    void *captured_ptr = *(void * const *)ckp.kernelParams[a];
                    void *expected_ptr = tkm_gpu_resolve_arg_ptr(rt, &sig->args[a]);
                    if (!captured_ptr || captured_ptr != expected_ptr) {
                        fprintf(stderr, "  [Graph-Audit FAIL] %s arg[%d] (%s) pointer mismatch: captured=%p expected=%p\n",
                                sig->func_name, a, sig->args[a].c_name, captured_ptr, expected_ptr);
                        errors++;
                    }
                    int nid = sig->args[a].node_id;
                    if (sig->args[a].kind == KARG_IN_MAIN || sig->args[a].kind == KARG_OUT_MAIN || sig->args[a].kind == KARG_BRANCH_IN) {
                        if (nid < 0 || rt->graph.nodes[nid].out_buf_id < 0 ||
                            !ptr_in_range(captured_ptr, rt->d_arena, rt->graph.total_arena_bytes)) {
                            fprintf(stderr, "  [Graph-Audit FAIL] %s arg[%d] (%s) bound invalid/register-only arena node #%d!\n",
                                    sig->func_name, a, sig->args[a].c_name, nid);
                            errors++;
                        }
                    } else if (sig->args[a].kind == KARG_DOUT_MAIN || sig->args[a].kind == KARG_DIN_MAIN || sig->args[a].kind == KARG_DBRANCH_OUT) {
                        if (nid < 0 || rt->graph.nodes[nid].out_buf_id < 0 ||
                            !ptr_in_range(captured_ptr, rt->d_grad_arena, rt->graph.grad_arena_bytes)) {
                            fprintf(stderr, "  [Graph-Audit FAIL] %s arg[%d] (%s) bound invalid/register-only grad_arena node #%d!\n",
                                    sig->func_name, a, sig->args[a].c_name, nid);
                            errors++;
                        }
                    }
                }
            }
        }
    }

    if (n_memsets < 2) {
        fprintf(stderr, "  [Graph-Audit FAIL] Captured step graph missing mandatory arena/loss memset nodes (found %d)!\n", n_memsets);
        errors++;
    }
    if (verbose) {
        printf("  [Graph-Audit] Inspected %zu Graph nodes (%d kernels, %d memsets, %d NVRTC PlasmaGroup bindings verified) -> %s\n",
               num_nodes, n_kernels, n_memsets, matched_nvrtc, errors == 0 ? "PASS" : "FAIL!");
    }
    free(gnodes);
    return errors;
}

int tkm_audit_snapshot_weights(TkmRuntime *rt, float **out_master, uint16_t **out_fp16,
                               float **out_vel, size_t *out_total, uint32_t *out_seed) {
    if (!rt) return 0;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    size_t tot = (size_t)rt->total_sgd_elems;
    if (out_total) *out_total = tot;
    if (out_seed && rt->d_seed) {
        CUDA_CHECK(cudaMemcpy(out_seed, rt->d_seed, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    }
    if (tot == 0) return 1;
    if (out_master) *out_master = (float*)calloc(tot, sizeof(float));
    if (out_fp16)   *out_fp16   = (uint16_t*)calloc(tot, sizeof(uint16_t));
    if (out_vel)    *out_vel    = (float*)calloc(tot, sizeof(float));
    if ((out_master && !*out_master) || (out_fp16 && !*out_fp16) || (out_vel && !*out_vel)) {
        if (out_master) { free(*out_master); *out_master = NULL; }
        if (out_fp16) { free(*out_fp16); *out_fp16 = NULL; }
        if (out_vel) { free(*out_vel); *out_vel = NULL; }
        return 0;
    }
    for (int i = 0; i < rt->h_sgd.count; i++) {
        size_t off = (size_t)rt->h_sgd.offset[i], sz = (size_t)rt->h_sgd.size[i];
        if (out_master && *out_master && rt->h_sgd.master[i])
            CUDA_CHECK(cudaMemcpy(*out_master + off, rt->h_sgd.master[i], sz * sizeof(float), cudaMemcpyDeviceToHost));
        if (out_vel && *out_vel && rt->h_sgd.vel[i])
            CUDA_CHECK(cudaMemcpy(*out_vel + off, rt->h_sgd.vel[i], sz * sizeof(float), cudaMemcpyDeviceToHost));
        if (out_fp16 && *out_fp16 && rt->h_sgd.fp16_w[i])
            CUDA_CHECK(cudaMemcpy(*out_fp16 + off, rt->h_sgd.fp16_w[i], sz * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    }
    return 1;
}

/* A failed runtime probe must not masquerade as an empty device list. */
int tkm_audit_probe_devices(void) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err == cudaSuccess) return count;
    if (err == cudaErrorNoDevice) return 0;
    fprintf(stderr, "[Audit GPU] cudaGetDeviceCount failed: %s (%d): %s\n",
            cudaGetErrorName(err), (int)err, cudaGetErrorString(err));
    return -1;
}

int tkm_audit_has_gpu(void) {
    return tkm_audit_probe_devices() > 0;
}

int tkm_runtime_eval_tokens(TkmRuntime *rt, const int32_t *h_tokens, const int32_t *h_labels, int count) {
    if (!rt || !h_tokens || !h_labels || count <= 0) return 0;
    tkm_gpu_ensure_step_label_mode(rt, 1);
    int B = rt->graph.batch_size;
    if (B <= 0) return 0;
    int seq_elems = rt->graph.nodes[0].H * rt->graph.nodes[0].W;
    size_t lbl_per_ex = tkm_gpu_runtime_label_elements(&rt->graph) / (size_t)B;
    int total_correct = 0;

    CUDA_CHECK(cudaMemsetAsync(rt->d_corr_buf, 0, sizeof(int), rt->stream));
    for (int offset = 0; offset < count; offset += B) {
        int valid_examples = (count - offset < B) ? count - offset : B;
        CUDA_CHECK(cudaMemcpyAsync(rt->d_tokens_i32, h_tokens + (size_t)offset * seq_elems,
                                   (size_t)valid_examples * seq_elems * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
        if (valid_examples < B) {
            CUDA_CHECK(cudaMemsetAsync(rt->d_tokens_i32 + (size_t)valid_examples * seq_elems, 0,
                                       (size_t)(B - valid_examples) * seq_elems * sizeof(int32_t), rt->stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(rt->d_labels_i32, h_labels + (size_t)offset * lbl_per_ex,
                                   (size_t)valid_examples * lbl_per_ex * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
        if (valid_examples < B) {
            CUDA_CHECK(cudaMemsetAsync(rt->d_labels_i32 + (size_t)valid_examples * lbl_per_ex, 0xFF,
                                       (size_t)(B - valid_examples) * lbl_per_ex * sizeof(int32_t), rt->stream));
        }
        tkm_gpu_execute_forward_pass(rt, 1, valid_examples);
    }
    CUDA_CHECK(cudaMemcpyAsync(&total_correct, rt->d_corr_buf, sizeof(int), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return total_correct;
}

size_t tkm_runtime_forward_tokens(TkmRuntime *rt, const int32_t *h_tokens, float *h_output, size_t output_capacity) {
    if (!rt || !h_tokens || !h_output) return 0;
    CUDA_CHECK(cudaSetDevice(rt->device_id));
    size_t out_elems = tkm_runtime_output_elements(rt);
    if (out_elems == 0 || output_capacity < out_elems) return 0;
    size_t tok_elems = (size_t)rt->graph.batch_size * rt->graph.nodes[0].H * rt->graph.nodes[0].W;
    CUDA_CHECK(cudaMemcpyAsync(rt->d_tokens_i32, h_tokens, tok_elems * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));

    int last_id = rt->graph.num_nodes - 1;
    while (last_id > 0 && rt->graph.nodes[last_id].dead) last_id--;
    tkm_gpu_execute_forward_pass(rt, 1, rt->graph.batch_size);

    int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
    float *d_out_f32 = NULL;
    CUDA_CHECK(cudaMalloc(&d_out_f32, out_elems * sizeof(float)));
    k_f16_to_f32<<<((int)out_elems + 255) / 256, 256, 0, rt->stream>>>(
        (const __half*)(rt->d_arena + rt->graph.nodes[last_id].out_offset), d_out_f32, (int)out_elems, is_bf16);
    CUDA_CHECK(cudaMemcpyAsync(h_output, d_out_f32, out_elems * sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    CUDA_CHECK(cudaFree(d_out_f32));
    return out_elems;
}

float tkm_runtime_get_loss_scale(const TkmRuntime *rt) {
    if (!rt || !rt->d_opt_state) return 1.0f;
    TkmOptState st;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    CUDA_CHECK(cudaMemcpy(&st, rt->d_opt_state, sizeof(TkmOptState), cudaMemcpyDeviceToHost));
    return st.loss_scale;
}

int tkm_audit_inject_inf_on_next_step(TkmRuntime *rt, int enable) {
    if (!rt || !rt->d_opt_state) return 0;
    CUDA_CHECK(cudaMemcpyAsync(&rt->d_opt_state->inject_inf_once, &enable, sizeof(int), cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_audit_get_runtime_sm_count(const TkmRuntime *rt) {
    return rt ? rt->sm_count : 0;
}

void tkm_audit_set_runtime_sm_count(TkmRuntime *rt, int simulated_sm_count) {
    if (!rt) return;
    int next_sm = simulated_sm_count;
    if (next_sm <= 0) {
        int hw_sm = 32;
        if (cudaDeviceGetAttribute(&hw_sm, cudaDevAttrMultiProcessorCount, rt->device_id) != cudaSuccess || hw_sm <= 0)
            hw_sm = 32;
        next_sm = hw_sm;
    }
    if (rt->sm_count != next_sm) {
        tkm_gpu_invalidate_step_graphs(rt);
        if (rt->diff_fwd_captured) {
            CUDA_CHECK(cudaStreamSynchronize(rt->stream));
            if (rt->diff_fwd_exec)  { cudaGraphExecDestroy(rt->diff_fwd_exec);  rt->diff_fwd_exec = NULL; }
            if (rt->diff_fwd_graph) { cudaGraphDestroy(rt->diff_fwd_graph);     rt->diff_fwd_graph = NULL; }
            rt->diff_fwd_captured = 0;
        }
        rt->sm_count = next_sm;
    }
}


int tkm_st_node_has_params(const TkmRuntime *rt, int nid,
                           int *has_W, int *has_bias, int *has_w_vec, int *has_beta, int *is_aliased_W) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    if (has_W)        *has_W        = (st->d_W_master != NULL || st->d_W_h != NULL || st->d_W_q4 != NULL || st->d_W_q8 != NULL) ? 1 : 0;
    if (has_bias)     *has_bias     = (st->d_bias  != NULL) ? 1 : 0;
    if (has_w_vec)    *has_w_vec    = (st->d_w_vec != NULL) ? 1 : 0;
    if (has_beta)     *has_beta     = (st->d_beta  != NULL) ? 1 : 0;
    if (is_aliased_W) *is_aliased_W = st->aliased_weights ? 1 : 0;
    return 1;
}

int tkm_st_node_quant_info(const TkmRuntime *rt, int nid,
                           int *quant_type, int *group_size, int *in_dim, int *out_dim) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    if (quant_type) *quant_type = st->quant_type;
    if (group_size) *group_size = st->quant_group_size;
    if (in_dim)     *in_dim     = st->in_dim;
    if (out_dim)    *out_dim    = st->out_dim;
    return 1;
}

int tkm_st_node_hook_w_info(const TkmRuntime *rt, int nid, int *w1_len, int *w2_len) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    if (w1_len) *w1_len = (st->d_hook_w  && st->hook_w_len  > 0) ? st->hook_w_len  : 0;
    if (w2_len) *w2_len = (st->d_hook_w2 && st->hook_w2_len > 0) ? st->hook_w2_len : 0;
    return 1;
}

int tkm_st_read_hook_weights(TkmRuntime *rt, int nid, float *h_w1, float *h_w2) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    CUDA_CHECK(cudaSetDevice(rt->device_id));
    NodeGpuState *st = &rt->nstate[nid];
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    if (h_w1 && st->d_hook_w && st->hook_w_len > 0) {
        CUDA_CHECK(cudaMemcpy(h_w1, st->d_hook_w, (size_t)st->hook_w_len * sizeof(float), cudaMemcpyDeviceToHost));
    }
    if (h_w2 && st->d_hook_w2 && st->hook_w2_len > 0) {
        CUDA_CHECK(cudaMemcpy(h_w2, st->d_hook_w2, (size_t)st->hook_w2_len * sizeof(float), cudaMemcpyDeviceToHost));
    }
    return 1;
}

int tkm_st_write_hook_weights(TkmRuntime *rt, int nid, const float *h_w1, const float *h_w2) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    CUDA_CHECK(cudaSetDevice(rt->device_id));
    NodeGpuState *st = &rt->nstate[nid];
    if (h_w1 && st->d_hook_w && st->hook_w_len > 0) {
        CUDA_CHECK(cudaMemcpyAsync(st->d_hook_w, h_w1, (size_t)st->hook_w_len * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
    }
    if (h_w2 && st->d_hook_w2 && st->hook_w2_len > 0) {
        CUDA_CHECK(cudaMemcpyAsync(st->d_hook_w2, h_w2, (size_t)st->hook_w2_len * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

static inline float st_half_bits_to_f32(uint16_t bits) {
    uint32_t s = ((uint32_t)(bits & 0x8000u)) << 16;
    uint32_t e = (bits >> 10) & 0x1Fu;
    uint32_t m = bits & 0x03FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
            int shift = 14;
            while ((m & 0x0400u) == 0) { m <<= 1; shift++; }
            m &= 0x03FFu;
            f = s | ((uint32_t)(127 - shift) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &f, sizeof(float));
    return out;
}

int tkm_st_read_w4a16_node(TkmRuntime *rt, int nid,
                           uint32_t *h_q4, uint16_t *h_scales, uint8_t *h_zeros) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    if (st->quant_type != TKM_QUANT_W4A16 || !st->d_W_q4) return 0;
    int is_emb = (rt->graph.nodes[nid].op == OP_EMBEDDING);
    int K = is_emb ? st->out_dim : st->in_dim;
    int N_out = is_emb ? st->in_dim : st->out_dim;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    size_t n_words = (size_t)N_out * (size_t)(K / 8);
    size_t n_grp   = (size_t)N_out * (size_t)(K / st->quant_group_size);
    if (h_q4)     CUDA_CHECK(cudaMemcpy(h_q4,     st->d_W_q4,     n_words * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (h_scales) CUDA_CHECK(cudaMemcpy(h_scales, st->d_W_qscales,n_grp   * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    if (h_zeros)  CUDA_CHECK(cudaMemcpy(h_zeros,  st->d_W_qzeros, n_grp   * sizeof(uint8_t),  cudaMemcpyDeviceToHost));
    return 1;
}

int tkm_st_write_w4a16_node(TkmRuntime *rt, int nid,
                            const uint32_t *h_q4, const uint16_t *h_scales, const uint8_t *h_zeros) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    NodeGpuState *st = &rt->nstate[nid];
    if (st->quant_type != TKM_QUANT_W4A16 || !st->d_W_q4) return 0;
    int is_emb = (rt->graph.nodes[nid].op == OP_EMBEDDING);
    int K = is_emb ? st->out_dim : st->in_dim;
    int N_out = is_emb ? st->in_dim : st->out_dim;
    size_t n_words = (size_t)N_out * (size_t)(K / 8);
    size_t n_grp   = (size_t)N_out * (size_t)(K / st->quant_group_size);
    if (h_q4)     CUDA_CHECK(cudaMemcpyAsync(st->d_W_q4,     h_q4,     n_words * sizeof(uint32_t), cudaMemcpyHostToDevice, rt->stream));
    if (h_scales) CUDA_CHECK(cudaMemcpyAsync(st->d_W_qscales,h_scales, n_grp   * sizeof(uint16_t), cudaMemcpyHostToDevice, rt->stream));
    if (h_zeros)  CUDA_CHECK(cudaMemcpyAsync(st->d_W_qzeros, h_zeros,  n_grp   * sizeof(uint8_t),  cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_st_write_w4a16_slice(TkmRuntime *rt, int nid, int col_offset, int col_count,
                             const uint32_t *h_q4_slice, const uint16_t *h_scales_slice, const uint8_t *h_zeros_slice) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    NodeGpuState *st = &rt->nstate[nid];
    if (st->quant_type != TKM_QUANT_W4A16 || !st->d_W_q4) return 0;
    int is_emb = (rt->graph.nodes[nid].op == OP_EMBEDDING);
    int K = is_emb ? st->out_dim : st->in_dim;
    int N_out = is_emb ? st->in_dim : st->out_dim;
    if (col_offset < 0 || col_count <= 0 || col_offset + col_count > N_out) return 0;
    size_t k8 = (size_t)(K / 8);
    size_t ng = (size_t)(K / st->quant_group_size);
    if (h_q4_slice) {
        CUDA_CHECK(cudaMemcpyAsync(st->d_W_q4 + (size_t)col_offset * k8, h_q4_slice,
                                   (size_t)col_count * k8 * sizeof(uint32_t), cudaMemcpyHostToDevice, rt->stream));
    }
    if (h_scales_slice) {
        CUDA_CHECK(cudaMemcpyAsync(st->d_W_qscales + (size_t)col_offset * ng, h_scales_slice,
                                   (size_t)col_count * ng * sizeof(uint16_t), cudaMemcpyHostToDevice, rt->stream));
    }
    if (h_zeros_slice) {
        CUDA_CHECK(cudaMemcpyAsync(st->d_W_qzeros + (size_t)col_offset * ng, h_zeros_slice,
                                   (size_t)col_count * ng * sizeof(uint8_t), cudaMemcpyHostToDevice, rt->stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_st_read_w8a16_node(TkmRuntime *rt, int nid, int8_t *h_q8, uint16_t *h_scales) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    if (st->quant_type != TKM_QUANT_W8A16 || !st->d_W_q8) return 0;
    int is_emb = (rt->graph.nodes[nid].op == OP_EMBEDDING);
    int K = is_emb ? st->out_dim : st->in_dim;
    int N_out = is_emb ? st->in_dim : st->out_dim;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    size_t n_elems = (size_t)N_out * (size_t)K;
    size_t n_grp   = (size_t)N_out * (size_t)(K / st->quant_group_size);
    if (h_q8)     CUDA_CHECK(cudaMemcpy(h_q8,     st->d_W_q8,     n_elems * sizeof(int8_t),   cudaMemcpyDeviceToHost));
    if (h_scales) CUDA_CHECK(cudaMemcpy(h_scales, st->d_W_qscales,n_grp   * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    return 1;
}

int tkm_st_write_w8a16_node(TkmRuntime *rt, int nid, const int8_t *h_q8, const uint16_t *h_scales) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    NodeGpuState *st = &rt->nstate[nid];
    if (st->quant_type != TKM_QUANT_W8A16 || !st->d_W_q8) return 0;
    int is_emb = (rt->graph.nodes[nid].op == OP_EMBEDDING);
    int K = is_emb ? st->out_dim : st->in_dim;
    int N_out = is_emb ? st->in_dim : st->out_dim;
    size_t n_elems = (size_t)N_out * (size_t)K;
    size_t n_grp   = (size_t)N_out * (size_t)(K / st->quant_group_size);
    if (h_q8)     CUDA_CHECK(cudaMemcpyAsync(st->d_W_q8,     h_q8,     n_elems * sizeof(int8_t),   cudaMemcpyHostToDevice, rt->stream));
    if (h_scales) CUDA_CHECK(cudaMemcpyAsync(st->d_W_qscales,h_scales, n_grp   * sizeof(uint16_t), cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_st_write_w8a16_slice(TkmRuntime *rt, int nid, int col_offset, int col_count,
                             const int8_t *h_q8_slice, const uint16_t *h_scales_slice) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    NodeGpuState *st = &rt->nstate[nid];
    if (st->quant_type != TKM_QUANT_W8A16 || !st->d_W_q8) return 0;
    int is_emb = (rt->graph.nodes[nid].op == OP_EMBEDDING);
    int K = is_emb ? st->out_dim : st->in_dim;
    int N_out = is_emb ? st->in_dim : st->out_dim;
    if (col_offset < 0 || col_count <= 0 || col_offset + col_count > N_out) return 0;
    size_t ng = (size_t)(K / st->quant_group_size);
    if (h_q8_slice) {
        CUDA_CHECK(cudaMemcpyAsync(st->d_W_q8 + (size_t)col_offset * (size_t)K, h_q8_slice,
                                   (size_t)col_count * (size_t)K * sizeof(int8_t), cudaMemcpyHostToDevice, rt->stream));
    }
    if (h_scales_slice) {
        CUDA_CHECK(cudaMemcpyAsync(st->d_W_qscales + (size_t)col_offset * ng, h_scales_slice,
                                   (size_t)col_count * ng * sizeof(uint16_t), cudaMemcpyHostToDevice, rt->stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_audit_dequant_w4a16_to_f32(TkmRuntime *rt, int nid, float *h_W_kn) {
    if (!rt || !h_W_kn || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    if (st->quant_type != TKM_QUANT_W4A16 || !st->d_W_q4) return 0;
    int is_emb = (rt->graph.nodes[nid].op == OP_EMBEDDING);
    int K = is_emb ? st->out_dim : st->in_dim;
    int N_out = is_emb ? st->in_dim : st->out_dim;
    int gs = st->quant_group_size;
    size_t K8 = (size_t)(K / 8);
    size_t ng = (size_t)(K / gs);
    uint32_t *hq = (uint32_t*)malloc((size_t)N_out * K8 * sizeof(uint32_t));
    uint16_t *hs = (uint16_t*)malloc((size_t)N_out * ng * sizeof(uint16_t));
    uint8_t  *hz = (uint8_t*)malloc((size_t)N_out * ng * sizeof(uint8_t));
    if (!hq || !hs || !hz) { free(hq); free(hs); free(hz); return 0; }
    if (!tkm_st_read_w4a16_node(rt, nid, hq, hs, hz)) { free(hq); free(hs); free(hz); return 0; }
    for (int n = 0; n < N_out; n++) {
        const uint32_t *qrow = hq + (size_t)n * K8;
        const uint16_t *srow = hs + (size_t)n * ng;
        const uint8_t  *zrow = hz + (size_t)n * ng;
        for (int k8 = 0; k8 < (int)K8; k8++) {
            uint32_t pq = qrow[k8];
            int g = (k8 << 3) / gs;
            float s = st_half_bits_to_f32(srow[g]);
            float z = (float)zrow[g];
            int k_base = k8 << 3;
            for (int q = 0; q < 8; q++) {
                float w = ((float)((pq >> (4 * q)) & 0xFu) - z) * s;
                size_t idx = is_emb ? ((size_t)n * (size_t)K + (size_t)(k_base + q))
                                    : ((size_t)(k_base + q) * (size_t)N_out + (size_t)n);
                h_W_kn[idx] = w;
            }
        }
    }
    free(hq); free(hs); free(hz);
    return 1;
}

int tkm_audit_dequant_w8a16_to_f32(TkmRuntime *rt, int nid, float *h_W_kn) {
    if (!rt || !h_W_kn || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    if (st->quant_type != TKM_QUANT_W8A16 || !st->d_W_q8) return 0;
    int is_emb = (rt->graph.nodes[nid].op == OP_EMBEDDING);
    int K = is_emb ? st->out_dim : st->in_dim;
    int N_out = is_emb ? st->in_dim : st->out_dim;
    int gs = st->quant_group_size;
    size_t ng = (size_t)(K / gs);
    int8_t   *hq = (int8_t*)malloc((size_t)N_out * (size_t)K * sizeof(int8_t));
    uint16_t *hs = (uint16_t*)malloc((size_t)N_out * ng * sizeof(uint16_t));
    if (!hq || !hs) { free(hq); free(hs); return 0; }
    if (!tkm_st_read_w8a16_node(rt, nid, hq, hs)) { free(hq); free(hs); return 0; }
    for (int n = 0; n < N_out; n++) {
        const int8_t   *qrow = hq + (size_t)n * (size_t)K;
        const uint16_t *srow = hs + (size_t)n * ng;
        for (int k = 0; k < K; k++) {
            int g = k / gs;
            float s = st_half_bits_to_f32(srow[g]);
            float w = (float)qrow[k] * s;
            size_t idx = is_emb ? ((size_t)n * (size_t)K + (size_t)k)
                                : ((size_t)k * (size_t)N_out + (size_t)n);
            h_W_kn[idx] = w;
        }
    }
    free(hq); free(hs);
    return 1;
}

int tkm_st_node_lora_info(const TkmRuntime *rt, int nid,
                          int *lora_r, float *lora_alpha, int *num_slices, int *slice_n, int *in_dim) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    if (lora_r)     *lora_r     = st->lora_r;
    if (lora_alpha) *lora_alpha = st->lora_alpha;
    if (num_slices) *num_slices = st->lora_slices;
    if (in_dim)     *in_dim     = st->in_dim;
    if (slice_n) {
        for (int s = 0; s < 3; s++) slice_n[s] = st->lora_slice_n[s];
    }
    return 1;
}

static void read_param_f32_or_f16(const TkmRuntime *rt, const float *d_m, const __half *d_h, int n, float *h_out) {
    if (!rt || !h_out || n <= 0) return;
    cudaStream_t stream = rt->stream;
    int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
    if (d_m) {
        CUDA_CHECK(cudaMemcpy(h_out, d_m, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost));
    } else if (d_h) {
        float *d_tmp = NULL;
        CUDA_CHECK(cudaMalloc(&d_tmp, (size_t)n * sizeof(float)));
        k_f16_to_f32<<<(n + 255) / 256, 256, 0, stream>>>(d_h, d_tmp, n, is_bf16);
        CUDA_CHECK(cudaMemcpyAsync(h_out, d_tmp, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(d_tmp));
    }
}

static void write_param_f32_or_f16(const TkmRuntime *rt, float *d_m, __half *d_h, int n, const float *h_in) {
    if (!rt || !h_in || n <= 0) return;
    cudaStream_t stream = rt->stream;
    int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
    if (d_m) {
        CUDA_CHECK(cudaMemcpyAsync(d_m, h_in, (size_t)n * sizeof(float), cudaMemcpyHostToDevice, stream));
        if (d_h) k_f32_to_f16<<<(n + 255) / 256, 256, 0, stream>>>(d_m, d_h, n, is_bf16);
    } else if (d_h) {
        float *d_tmp = NULL;
        CUDA_CHECK(cudaMalloc(&d_tmp, (size_t)n * sizeof(float)));
        CUDA_CHECK(cudaMemcpyAsync(d_tmp, h_in, (size_t)n * sizeof(float), cudaMemcpyHostToDevice, stream));
        k_f32_to_f16<<<(n + 255) / 256, 256, 0, stream>>>(d_tmp, d_h, n, is_bf16);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(d_tmp));
    }
}

int tkm_st_read_lora_slice(TkmRuntime *rt, int nid, int slice_idx, float *h_A, float *h_B) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    if (st->lora_r <= 0 || slice_idx < 0 || slice_idx >= st->lora_slices) return 0;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    int k_in = (st->lora_slice_k[slice_idx] > 0) ? st->lora_slice_k[slice_idx] : st->in_dim;
    int nA = k_in * st->lora_r;
    int nB = st->lora_r * st->lora_slice_n[slice_idx];
    read_param_f32_or_f16(rt, st->d_lora_A_master[slice_idx], st->d_lora_A_h[slice_idx], nA, h_A);
    read_param_f32_or_f16(rt, st->d_lora_B_master[slice_idx], st->d_lora_B_h[slice_idx], nB, h_B);
    return 1;
}

int tkm_st_write_lora_slice(TkmRuntime *rt, int nid, int slice_idx, const float *h_A, const float *h_B) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    NodeGpuState *st = &rt->nstate[nid];
    if (st->lora_r <= 0 || slice_idx < 0 || slice_idx >= st->lora_slices) return 0;
    int k_in = (st->lora_slice_k[slice_idx] > 0) ? st->lora_slice_k[slice_idx] : st->in_dim;
    int nA = k_in * st->lora_r;
    int nB = st->lora_r * st->lora_slice_n[slice_idx];
    write_param_f32_or_f16(rt, st->d_lora_A_master[slice_idx], st->d_lora_A_h[slice_idx], nA, h_A);
    write_param_f32_or_f16(rt, st->d_lora_B_master[slice_idx], st->d_lora_B_h[slice_idx], nB, h_B);
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_audit_read_lora_grads(TkmRuntime *rt, int nid, int slice_idx, float *h_dA, float *h_dB) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    if (st->lora_r <= 0 || slice_idx < 0 || slice_idx >= st->lora_slices) return 0;
    if ((!h_dA && !h_dB) || (h_dA && !st->d_lora_dA[slice_idx]) ||
        (h_dB && !st->d_lora_dB[slice_idx])) return 0;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    int k_in = (st->lora_slice_k[slice_idx] > 0) ? st->lora_slice_k[slice_idx] : st->in_dim;
    int nA = k_in * st->lora_r;
    int nB = st->lora_r * st->lora_slice_n[slice_idx];
    if (h_dA) {
        CUDA_CHECK(cudaMemcpy(h_dA, st->d_lora_dA[slice_idx], (size_t)nA * sizeof(float), cudaMemcpyDeviceToHost));
    }
    if (h_dB) {
        CUDA_CHECK(cudaMemcpy(h_dB, st->d_lora_dB[slice_idx], (size_t)nB * sizeof(float), cudaMemcpyDeviceToHost));
    }
    return 1;
}


/* =========================================================================
   v10.0.0 Sparse MoE (OP_MOE_FFN) Internal Serialization & Audit Bridges
   ========================================================================= */
int tkm_st_node_moe_info(const TkmRuntime *rt, int nid,
                         int *experts, int *top_k, int *interm, int *norm_topk,
                         int *in_dim, int *quant_type, int *group_size) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const TkmNode *n = &rt->graph.nodes[nid];
    if (n->dead || n->op != OP_MOE_FFN) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    if (experts)    *experts    = n->moe_experts;
    if (top_k)      *top_k      = n->moe_top_k;
    if (interm)     *interm     = n->moe_interm;
    if (norm_topk)  *norm_topk  = n->moe_norm_topk;
    if (in_dim)     *in_dim     = st->in_dim;
    if (quant_type) *quant_type = st->quant_type;
    if (group_size) *group_size = st->quant_group_size;
    return 1;
}

int tkm_runtime_enable_moe_host_offload(TkmRuntime *rt, int enable) {
    if (!rt) return 0;
    if (enable && rt->training_enabled) return 0;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));

    int any_moe = 0;
    for (int nid = 1; nid < rt->graph.num_nodes; nid++) {
        const TkmNode *n = &rt->graph.nodes[nid];
        if (n->dead || n->op != OP_MOE_FFN) continue;
        any_moe = 1;
        NodeGpuState *st = &rt->nstate[nid];
        int C = st->in_dim, E = n->moe_experts, K_top = n->moe_top_k;
        int D = n->moe_interm, S = n->moe_shared_interm;
        int has_sg = (S > 0 && n->moe_shared_gate) ? 1 : 0;

        if (enable && !st->moe_offloaded) {
            if (!rt->moe_xfer_stream) {
                CUDA_CHECK(cudaStreamCreateWithFlags(&rt->moe_xfer_stream, cudaStreamNonBlocking));
                for (int s = 0; s < 2; s++) {
                    CUDA_CHECK(cudaEventCreateWithFlags(&rt->moe_xfer_done[s], cudaEventDisableTiming));
                    CUDA_CHECK(cudaEventCreateWithFlags(&rt->moe_comp_done[s], cudaEventDisableTiming));
                }
            }
            if (!st->h_pin_moe_topk_idx) {
                CUDA_CHECK(cudaHostAlloc(&st->h_pin_moe_topk_idx,
                                         (size_t)st->moe_max_rows * (size_t)K_top * sizeof(int32_t),
                                         cudaHostAllocDefault));
            }
            if (st->quant_type == TKM_QUANT_W4A16) {
                int gs = st->quant_group_size;
                size_t gu_w = (size_t)(2 * D) * (size_t)(C / 8);
                size_t gu_g = (size_t)(2 * D) * (size_t)(C / gs);
                size_t dn_w = (size_t)C * (size_t)(D / 8);
                size_t dn_g = (size_t)C * (size_t)(D / gs);
                CUDA_CHECK(cudaHostAlloc(&st->h_pin_moe_gu,    (size_t)E * gu_w * sizeof(uint32_t), cudaHostAllocDefault));
                CUDA_CHECK(cudaHostAlloc(&st->h_pin_moe_gu_sc, (size_t)E * gu_g * sizeof(__half),   cudaHostAllocDefault));
                CUDA_CHECK(cudaHostAlloc(&st->h_pin_moe_gu_zp, (size_t)E * gu_g * sizeof(uint8_t),  cudaHostAllocDefault));
                CUDA_CHECK(cudaHostAlloc(&st->h_pin_moe_dn,    (size_t)E * dn_w * sizeof(uint32_t), cudaHostAllocDefault));
                CUDA_CHECK(cudaHostAlloc(&st->h_pin_moe_dn_sc, (size_t)E * dn_g * sizeof(__half),   cudaHostAllocDefault));
                CUDA_CHECK(cudaHostAlloc(&st->h_pin_moe_dn_zp, (size_t)E * dn_g * sizeof(uint8_t),  cudaHostAllocDefault));
                CUDA_CHECK(cudaMemcpy(st->h_pin_moe_gu,    st->d_W_q4,          (size_t)E * gu_w * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(st->h_pin_moe_gu_sc, st->d_W_qscales,     (size_t)E * gu_g * sizeof(__half),   cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(st->h_pin_moe_gu_zp, st->d_W_qzeros,      (size_t)E * gu_g * sizeof(uint8_t),  cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(st->h_pin_moe_dn,    st->d_moe_down_q4,   (size_t)E * dn_w * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(st->h_pin_moe_dn_sc, st->d_moe_down_qscales,(size_t)E * dn_g * sizeof(__half), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(st->h_pin_moe_dn_zp, st->d_moe_down_qzeros, (size_t)E * dn_g * sizeof(uint8_t),cudaMemcpyDeviceToHost));
                cudaFree(st->d_W_q4);          st->d_W_q4 = NULL;
                cudaFree(st->d_W_qscales);     st->d_W_qscales = NULL;
                cudaFree(st->d_W_qzeros);      st->d_W_qzeros = NULL;
                cudaFree(st->d_moe_down_q4);   st->d_moe_down_q4 = NULL;
                cudaFree(st->d_moe_down_qscales); st->d_moe_down_qscales = NULL;
                cudaFree(st->d_moe_down_qzeros);  st->d_moe_down_qzeros = NULL;
                for (int s = 0; s < 2; s++) {
                    CUDA_CHECK(cudaMalloc(&st->d_moe_stage_gu[s],    gu_w * sizeof(uint32_t)));
                    CUDA_CHECK(cudaMalloc(&st->d_moe_stage_gu_sc[s], gu_g * sizeof(__half)));
                    CUDA_CHECK(cudaMalloc(&st->d_moe_stage_gu_zp[s], gu_g * sizeof(uint8_t)));
                    CUDA_CHECK(cudaMalloc(&st->d_moe_stage_dn[s],    dn_w * sizeof(uint32_t)));
                    CUDA_CHECK(cudaMalloc(&st->d_moe_stage_dn_sc[s], dn_g * sizeof(__half)));
                    CUDA_CHECK(cudaMalloc(&st->d_moe_stage_dn_zp[s], dn_g * sizeof(uint8_t)));
                }
            } else if (st->quant_type == TKM_QUANT_W8A16) {
                int gs = st->quant_group_size;
                size_t gu_e = (size_t)(2 * D) * (size_t)C;
                size_t gu_g = (size_t)(2 * D) * (size_t)(C / gs);
                size_t dn_e = (size_t)C * (size_t)D;
                size_t dn_g = (size_t)C * (size_t)(D / gs);
                CUDA_CHECK(cudaHostAlloc(&st->h_pin_moe_gu,    (size_t)E * gu_e * sizeof(int8_t), cudaHostAllocDefault));
                CUDA_CHECK(cudaHostAlloc(&st->h_pin_moe_gu_sc, (size_t)E * gu_g * sizeof(__half), cudaHostAllocDefault));
                CUDA_CHECK(cudaHostAlloc(&st->h_pin_moe_dn,    (size_t)E * dn_e * sizeof(int8_t), cudaHostAllocDefault));
                CUDA_CHECK(cudaHostAlloc(&st->h_pin_moe_dn_sc, (size_t)E * dn_g * sizeof(__half), cudaHostAllocDefault));
                CUDA_CHECK(cudaMemcpy(st->h_pin_moe_gu,    st->d_W_q8,            (size_t)E * gu_e * sizeof(int8_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(st->h_pin_moe_gu_sc, st->d_W_qscales,       (size_t)E * gu_g * sizeof(__half), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(st->h_pin_moe_dn,    st->d_moe_down_q8,     (size_t)E * dn_e * sizeof(int8_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(st->h_pin_moe_dn_sc, st->d_moe_down_qscales,(size_t)E * dn_g * sizeof(__half), cudaMemcpyDeviceToHost));
                cudaFree(st->d_W_q8);             st->d_W_q8 = NULL;
                cudaFree(st->d_W_qscales);        st->d_W_qscales = NULL;
                cudaFree(st->d_moe_down_q8);      st->d_moe_down_q8 = NULL;
                cudaFree(st->d_moe_down_qscales); st->d_moe_down_qscales = NULL;
                for (int s = 0; s < 2; s++) {
                    CUDA_CHECK(cudaMalloc(&st->d_moe_stage_gu[s],    gu_e * sizeof(int8_t)));
                    CUDA_CHECK(cudaMalloc(&st->d_moe_stage_gu_sc[s], gu_g * sizeof(__half)));
                    CUDA_CHECK(cudaMalloc(&st->d_moe_stage_dn[s],    dn_e * sizeof(int8_t)));
                    CUDA_CHECK(cudaMalloc(&st->d_moe_stage_dn_sc[s], dn_g * sizeof(__half)));
                }
            } else {
                size_t r_elems  = (size_t)C * (size_t)E;
                size_t gu_e     = (size_t)C * (size_t)(2 * D);
                size_t dn_e     = (size_t)D * (size_t)C;
                size_t gu_elems = (size_t)E * gu_e;
                size_t dn_elems = (size_t)E * dn_e;
                size_t sh_elems = (S > 0) ? ((size_t)C * (size_t)(3 * S + has_sg)) : 0;
                CUDA_CHECK(cudaHostAlloc(&st->h_pin_moe_gu, gu_elems * sizeof(__half), cudaHostAllocDefault));
                CUDA_CHECK(cudaHostAlloc(&st->h_pin_moe_dn, dn_elems * sizeof(__half), cudaHostAllocDefault));
                CUDA_CHECK(cudaMemcpy(st->h_pin_moe_gu, st->d_W_h + r_elems,            gu_elems * sizeof(__half), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(st->h_pin_moe_dn, st->d_W_h + r_elems + gu_elems, dn_elems * sizeof(__half), cudaMemcpyDeviceToHost));
                __half *new_W_h = NULL;
                CUDA_CHECK(cudaMalloc(&new_W_h, (r_elems + sh_elems) * sizeof(__half)));
                CUDA_CHECK(cudaMemcpy(new_W_h, st->d_W_h, r_elems * sizeof(__half), cudaMemcpyDeviceToDevice));
                if (sh_elems > 0) {
                    CUDA_CHECK(cudaMemcpy(new_W_h + r_elems, st->d_W_h + r_elems + gu_elems + dn_elems,
                                          sh_elems * sizeof(__half), cudaMemcpyDeviceToDevice));
                }
                cudaFree(st->d_W_h);
                st->d_W_h = new_W_h;
                for (int s = 0; s < 2; s++) {
                    CUDA_CHECK(cudaMalloc(&st->d_moe_stage_gu[s], gu_e * sizeof(__half)));
                    CUDA_CHECK(cudaMalloc(&st->d_moe_stage_dn[s], dn_e * sizeof(__half)));
                }
            }
            st->moe_offloaded = 1;
        } else if (!enable && st->moe_offloaded) {
            if (st->quant_type == TKM_QUANT_W4A16) {
                int gs = st->quant_group_size;
                size_t gu_w = (size_t)E * (size_t)(2 * D) * (size_t)(C / 8);
                size_t gu_g = (size_t)E * (size_t)(2 * D) * (size_t)(C / gs);
                size_t dn_w = (size_t)E * (size_t)C * (size_t)(D / 8);
                size_t dn_g = (size_t)E * (size_t)C * (size_t)(D / gs);
                CUDA_CHECK(cudaMalloc(&st->d_W_q4,             gu_w * sizeof(uint32_t)));
                CUDA_CHECK(cudaMalloc(&st->d_W_qscales,        gu_g * sizeof(__half)));
                CUDA_CHECK(cudaMalloc(&st->d_W_qzeros,         gu_g * sizeof(uint8_t)));
                CUDA_CHECK(cudaMalloc(&st->d_moe_down_q4,      dn_w * sizeof(uint32_t)));
                CUDA_CHECK(cudaMalloc(&st->d_moe_down_qscales, dn_g * sizeof(__half)));
                CUDA_CHECK(cudaMalloc(&st->d_moe_down_qzeros,  dn_g * sizeof(uint8_t)));
                CUDA_CHECK(cudaMemcpy(st->d_W_q4,             st->h_pin_moe_gu,    gu_w * sizeof(uint32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(st->d_W_qscales,        st->h_pin_moe_gu_sc, gu_g * sizeof(__half),   cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(st->d_W_qzeros,         st->h_pin_moe_gu_zp, gu_g * sizeof(uint8_t),  cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(st->d_moe_down_q4,      st->h_pin_moe_dn,    dn_w * sizeof(uint32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(st->d_moe_down_qscales, st->h_pin_moe_dn_sc, dn_g * sizeof(__half),   cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(st->d_moe_down_qzeros,  st->h_pin_moe_dn_zp, dn_g * sizeof(uint8_t),  cudaMemcpyHostToDevice));
            } else if (st->quant_type == TKM_QUANT_W8A16) {
                int gs = st->quant_group_size;
                size_t gu_e = (size_t)E * (size_t)(2 * D) * (size_t)C;
                size_t gu_g = (size_t)E * (size_t)(2 * D) * (size_t)(C / gs);
                size_t dn_e = (size_t)E * (size_t)C * (size_t)D;
                size_t dn_g = (size_t)E * (size_t)C * (size_t)(D / gs);
                CUDA_CHECK(cudaMalloc(&st->d_W_q8,             gu_e * sizeof(int8_t)));
                CUDA_CHECK(cudaMalloc(&st->d_W_qscales,        gu_g * sizeof(__half)));
                CUDA_CHECK(cudaMalloc(&st->d_moe_down_q8,      dn_e * sizeof(int8_t)));
                CUDA_CHECK(cudaMalloc(&st->d_moe_down_qscales, dn_g * sizeof(__half)));
                CUDA_CHECK(cudaMemcpy(st->d_W_q8,             st->h_pin_moe_gu,    gu_e * sizeof(int8_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(st->d_W_qscales,        st->h_pin_moe_gu_sc, gu_g * sizeof(__half), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(st->d_moe_down_q8,      st->h_pin_moe_dn,    dn_e * sizeof(int8_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(st->d_moe_down_qscales, st->h_pin_moe_dn_sc, dn_g * sizeof(__half), cudaMemcpyHostToDevice));
            } else {
                size_t r_elems  = (size_t)C * (size_t)E;
                size_t gu_elems = (size_t)E * (size_t)C * (size_t)(2 * D);
                size_t dn_elems = (size_t)E * (size_t)D * (size_t)C;
                size_t sh_elems = (S > 0) ? ((size_t)C * (size_t)(3 * S + has_sg)) : 0;
                __half *full_W_h = NULL;
                CUDA_CHECK(cudaMalloc(&full_W_h, (r_elems + gu_elems + dn_elems + sh_elems) * sizeof(__half)));
                CUDA_CHECK(cudaMemcpy(full_W_h, st->d_W_h, r_elems * sizeof(__half), cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpy(full_W_h + r_elems, st->h_pin_moe_gu, gu_elems * sizeof(__half), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(full_W_h + r_elems + gu_elems, st->h_pin_moe_dn, dn_elems * sizeof(__half), cudaMemcpyHostToDevice));
                if (sh_elems > 0) {
                    CUDA_CHECK(cudaMemcpy(full_W_h + r_elems + gu_elems + dn_elems, st->d_W_h + r_elems,
                                          sh_elems * sizeof(__half), cudaMemcpyDeviceToDevice));
                }
                cudaFree(st->d_W_h);
                st->d_W_h = full_W_h;
            }
            if (st->h_pin_moe_gu)    { cudaFreeHost(st->h_pin_moe_gu);    st->h_pin_moe_gu = NULL; }
            if (st->h_pin_moe_gu_sc) { cudaFreeHost(st->h_pin_moe_gu_sc); st->h_pin_moe_gu_sc = NULL; }
            if (st->h_pin_moe_gu_zp) { cudaFreeHost(st->h_pin_moe_gu_zp); st->h_pin_moe_gu_zp = NULL; }
            if (st->h_pin_moe_dn)    { cudaFreeHost(st->h_pin_moe_dn);    st->h_pin_moe_dn = NULL; }
            if (st->h_pin_moe_dn_sc) { cudaFreeHost(st->h_pin_moe_dn_sc); st->h_pin_moe_dn_sc = NULL; }
            if (st->h_pin_moe_dn_zp) { cudaFreeHost(st->h_pin_moe_dn_zp); st->h_pin_moe_dn_zp = NULL; }
            for (int s = 0; s < 2; s++) {
                if (st->d_moe_stage_gu[s])    { cudaFree(st->d_moe_stage_gu[s]);    st->d_moe_stage_gu[s] = NULL; }
                if (st->d_moe_stage_gu_sc[s]) { cudaFree(st->d_moe_stage_gu_sc[s]); st->d_moe_stage_gu_sc[s] = NULL; }
                if (st->d_moe_stage_gu_zp[s]) { cudaFree(st->d_moe_stage_gu_zp[s]); st->d_moe_stage_gu_zp[s] = NULL; }
                if (st->d_moe_stage_dn[s])    { cudaFree(st->d_moe_stage_dn[s]);    st->d_moe_stage_dn[s] = NULL; }
                if (st->d_moe_stage_dn_sc[s]) { cudaFree(st->d_moe_stage_dn_sc[s]); st->d_moe_stage_dn_sc[s] = NULL; }
                if (st->d_moe_stage_dn_zp[s]) { cudaFree(st->d_moe_stage_dn_zp[s]); st->d_moe_stage_dn_zp[s] = NULL; }
            }
            st->moe_offloaded = 0;
        }
    }
    if (!any_moe) return 0;

    rt->has_moe_offload = enable ? 1 : 0;
    if (rt->kv.enabled) {
        if (enable) {
            if (rt->kv.decode_exec)   { cudaGraphExecDestroy(rt->kv.decode_exec); rt->kv.decode_exec = NULL; }
            if (rt->kv.decode_cgraph) { cudaGraphDestroy(rt->kv.decode_cgraph);   rt->kv.decode_cgraph = NULL; }
            if (rt->kv.spec_exec)     { cudaGraphExecDestroy(rt->kv.spec_exec);   rt->kv.spec_exec = NULL; }
            if (rt->kv.spec_cgraph)   { cudaGraphDestroy(rt->kv.spec_cgraph);     rt->kv.spec_cgraph = NULL; }
            rt->kv.spec_captured = 0;
        } else if (!rt->kv.decode_exec && rt->kv.decode_captured) {
            CUDA_CHECK(cudaStreamBeginCapture(rt->stream, cudaStreamCaptureModeGlobal));
            tkm_gpu_record_decode_step_stream(rt);
            CUDA_CHECK(cudaStreamEndCapture(rt->stream, &rt->kv.decode_cgraph));
            CUDA_CHECK(tkm_graph_instantiate(&rt->kv.decode_exec, rt->kv.decode_cgraph));
            CUDA_CHECK(cudaStreamSynchronize(rt->stream));
        }
    }
    return 1;
}

int tkm_runtime_is_moe_host_offloaded(const TkmRuntime *rt) {
    return (rt && rt->has_moe_offload) ? 1 : 0;
}

int tkm_st_node_moe_shared_info(const TkmRuntime *rt, int nid,
                                int *shared_interm, int *shared_gate) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const TkmNode *n = &rt->graph.nodes[nid];
    if (n->dead || n->op != OP_MOE_FFN) return 0;
    if (shared_interm) *shared_interm = n->moe_shared_interm;
    if (shared_gate)   *shared_gate   = (n->moe_shared_interm > 0 && n->moe_shared_gate) ? 1 : 0;
    return 1;
}

int tkm_st_read_moe_fp32(TkmRuntime *rt, int nid,
                         float *h_router_ce, float *h_gu_ecd2, float *h_down_edc) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const TkmNode *n = &rt->graph.nodes[nid];
    if (n->dead || n->op != OP_MOE_FFN) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    if (st->quant_type != TKM_QUANT_NONE) return 0;
    int C = st->in_dim, E = n->moe_experts, D = n->moe_interm;
    size_t r_elems = (size_t)C * (size_t)E;
    size_t g_elems = (size_t)E * (size_t)C * (size_t)(2 * D);
    size_t d_elems = (size_t)E * (size_t)D * (size_t)C;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    if (h_router_ce) {
        read_param_f32_or_f16(rt,
                              st->d_W_master ? st->d_W_master : NULL,
                              st->d_W_h, (int)r_elems, h_router_ce);
    }
    if (st->moe_offloaded) {
        if (h_gu_ecd2 && st->h_pin_moe_gu) {
            const uint16_t *src = (const uint16_t*)st->h_pin_moe_gu;
            for (size_t i = 0; i < g_elems; i++) h_gu_ecd2[i] = st_half_bits_to_f32(src[i]);
        }
        if (h_down_edc && st->h_pin_moe_dn) {
            const uint16_t *src = (const uint16_t*)st->h_pin_moe_dn;
            for (size_t i = 0; i < d_elems; i++) h_down_edc[i] = st_half_bits_to_f32(src[i]);
        }
        return 1;
    }
    if (h_gu_ecd2) {
        read_param_f32_or_f16(rt,
                              st->d_W_master ? (st->d_W_master + r_elems) : NULL,
                              st->d_W_h ? (st->d_W_h + r_elems) : NULL,
                              (int)g_elems, h_gu_ecd2);
    }
    if (h_down_edc) {
        read_param_f32_or_f16(rt,
                              st->d_W_master ? (st->d_W_master + r_elems + g_elems) : NULL,
                              st->d_W_h ? (st->d_W_h + r_elems + g_elems) : NULL,
                              (int)d_elems, h_down_edc);
    }
    return 1;
}

int tkm_st_write_moe_router(TkmRuntime *rt, int nid, const float *h_router_ce) {
    if (!rt || !h_router_ce || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const TkmNode *n = &rt->graph.nodes[nid];
    if (n->dead || n->op != OP_MOE_FFN) return 0;
    NodeGpuState *st = &rt->nstate[nid];
    int C = st->in_dim, E = n->moe_experts;
    write_param_f32_or_f16(rt, st->d_W_master, st->d_W_h, C * E, h_router_ce);
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_st_write_moe_expert_fp32(TkmRuntime *rt, int nid, int expert_idx,
                                 const float *h_gu_cd2, const float *h_down_dc) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const TkmNode *n = &rt->graph.nodes[nid];
    if (n->dead || n->op != OP_MOE_FFN) return 0;
    if (expert_idx < 0 || expert_idx >= n->moe_experts) return 0;
    NodeGpuState *st = &rt->nstate[nid];
    if (st->quant_type != TKM_QUANT_NONE) return 0;
    int C = st->in_dim, E = n->moe_experts, D = n->moe_interm;
    size_t r_elems = (size_t)C * (size_t)E;
    size_t gu_e_elems = (size_t)C * (size_t)(2 * D);
    size_t dn_e_elems = (size_t)D * (size_t)C;
    size_t g_elems = (size_t)E * gu_e_elems;
    if (st->moe_offloaded) {
        if (h_gu_cd2 && st->h_pin_moe_gu && st->d_moe_stage_gu[0]) {
            write_param_f32_or_f16(rt, NULL, (__half*)st->d_moe_stage_gu[0], (int)gu_e_elems, h_gu_cd2);
            CUDA_CHECK(cudaMemcpyAsync((__half*)st->h_pin_moe_gu + (size_t)expert_idx * gu_e_elems,
                                       st->d_moe_stage_gu[0], gu_e_elems * sizeof(__half), cudaMemcpyDeviceToHost, rt->stream));
        }
        if (h_down_dc && st->h_pin_moe_dn && st->d_moe_stage_dn[0]) {
            write_param_f32_or_f16(rt, NULL, (__half*)st->d_moe_stage_dn[0], (int)dn_e_elems, h_down_dc);
            CUDA_CHECK(cudaMemcpyAsync((__half*)st->h_pin_moe_dn + (size_t)expert_idx * dn_e_elems,
                                       st->d_moe_stage_dn[0], dn_e_elems * sizeof(__half), cudaMemcpyDeviceToHost, rt->stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
        return 1;
    }
    if (h_gu_cd2) {
        size_t off = r_elems + (size_t)expert_idx * gu_e_elems;
        write_param_f32_or_f16(rt,
                               st->d_W_master ? (st->d_W_master + off) : NULL,
                               st->d_W_h ? (st->d_W_h + off) : NULL,
                               (int)gu_e_elems, h_gu_cd2);
    }
    if (h_down_dc) {
        size_t off = r_elems + g_elems + (size_t)expert_idx * dn_e_elems;
        write_param_f32_or_f16(rt,
                               st->d_W_master ? (st->d_W_master + off) : NULL,
                               st->d_W_h ? (st->d_W_h + off) : NULL,
                               (int)dn_e_elems, h_down_dc);
    }
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_st_write_moe_expert_w4a16(TkmRuntime *rt, int nid, int expert_idx,
                                  const uint32_t *h_gu_q4, const uint16_t *h_gu_sc, const uint8_t *h_gu_zp,
                                  const uint32_t *h_dn_q4, const uint16_t *h_dn_sc, const uint8_t *h_dn_zp) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const TkmNode *n = &rt->graph.nodes[nid];
    if (n->dead || n->op != OP_MOE_FFN) return 0;
    if (expert_idx < 0 || expert_idx >= n->moe_experts) return 0;
    NodeGpuState *st = &rt->nstate[nid];
    if (st->quant_type != TKM_QUANT_W4A16) return 0;
    int C = st->in_dim, D = n->moe_interm, gs = st->quant_group_size;
    if (st->moe_offloaded) {
        if (h_gu_q4 && h_gu_sc && h_gu_zp && st->h_pin_moe_gu) {
            size_t rows_e = (size_t)(2 * D), row_off = (size_t)expert_idx * rows_e;
            size_t k8 = (size_t)(C / 8), ng = (size_t)(C / gs);
            memcpy((uint32_t*)st->h_pin_moe_gu + row_off * k8, h_gu_q4, rows_e * k8 * sizeof(uint32_t));
            memcpy((uint16_t*)st->h_pin_moe_gu_sc + row_off * ng, h_gu_sc, rows_e * ng * sizeof(uint16_t));
            memcpy((uint8_t*)st->h_pin_moe_gu_zp + row_off * ng, h_gu_zp, rows_e * ng * sizeof(uint8_t));
        }
        if (h_dn_q4 && h_dn_sc && h_dn_zp && st->h_pin_moe_dn) {
            size_t rows_e = (size_t)C, row_off = (size_t)expert_idx * rows_e;
            size_t k8 = (size_t)(D / 8), ng = (size_t)(D / gs);
            memcpy((uint32_t*)st->h_pin_moe_dn + row_off * k8, h_dn_q4, rows_e * k8 * sizeof(uint32_t));
            memcpy((uint16_t*)st->h_pin_moe_dn_sc + row_off * ng, h_dn_sc, rows_e * ng * sizeof(uint16_t));
            memcpy((uint8_t*)st->h_pin_moe_dn_zp + row_off * ng, h_dn_zp, rows_e * ng * sizeof(uint8_t));
        }
        return 1;
    }
    if (h_gu_q4 && h_gu_sc && h_gu_zp) {
        size_t rows_e = (size_t)(2 * D);
        size_t row_off = (size_t)expert_idx * rows_e;
        size_t k8 = (size_t)(C / 8), ng = (size_t)(C / gs);
        CUDA_CHECK(cudaMemcpyAsync(st->d_W_q4 + row_off * k8, h_gu_q4, rows_e * k8 * sizeof(uint32_t), cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(st->d_W_qscales + row_off * ng, h_gu_sc, rows_e * ng * sizeof(uint16_t), cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(st->d_W_qzeros + row_off * ng, h_gu_zp, rows_e * ng * sizeof(uint8_t), cudaMemcpyHostToDevice, rt->stream));
    }
    if (h_dn_q4 && h_dn_sc && h_dn_zp) {
        size_t rows_e = (size_t)C;
        size_t row_off = (size_t)expert_idx * rows_e;
        size_t k8 = (size_t)(D / 8), ng = (size_t)(D / gs);
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_down_q4 + row_off * k8, h_dn_q4, rows_e * k8 * sizeof(uint32_t), cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_down_qscales + row_off * ng, h_dn_sc, rows_e * ng * sizeof(uint16_t), cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_down_qzeros + row_off * ng, h_dn_zp, rows_e * ng * sizeof(uint8_t), cudaMemcpyHostToDevice, rt->stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_st_write_moe_expert_w8a16(TkmRuntime *rt, int nid, int expert_idx,
                                  const int8_t *h_gu_q8, const uint16_t *h_gu_sc,
                                  const int8_t *h_dn_q8, const uint16_t *h_dn_sc) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const TkmNode *n = &rt->graph.nodes[nid];
    if (n->dead || n->op != OP_MOE_FFN) return 0;
    if (expert_idx < 0 || expert_idx >= n->moe_experts) return 0;
    NodeGpuState *st = &rt->nstate[nid];
    if (st->quant_type != TKM_QUANT_W8A16) return 0;
    int C = st->in_dim, D = n->moe_interm, gs = st->quant_group_size;
    if (st->moe_offloaded) {
        if (h_gu_q8 && h_gu_sc && st->h_pin_moe_gu) {
            size_t rows_e = (size_t)(2 * D), row_off = (size_t)expert_idx * rows_e, ng = (size_t)(C / gs);
            memcpy((int8_t*)st->h_pin_moe_gu + row_off * (size_t)C, h_gu_q8, rows_e * (size_t)C * sizeof(int8_t));
            memcpy((uint16_t*)st->h_pin_moe_gu_sc + row_off * ng, h_gu_sc, rows_e * ng * sizeof(uint16_t));
        }
        if (h_dn_q8 && h_dn_sc && st->h_pin_moe_dn) {
            size_t rows_e = (size_t)C, row_off = (size_t)expert_idx * rows_e, ng = (size_t)(D / gs);
            memcpy((int8_t*)st->h_pin_moe_dn + row_off * (size_t)D, h_dn_q8, rows_e * (size_t)D * sizeof(int8_t));
            memcpy((uint16_t*)st->h_pin_moe_dn_sc + row_off * ng, h_dn_sc, rows_e * ng * sizeof(uint16_t));
        }
        return 1;
    }
    if (h_gu_q8 && h_gu_sc) {
        size_t rows_e = (size_t)(2 * D);
        size_t row_off = (size_t)expert_idx * rows_e;
        size_t ng = (size_t)(C / gs);
        CUDA_CHECK(cudaMemcpyAsync(st->d_W_q8 + row_off * (size_t)C, h_gu_q8, rows_e * (size_t)C * sizeof(int8_t), cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(st->d_W_qscales + row_off * ng, h_gu_sc, rows_e * ng * sizeof(uint16_t), cudaMemcpyHostToDevice, rt->stream));
    }
    if (h_dn_q8 && h_dn_sc) {
        size_t rows_e = (size_t)C;
        size_t row_off = (size_t)expert_idx * rows_e;
        size_t ng = (size_t)(D / gs);
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_down_q8 + row_off * (size_t)D, h_dn_q8, rows_e * (size_t)D * sizeof(int8_t), cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_down_qscales + row_off * ng, h_dn_sc, rows_e * ng * sizeof(uint16_t), cudaMemcpyHostToDevice, rt->stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_st_read_moe_shared_fp32(TkmRuntime *rt, int nid,
                                float *h_sh_gu_cs2, float *h_sh_dn_sc, float *h_sh_gate_c) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const TkmNode *n = &rt->graph.nodes[nid];
    if (n->dead || n->op != OP_MOE_FFN || n->moe_shared_interm <= 0) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    if (st->quant_type != TKM_QUANT_NONE) return 0;
    int C = st->in_dim, E = n->moe_experts, D = n->moe_interm, S = n->moe_shared_interm;
    int has_sg = n->moe_shared_gate ? 1 : 0;
    size_t routed = (size_t)C * (size_t)E + (st->moe_offloaded ? 0 : ((size_t)E * (size_t)C * (size_t)(3 * D)));
    size_t gu_s = (size_t)C * (size_t)(2 * S);
    size_t dn_s = (size_t)S * (size_t)C;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    if (h_sh_gu_cs2) {
        read_param_f32_or_f16(rt,
                              st->d_W_master ? (st->d_W_master + routed) : NULL,
                              st->d_W_h + routed, (int)gu_s, h_sh_gu_cs2);
    }
    if (h_sh_dn_sc) {
        read_param_f32_or_f16(rt,
                              st->d_W_master ? (st->d_W_master + routed + gu_s) : NULL,
                              st->d_W_h + routed + gu_s, (int)dn_s, h_sh_dn_sc);
    }
    if (h_sh_gate_c && has_sg) {
        read_param_f32_or_f16(rt,
                              st->d_W_master ? (st->d_W_master + routed + gu_s + dn_s) : NULL,
                              st->d_W_h + routed + gu_s + dn_s, C, h_sh_gate_c);
    }
    return 1;
}

int tkm_st_write_moe_shared_fp32(TkmRuntime *rt, int nid,
                                 const float *h_sh_gu_cs2, const float *h_sh_dn_sc, const float *h_sh_gate_c) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const TkmNode *n = &rt->graph.nodes[nid];
    if (n->dead || n->op != OP_MOE_FFN || n->moe_shared_interm <= 0) return 0;
    NodeGpuState *st = &rt->nstate[nid];
    int C = st->in_dim, E = n->moe_experts, D = n->moe_interm, S = n->moe_shared_interm;
    int has_sg = n->moe_shared_gate ? 1 : 0;
    if (st->quant_type != TKM_QUANT_NONE) {
        if (h_sh_gate_c && has_sg && st->d_W_h) {
            write_param_f32_or_f16(rt, NULL, st->d_W_h + (size_t)C * (size_t)E, C, h_sh_gate_c);
            CUDA_CHECK(cudaStreamSynchronize(rt->stream));
            return 1;
        }
        return 0;
    }
    size_t routed = (size_t)C * (size_t)E + (st->moe_offloaded ? 0 : ((size_t)E * (size_t)C * (size_t)(3 * D)));
    size_t gu_s = (size_t)C * (size_t)(2 * S);
    size_t dn_s = (size_t)S * (size_t)C;
    if (h_sh_gu_cs2) {
        write_param_f32_or_f16(rt,
                               st->d_W_master ? (st->d_W_master + routed) : NULL,
                               st->d_W_h + routed, (int)gu_s, h_sh_gu_cs2);
    }
    if (h_sh_dn_sc) {
        write_param_f32_or_f16(rt,
                               st->d_W_master ? (st->d_W_master + routed + gu_s) : NULL,
                               st->d_W_h + routed + gu_s, (int)dn_s, h_sh_dn_sc);
    }
    if (h_sh_gate_c && has_sg) {
        write_param_f32_or_f16(rt,
                               st->d_W_master ? (st->d_W_master + routed + gu_s + dn_s) : NULL,
                               st->d_W_h + routed + gu_s + dn_s, C, h_sh_gate_c);
    }
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_st_write_moe_shared_w4a16(TkmRuntime *rt, int nid,
                                  const uint32_t *h_gu_q4, const uint16_t *h_gu_sc, const uint8_t *h_gu_zp,
                                  const uint32_t *h_dn_q4, const uint16_t *h_dn_sc, const uint8_t *h_dn_zp,
                                  const float *h_sh_gate_c) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const TkmNode *n = &rt->graph.nodes[nid];
    if (n->dead || n->op != OP_MOE_FFN || n->moe_shared_interm <= 0) return 0;
    NodeGpuState *st = &rt->nstate[nid];
    if (st->quant_type != TKM_QUANT_W4A16) return 0;
    int C = st->in_dim, E = n->moe_experts, S = n->moe_shared_interm, gs = st->quant_group_size;
    if (h_gu_q4 && h_gu_sc && h_gu_zp && st->d_moe_sh_gu_q4) {
        size_t sgu_w = (size_t)(2 * S) * (size_t)(C / 8), sgu_g = (size_t)(2 * S) * (size_t)(C / gs);
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_sh_gu_q4, h_gu_q4, sgu_w * sizeof(uint32_t), cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_sh_gu_sc, h_gu_sc, sgu_g * sizeof(uint16_t), cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_sh_gu_zp, h_gu_zp, sgu_g * sizeof(uint8_t),  cudaMemcpyHostToDevice, rt->stream));
    }
    if (h_dn_q4 && h_dn_sc && h_dn_zp && st->d_moe_sh_dn_q4) {
        size_t sdn_w = (size_t)C * (size_t)(S / 8), sdn_g = (size_t)C * (size_t)(S / gs);
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_sh_dn_q4, h_dn_q4, sdn_w * sizeof(uint32_t), cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_sh_dn_sc, h_dn_sc, sdn_g * sizeof(uint16_t), cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_sh_dn_zp, h_dn_zp, sdn_g * sizeof(uint8_t),  cudaMemcpyHostToDevice, rt->stream));
    }
    if (h_sh_gate_c && n->moe_shared_gate && st->d_W_h) {
        write_param_f32_or_f16(rt, NULL, st->d_W_h + (size_t)C * (size_t)E, C, h_sh_gate_c);
    }
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_st_write_moe_shared_w8a16(TkmRuntime *rt, int nid,
                                  const int8_t *h_gu_q8, const uint16_t *h_gu_sc,
                                  const int8_t *h_dn_q8, const uint16_t *h_dn_sc,
                                  const float *h_sh_gate_c) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const TkmNode *n = &rt->graph.nodes[nid];
    if (n->dead || n->op != OP_MOE_FFN || n->moe_shared_interm <= 0) return 0;
    NodeGpuState *st = &rt->nstate[nid];
    if (st->quant_type != TKM_QUANT_W8A16) return 0;
    int C = st->in_dim, E = n->moe_experts, S = n->moe_shared_interm, gs = st->quant_group_size;
    if (h_gu_q8 && h_gu_sc && st->d_moe_sh_gu_q8) {
        size_t sgu_q = (size_t)(2 * S) * (size_t)C, sgu_g = (size_t)(2 * S) * (size_t)(C / gs);
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_sh_gu_q8, h_gu_q8, sgu_q * sizeof(int8_t),   cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_sh_gu_sc, h_gu_sc, sgu_g * sizeof(uint16_t), cudaMemcpyHostToDevice, rt->stream));
    }
    if (h_dn_q8 && h_dn_sc && st->d_moe_sh_dn_q8) {
        size_t sdn_q = (size_t)C * (size_t)S, sdn_g = (size_t)C * (size_t)(S / gs);
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_sh_dn_q8, h_dn_q8, sdn_q * sizeof(int8_t),   cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_sh_dn_sc, h_dn_sc, sdn_g * sizeof(uint16_t), cudaMemcpyHostToDevice, rt->stream));
    }
    if (h_sh_gate_c && n->moe_shared_gate && st->d_W_h) {
        write_param_f32_or_f16(rt, NULL, st->d_W_h + (size_t)C * (size_t)E, C, h_sh_gate_c);
    }
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_audit_dequant_moe_to_f32(TkmRuntime *rt, int nid,
                                 float *h_router_ce, float *h_gu_ecd2, float *h_down_edc) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const TkmNode *n = &rt->graph.nodes[nid];
    if (n->dead || n->op != OP_MOE_FFN) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    int C = st->in_dim, E = n->moe_experts, D = n->moe_interm, gs = st->quant_group_size;
    if (st->quant_type == TKM_QUANT_NONE) {
        return tkm_st_read_moe_fp32(rt, nid, h_router_ce, h_gu_ecd2, h_down_edc);
    }
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    if (h_router_ce && st->d_W_h) {
        read_param_f32_or_f16(rt, NULL, st->d_W_h, C * E, h_router_ce);
    }
    if (st->quant_type == TKM_QUANT_W4A16) {
        if (h_gu_ecd2 && (st->d_W_q4 || st->moe_offloaded)) {
            int N = E * 2 * D, K = C;
            size_t k8 = (size_t)(K / 8), ng = (size_t)(K / gs);
            uint32_t *hq = (uint32_t*)malloc((size_t)N * k8 * sizeof(uint32_t));
            uint16_t *hs = (uint16_t*)malloc((size_t)N * ng * sizeof(uint16_t));
            uint8_t  *hz = (uint8_t*)malloc((size_t)N * ng * sizeof(uint8_t));
            if (!hq || !hs || !hz) { free(hq); free(hs); free(hz); return 0; }
            if (st->moe_offloaded) {
                memcpy(hq, st->h_pin_moe_gu,    (size_t)N * k8 * sizeof(uint32_t));
                memcpy(hs, st->h_pin_moe_gu_sc, (size_t)N * ng * sizeof(uint16_t));
                memcpy(hz, st->h_pin_moe_gu_zp, (size_t)N * ng * sizeof(uint8_t));
            } else {
                CUDA_CHECK(cudaMemcpy(hq, st->d_W_q4,       (size_t)N * k8 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hs, st->d_W_qscales,  (size_t)N * ng * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hz, st->d_W_qzeros,   (size_t)N * ng * sizeof(uint8_t),  cudaMemcpyDeviceToHost));
            }
            for (int e = 0; e < E; e++) {
                for (int row = 0; row < 2 * D; row++) {
                    int n_idx = e * (2 * D) + row;
                    for (int k_w = 0; k_w < (int)k8; k_w++) {
                        uint32_t pq = hq[(size_t)n_idx * k8 + (size_t)k_w];
                        int g = (k_w << 3) / gs;
                        float sc = st_half_bits_to_f32(hs[(size_t)n_idx * ng + (size_t)g]);
                        float zp = (float)hz[(size_t)n_idx * ng + (size_t)g];
                        for (int q = 0; q < 8; q++) {
                            int k = (k_w << 3) + q;
                            float w = ((float)((pq >> (4 * q)) & 0xFu) - zp) * sc;
                            h_gu_ecd2[((size_t)e * (size_t)C + (size_t)k) * (size_t)(2 * D) + (size_t)row] = w;
                        }
                    }
                }
            }
            free(hq); free(hs); free(hz);
        }
        if (h_down_edc && (st->d_moe_down_q4 || st->moe_offloaded)) {
            int N = E * C, K = D;
            size_t k8 = (size_t)(K / 8), ng = (size_t)(K / gs);
            uint32_t *hq = (uint32_t*)malloc((size_t)N * k8 * sizeof(uint32_t));
            uint16_t *hs = (uint16_t*)malloc((size_t)N * ng * sizeof(uint16_t));
            uint8_t  *hz = (uint8_t*)malloc((size_t)N * ng * sizeof(uint8_t));
            if (!hq || !hs || !hz) { free(hq); free(hs); free(hz); return 0; }
            if (st->moe_offloaded) {
                memcpy(hq, st->h_pin_moe_dn,    (size_t)N * k8 * sizeof(uint32_t));
                memcpy(hs, st->h_pin_moe_dn_sc, (size_t)N * ng * sizeof(uint16_t));
                memcpy(hz, st->h_pin_moe_dn_zp, (size_t)N * ng * sizeof(uint8_t));
            } else {
                CUDA_CHECK(cudaMemcpy(hq, st->d_moe_down_q4,      (size_t)N * k8 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hs, st->d_moe_down_qscales, (size_t)N * ng * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hz, st->d_moe_down_qzeros,  (size_t)N * ng * sizeof(uint8_t),  cudaMemcpyDeviceToHost));
            }
            for (int e = 0; e < E; e++) {
                for (int row = 0; row < C; row++) {
                    int n_idx = e * C + row;
                    for (int k_w = 0; k_w < (int)k8; k_w++) {
                        uint32_t pq = hq[(size_t)n_idx * k8 + (size_t)k_w];
                        int g = (k_w << 3) / gs;
                        float sc = st_half_bits_to_f32(hs[(size_t)n_idx * ng + (size_t)g]);
                        float zp = (float)hz[(size_t)n_idx * ng + (size_t)g];
                        for (int q = 0; q < 8; q++) {
                            int k = (k_w << 3) + q;
                            float w = ((float)((pq >> (4 * q)) & 0xFu) - zp) * sc;
                            h_down_edc[((size_t)e * (size_t)D + (size_t)k) * (size_t)C + (size_t)row] = w;
                        }
                    }
                }
            }
            free(hq); free(hs); free(hz);
        }
        return 1;
    }
    if (st->quant_type == TKM_QUANT_W8A16) {
        if (h_gu_ecd2 && (st->d_W_q8 || st->moe_offloaded)) {
            int N = E * 2 * D, K = C;
            size_t ng = (size_t)(K / gs);
            int8_t   *hq = (int8_t*)malloc((size_t)N * (size_t)K * sizeof(int8_t));
            uint16_t *hs = (uint16_t*)malloc((size_t)N * ng * sizeof(uint16_t));
            if (!hq || !hs) { free(hq); free(hs); return 0; }
            if (st->moe_offloaded) {
                memcpy(hq, st->h_pin_moe_gu,    (size_t)N * (size_t)K * sizeof(int8_t));
                memcpy(hs, st->h_pin_moe_gu_sc, (size_t)N * ng * sizeof(uint16_t));
            } else {
                CUDA_CHECK(cudaMemcpy(hq, st->d_W_q8,      (size_t)N * (size_t)K * sizeof(int8_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hs, st->d_W_qscales, (size_t)N * ng * sizeof(uint16_t),     cudaMemcpyDeviceToHost));
            }
            for (int e = 0; e < E; e++) {
                for (int row = 0; row < 2 * D; row++) {
                    int n_idx = e * (2 * D) + row;
                    for (int k = 0; k < K; k++) {
                        int g = k / gs;
                        float sc = st_half_bits_to_f32(hs[(size_t)n_idx * ng + (size_t)g]);
                        float w = (float)hq[(size_t)n_idx * (size_t)K + (size_t)k] * sc;
                        h_gu_ecd2[((size_t)e * (size_t)C + (size_t)k) * (size_t)(2 * D) + (size_t)row] = w;
                    }
                }
            }
            free(hq); free(hs);
        }
        if (h_down_edc && (st->d_moe_down_q8 || st->moe_offloaded)) {
            int N = E * C, K = D;
            size_t ng = (size_t)(K / gs);
            int8_t   *hq = (int8_t*)malloc((size_t)N * (size_t)K * sizeof(int8_t));
            uint16_t *hs = (uint16_t*)malloc((size_t)N * ng * sizeof(uint16_t));
            if (!hq || !hs) { free(hq); free(hs); return 0; }
            if (st->moe_offloaded) {
                memcpy(hq, st->h_pin_moe_dn,    (size_t)N * (size_t)K * sizeof(int8_t));
                memcpy(hs, st->h_pin_moe_dn_sc, (size_t)N * ng * sizeof(uint16_t));
            } else {
                CUDA_CHECK(cudaMemcpy(hq, st->d_moe_down_q8,      (size_t)N * (size_t)K * sizeof(int8_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hs, st->d_moe_down_qscales, (size_t)N * ng * sizeof(uint16_t),     cudaMemcpyDeviceToHost));
            }
            for (int e = 0; e < E; e++) {
                for (int row = 0; row < C; row++) {
                    int n_idx = e * C + row;
                    for (int k = 0; k < K; k++) {
                        int g = k / gs;
                        float sc = st_half_bits_to_f32(hs[(size_t)n_idx * ng + (size_t)g]);
                        float w = (float)hq[(size_t)n_idx * (size_t)K + (size_t)k] * sc;
                        h_down_edc[((size_t)e * (size_t)D + (size_t)k) * (size_t)C + (size_t)row] = w;
                    }
                }
            }
            free(hq); free(hs);
        }
        return 1;
    }
    return 0;
}

int tkm_audit_dequant_moe_shared_to_f32(TkmRuntime *rt, int nid,
                                        float *h_sh_gu_cs2, float *h_sh_dn_sc, float *h_sh_gate_c) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const TkmNode *n = &rt->graph.nodes[nid];
    if (n->dead || n->op != OP_MOE_FFN || n->moe_shared_interm <= 0) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    if (st->quant_type == TKM_QUANT_NONE) {
        return tkm_st_read_moe_shared_fp32(rt, nid, h_sh_gu_cs2, h_sh_dn_sc, h_sh_gate_c);
    }
    int C = st->in_dim, E = n->moe_experts, S = n->moe_shared_interm, gs = st->quant_group_size;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    if (h_sh_gate_c && n->moe_shared_gate && st->d_W_h) {
        read_param_f32_or_f16(rt, NULL, st->d_W_h + (size_t)C * (size_t)E, C, h_sh_gate_c);
    }
    if (st->quant_type == TKM_QUANT_W4A16) {
        if (h_sh_gu_cs2 && st->d_moe_sh_gu_q4) {
            int N = 2 * S, K = C;
            size_t k8 = (size_t)(K / 8), ng = (size_t)(K / gs);
            uint32_t *hq = (uint32_t*)malloc((size_t)N * k8 * sizeof(uint32_t));
            uint16_t *hs = (uint16_t*)malloc((size_t)N * ng * sizeof(uint16_t));
            uint8_t  *hz = (uint8_t*)malloc((size_t)N * ng * sizeof(uint8_t));
            if (!hq || !hs || !hz) { free(hq); free(hs); free(hz); return 0; }
            CUDA_CHECK(cudaMemcpy(hq, st->d_moe_sh_gu_q4, (size_t)N * k8 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hs, st->d_moe_sh_gu_sc, (size_t)N * ng * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hz, st->d_moe_sh_gu_zp, (size_t)N * ng * sizeof(uint8_t),  cudaMemcpyDeviceToHost));
            for (int row = 0; row < N; row++) {
                for (int k_w = 0; k_w < (int)k8; k_w++) {
                    uint32_t pq = hq[(size_t)row * k8 + (size_t)k_w];
                    int g = (k_w << 3) / gs;
                    float sc = st_half_bits_to_f32(hs[(size_t)row * ng + (size_t)g]);
                    float zp = (float)hz[(size_t)row * ng + (size_t)g];
                    for (int q = 0; q < 8; q++) {
                        int k = (k_w << 3) + q;
                        h_sh_gu_cs2[(size_t)k * (size_t)N + (size_t)row] = ((float)((pq >> (4 * q)) & 0xFu) - zp) * sc;
                    }
                }
            }
            free(hq); free(hs); free(hz);
        }
        if (h_sh_dn_sc && st->d_moe_sh_dn_q4) {
            int N = C, K = S;
            size_t k8 = (size_t)(K / 8), ng = (size_t)(K / gs);
            uint32_t *hq = (uint32_t*)malloc((size_t)N * k8 * sizeof(uint32_t));
            uint16_t *hs = (uint16_t*)malloc((size_t)N * ng * sizeof(uint16_t));
            uint8_t  *hz = (uint8_t*)malloc((size_t)N * ng * sizeof(uint8_t));
            if (!hq || !hs || !hz) { free(hq); free(hs); free(hz); return 0; }
            CUDA_CHECK(cudaMemcpy(hq, st->d_moe_sh_dn_q4, (size_t)N * k8 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hs, st->d_moe_sh_dn_sc, (size_t)N * ng * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hz, st->d_moe_sh_dn_zp, (size_t)N * ng * sizeof(uint8_t),  cudaMemcpyDeviceToHost));
            for (int row = 0; row < N; row++) {
                for (int k_w = 0; k_w < (int)k8; k_w++) {
                    uint32_t pq = hq[(size_t)row * k8 + (size_t)k_w];
                    int g = (k_w << 3) / gs;
                    float sc = st_half_bits_to_f32(hs[(size_t)row * ng + (size_t)g]);
                    float zp = (float)hz[(size_t)row * ng + (size_t)g];
                    for (int q = 0; q < 8; q++) {
                        int k = (k_w << 3) + q;
                        h_sh_dn_sc[(size_t)k * (size_t)N + (size_t)row] = ((float)((pq >> (4 * q)) & 0xFu) - zp) * sc;
                    }
                }
            }
            free(hq); free(hs); free(hz);
        }
        return 1;
    }
    if (st->quant_type == TKM_QUANT_W8A16) {
        if (h_sh_gu_cs2 && st->d_moe_sh_gu_q8) {
            int N = 2 * S, K = C;
            size_t ng = (size_t)(K / gs);
            int8_t   *hq = (int8_t*)malloc((size_t)N * (size_t)K * sizeof(int8_t));
            uint16_t *hs = (uint16_t*)malloc((size_t)N * ng * sizeof(uint16_t));
            if (!hq || !hs) { free(hq); free(hs); return 0; }
            CUDA_CHECK(cudaMemcpy(hq, st->d_moe_sh_gu_q8, (size_t)N * (size_t)K * sizeof(int8_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hs, st->d_moe_sh_gu_sc, (size_t)N * ng * sizeof(uint16_t),     cudaMemcpyDeviceToHost));
            for (int row = 0; row < N; row++) {
                for (int k = 0; k < K; k++) {
                    float sc = st_half_bits_to_f32(hs[(size_t)row * ng + (size_t)(k / gs)]);
                    h_sh_gu_cs2[(size_t)k * (size_t)N + (size_t)row] = (float)hq[(size_t)row * (size_t)K + (size_t)k] * sc;
                }
            }
            free(hq); free(hs);
        }
        if (h_sh_dn_sc && st->d_moe_sh_dn_q8) {
            int N = C, K = S;
            size_t ng = (size_t)(K / gs);
            int8_t   *hq = (int8_t*)malloc((size_t)N * (size_t)K * sizeof(int8_t));
            uint16_t *hs = (uint16_t*)malloc((size_t)N * ng * sizeof(uint16_t));
            if (!hq || !hs) { free(hq); free(hs); return 0; }
            CUDA_CHECK(cudaMemcpy(hq, st->d_moe_sh_dn_q8, (size_t)N * (size_t)K * sizeof(int8_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hs, st->d_moe_sh_dn_sc, (size_t)N * ng * sizeof(uint16_t),     cudaMemcpyDeviceToHost));
            for (int row = 0; row < N; row++) {
                for (int k = 0; k < K; k++) {
                    float sc = st_half_bits_to_f32(hs[(size_t)row * ng + (size_t)(k / gs)]);
                    h_sh_dn_sc[(size_t)k * (size_t)N + (size_t)row] = (float)hq[(size_t)row * (size_t)K + (size_t)k] * sc;
                }
            }
            free(hq); free(hs);
        }
        return 1;
    }
    return 0;
}

int tkm_audit_get_node_bias_elems(const TkmRuntime *rt, int nid) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    if (!st->d_bias) return 0;
    return st->bias_elems > 0 ? st->bias_elems : rt->graph.nodes[nid].C;
}

int tkm_audit_dequant_gdn_to_f32(TkmRuntime *rt, int nid, float *h_W_full) {
    if (!rt || !h_W_full || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const TkmNode *n = &rt->graph.nodes[nid];
    if (n->dead || n->op != OP_GATED_DELTANET) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    int C = n->C, H = n->q_heads, D = n->head_dim, inner = H * D;
    int gs = st->quant_group_size;
    if (st->quant_type == TKM_QUANT_NONE) {
        return tkm_audit_read_node_weights(rt, nid, h_W_full, NULL, NULL, NULL, 1);
    }
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    float *h_ba  = h_W_full;
    float *h_qkv = h_ba  + (size_t)C * (size_t)(2 * H);
    float *h_out = h_qkv + (size_t)C * (size_t)(3 * inner);
    if (st->d_W_h) {
        read_param_f32_or_f16(rt, NULL, st->d_W_h, C * (2 * H), h_ba);
    }
    if (st->quant_type == TKM_QUANT_W4A16) {
        if (st->d_W_q4) {
            int N = 3 * inner, K = C;
            size_t k8 = (size_t)(K / 8), ng = (size_t)(K / gs);
            uint32_t *hq = (uint32_t*)malloc((size_t)N * k8 * sizeof(uint32_t));
            uint16_t *hs = (uint16_t*)malloc((size_t)N * ng * sizeof(uint16_t));
            uint8_t  *hz = (uint8_t*)malloc((size_t)N * ng * sizeof(uint8_t));
            if (!hq || !hs || !hz) { free(hq); free(hs); free(hz); return 0; }
            CUDA_CHECK(cudaMemcpy(hq, st->d_W_q4,      (size_t)N * k8 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hs, st->d_W_qscales, (size_t)N * ng * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hz, st->d_W_qzeros,  (size_t)N * ng * sizeof(uint8_t),  cudaMemcpyDeviceToHost));
            for (int row = 0; row < N; row++) {
                for (int k_w = 0; k_w < (int)k8; k_w++) {
                    uint32_t pq = hq[(size_t)row * k8 + (size_t)k_w];
                    int g = (k_w << 3) / gs;
                    float sc = st_half_bits_to_f32(hs[(size_t)row * ng + (size_t)g]);
                    float zp = (float)hz[(size_t)row * ng + (size_t)g];
                    for (int q = 0; q < 8; q++) {
                        int k = (k_w << 3) + q;
                        h_qkv[(size_t)k * (size_t)N + (size_t)row] = ((float)((pq >> (4 * q)) & 0xFu) - zp) * sc;
                    }
                }
            }
            free(hq); free(hs); free(hz);
        }
        if (st->d_moe_down_q4) {
            int N = C, K = inner;
            size_t k8 = (size_t)(K / 8), ng = (size_t)(K / gs);
            uint32_t *hq = (uint32_t*)malloc((size_t)N * k8 * sizeof(uint32_t));
            uint16_t *hs = (uint16_t*)malloc((size_t)N * ng * sizeof(uint16_t));
            uint8_t  *hz = (uint8_t*)malloc((size_t)N * ng * sizeof(uint8_t));
            if (!hq || !hs || !hz) { free(hq); free(hs); free(hz); return 0; }
            CUDA_CHECK(cudaMemcpy(hq, st->d_moe_down_q4,      (size_t)N * k8 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hs, st->d_moe_down_qscales, (size_t)N * ng * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hz, st->d_moe_down_qzeros,  (size_t)N * ng * sizeof(uint8_t),  cudaMemcpyDeviceToHost));
            for (int row = 0; row < N; row++) {
                for (int k_w = 0; k_w < (int)k8; k_w++) {
                    uint32_t pq = hq[(size_t)row * k8 + (size_t)k_w];
                    int g = (k_w << 3) / gs;
                    float sc = st_half_bits_to_f32(hs[(size_t)row * ng + (size_t)g]);
                    float zp = (float)hz[(size_t)row * ng + (size_t)g];
                    for (int q = 0; q < 8; q++) {
                        int k = (k_w << 3) + q;
                        h_out[(size_t)k * (size_t)N + (size_t)row] = ((float)((pq >> (4 * q)) & 0xFu) - zp) * sc;
                    }
                }
            }
            free(hq); free(hs); free(hz);
        }
        return 1;
    }
    if (st->quant_type == TKM_QUANT_W8A16) {
        if (st->d_W_q8) {
            int N = 3 * inner, K = C;
            size_t ng = (size_t)(K / gs);
            int8_t   *hq = (int8_t*)malloc((size_t)N * (size_t)K * sizeof(int8_t));
            uint16_t *hs = (uint16_t*)malloc((size_t)N * ng * sizeof(uint16_t));
            if (!hq || !hs) { free(hq); free(hs); return 0; }
            CUDA_CHECK(cudaMemcpy(hq, st->d_W_q8,      (size_t)N * (size_t)K * sizeof(int8_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hs, st->d_W_qscales, (size_t)N * ng * sizeof(uint16_t),     cudaMemcpyDeviceToHost));
            for (int row = 0; row < N; row++) {
                for (int k = 0; k < K; k++) {
                    float sc = st_half_bits_to_f32(hs[(size_t)row * ng + (size_t)(k / gs)]);
                    h_qkv[(size_t)k * (size_t)N + (size_t)row] = (float)hq[(size_t)row * (size_t)K + (size_t)k] * sc;
                }
            }
            free(hq); free(hs);
        }
        if (st->d_moe_down_q8) {
            int N = C, K = inner;
            size_t ng = (size_t)(K / gs);
            int8_t   *hq = (int8_t*)malloc((size_t)N * (size_t)K * sizeof(int8_t));
            uint16_t *hs = (uint16_t*)malloc((size_t)N * ng * sizeof(uint16_t));
            if (!hq || !hs) { free(hq); free(hs); return 0; }
            CUDA_CHECK(cudaMemcpy(hq, st->d_moe_down_q8,      (size_t)N * (size_t)K * sizeof(int8_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hs, st->d_moe_down_qscales, (size_t)N * ng * sizeof(uint16_t),     cudaMemcpyDeviceToHost));
            for (int row = 0; row < N; row++) {
                for (int k = 0; k < K; k++) {
                    float sc = st_half_bits_to_f32(hs[(size_t)row * ng + (size_t)(k / gs)]);
                    h_out[(size_t)k * (size_t)N + (size_t)row] = (float)hq[(size_t)row * (size_t)K + (size_t)k] * sc;
                }
            }
            free(hq); free(hs);
        }
        return 1;
    }
    return 0;
}

static uint16_t merge_f32_to_fp16_bits(float v) {
    __half h = __float2half(v);
    uint16_t bits = 0;
    memcpy(&bits, &h, 2);
    return bits;
}

int tkm_st_read_lora_eff_scale(const TkmRuntime *rt, int nid, float *out_scale) {
    if (!rt || !out_scale || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    if (st->lora_r <= 0) return 0;
    float eff = st->lora_alpha / (float)st->lora_r;
    if (st->d_lora_scale) {
        CUDA_CHECK(cudaMemcpy(&eff, st->d_lora_scale, sizeof(float), cudaMemcpyDeviceToHost));
    }
    *out_scale = eff;
    return 1;
}

int tkm_runtime_merge_lora(TkmRuntime *rt) {
    if (!rt) return 0;
    const TkmGraph *g = &rt->graph;

    for (int nid = 1; nid < g->num_nodes; nid++) {
        NodeGpuState *st = &rt->nstate[nid];
        if (st->lora_r <= 0 || st->lora_slices <= 0 || st->aliased_weights) continue;
        int K = st->in_dim;
        int N = st->out_dim;
        if (K <= 0 || N <= 0) continue;

        float eff_scale = st->lora_alpha / (float)st->lora_r;
        tkm_st_read_lora_eff_scale(rt, nid, &eff_scale);

        float *h_W = (float*)malloc((size_t)K * (size_t)N * sizeof(float));
        if (!h_W) return 0;

        int read_ok = 0;
        if (st->quant_type == TKM_QUANT_W4A16) {
            read_ok = tkm_audit_dequant_w4a16_to_f32(rt, nid, h_W);
        } else if (st->quant_type == TKM_QUANT_W8A16) {
            read_ok = tkm_audit_dequant_w8a16_to_f32(rt, nid, h_W);
        } else {
            read_ok = tkm_audit_read_node_weights(rt, nid, h_W, NULL, NULL, NULL, 0);
        }
        if (!read_ok) { free(h_W); return 0; }

        int r = st->lora_r;
        int col_off = 0;
        for (int s = 0; s < st->lora_slices; s++) {
            int Ns = st->lora_slice_n[s];
            if (Ns <= 0 || col_off + Ns > N) { col_off += Ns; continue; }
            float *h_A = (float*)malloc((size_t)K * (size_t)r * sizeof(float));
            float *h_B = (float*)malloc((size_t)r * (size_t)Ns * sizeof(float));
            if (!h_A || !h_B) { free(h_A); free(h_B); free(h_W); return 0; }
            if (tkm_st_read_lora_slice(rt, nid, s, h_A, h_B)) {
                for (int k = 0; k < K; k++) {
                    float *w_row = h_W + (size_t)k * (size_t)N + (size_t)col_off;
                    const float *a_row = h_A + (size_t)k * (size_t)r;
                    for (int j = 0; j < r; j++) {
                        float a = a_row[j] * eff_scale;
                        if (a == 0.0f) continue;
                        const float *b_row = h_B + (size_t)j * (size_t)Ns;
                        for (int c = 0; c < Ns; c++) {
                            w_row[c] += a * b_row[c];
                        }
                    }
                }
            }
            free(h_A);
            free(h_B);
            col_off += Ns;
        }

        int write_ok = 0;
        if (st->quant_type == TKM_QUANT_W4A16) {
            int gs = st->quant_group_size > 0 ? st->quant_group_size : 128;
            int K8 = K / 8;
            int ng = K / gs;
            uint32_t *h_q4 = (uint32_t*)calloc((size_t)N * (size_t)K8, sizeof(uint32_t));
            uint16_t *h_sc = (uint16_t*)calloc((size_t)N * (size_t)ng, sizeof(uint16_t));
            uint8_t  *h_zp = (uint8_t*)calloc((size_t)N * (size_t)ng, sizeof(uint8_t));
            if (h_q4 && h_sc && h_zp) {
                for (int n = 0; n < N; n++) {
                    uint32_t *qrow = h_q4 + (size_t)n * (size_t)K8;
                    uint16_t *srow = h_sc + (size_t)n * (size_t)ng;
                    uint8_t  *zrow = h_zp + (size_t)n * (size_t)ng;
                    for (int gi = 0; gi < ng; gi++) {
                        int k0 = gi * gs;
                        float vmin = h_W[(size_t)k0 * (size_t)N + (size_t)n];
                        float vmax = vmin;
                        for (int i = 1; i < gs; i++) {
                            float v = h_W[(size_t)(k0 + i) * (size_t)N + (size_t)n];
                            if (v < vmin) vmin = v;
                            if (v > vmax) vmax = v;
                        }
                        if (vmin > 0.0f) vmin = 0.0f;
                        if (vmax < 0.0f) vmax = 0.0f;
                        float scale = (vmax - vmin) / 15.0f;
                        if (scale < 1e-7f) scale = 1e-7f;
                        int zp = (int)lrintf(-vmin / scale);
                        if (zp < 0) zp = 0;
                        if (zp > 15) zp = 15;
                        srow[gi] = merge_f32_to_fp16_bits(scale);
                        zrow[gi] = (uint8_t)zp;
                        float inv_s = 1.0f / st_half_bits_to_f32(srow[gi]);
                        for (int i = 0; i < gs; i += 8) {
                            uint32_t packed = 0;
                            for (int b = 0; b < 8; b++) {
                                float v = h_W[(size_t)(k0 + i + b) * (size_t)N + (size_t)n];
                                int q = (int)lrintf(v * inv_s) + zp;
                                if (q < 0) q = 0;
                                if (q > 15) q = 15;
                                packed |= ((uint32_t)q << (4 * b));
                            }
                            qrow[(k0 + i) >> 3] = packed;
                        }
                    }
                }
                write_ok = tkm_st_write_w4a16_node(rt, nid, h_q4, h_sc, h_zp);
            }
            free(h_q4); free(h_sc); free(h_zp);
        } else if (st->quant_type == TKM_QUANT_W8A16) {
            int gs = st->quant_group_size > 0 ? st->quant_group_size : 128;
            int ng = K / gs;
            int8_t   *h_q8 = (int8_t*)calloc((size_t)N * (size_t)K, sizeof(int8_t));
            uint16_t *h_sc = (uint16_t*)calloc((size_t)N * (size_t)ng, sizeof(uint16_t));
            if (h_q8 && h_sc) {
                for (int n = 0; n < N; n++) {
                    int8_t   *qrow = h_q8 + (size_t)n * (size_t)K;
                    uint16_t *srow = h_sc + (size_t)n * (size_t)ng;
                    for (int gi = 0; gi < ng; gi++) {
                        int k0 = gi * gs;
                        float amax = 0.0f;
                        for (int i = 0; i < gs; i++) {
                            float a = fabsf(h_W[(size_t)(k0 + i) * (size_t)N + (size_t)n]);
                            if (a > amax) amax = a;
                        }
                        float scale = amax / 127.0f;
                        if (scale < 1e-7f) scale = 1e-7f;
                        srow[gi] = merge_f32_to_fp16_bits(scale);
                        float inv_s = 1.0f / st_half_bits_to_f32(srow[gi]);
                        for (int i = 0; i < gs; i++) {
                            int q = (int)lrintf(h_W[(size_t)(k0 + i) * (size_t)N + (size_t)n] * inv_s);
                            if (q < -127) q = -127;
                            if (q > 127) q = 127;
                            qrow[k0 + i] = (int8_t)q;
                        }
                    }
                }
                write_ok = tkm_st_write_w8a16_node(rt, nid, h_q8, h_sc);
            }
            free(h_q8); free(h_sc);
        } else {
            write_ok = tkm_audit_write_node_weights(rt, nid, h_W, NULL, NULL, NULL);
        }
        free(h_W);
        if (!write_ok) return 0;

        /* Zero LoRA A/B weights so merged delta is not double-applied */
        for (int s = 0; s < st->lora_slices; s++) {
            int Ns = st->lora_slice_n[s];
            if (Ns <= 0) continue;
            float *z_A = (float*)calloc((size_t)K * (size_t)r, sizeof(float));
            float *z_B = (float*)calloc((size_t)r * (size_t)Ns, sizeof(float));
            int z_ok = (z_A && z_B && tkm_st_write_lora_slice(rt, nid, s, z_A, z_B));
            free(z_A);
            free(z_B);
            if (!z_ok) return 0;
        }
    }
    return 1;
}

} /* extern "C" */

