// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/* src/tkm_kv_infer.cu -- Stateful KV-Cache, Speculative Decoding, Multimodal & Alignment */
#include "tkm_gpu_internal.cuh"
#include "tkm_sampling_helpers.cuh"

__global__ __launch_bounds__(256, 2)
void k_sample_logits_f32(const float * __restrict__ d_logits,
                         float * __restrict__ d_ws,
                         const TkmSampleCfg * __restrict__ d_cfg,
                         uint64_t * __restrict__ d_rng_state,
                         const int32_t * __restrict__ d_history,
                         const int32_t * __restrict__ d_hist_len,
                         const uint32_t * __restrict__ d_bitmask,
                         const int32_t * __restrict__ d_mask_active,
                         int32_t * __restrict__ d_sampled_tok,
                         int B, int V, int max_seq_len) {
    int b = blockIdx.x;
    if (b >= B || V <= 0) return;
    int tid = threadIdx.x;

    __shared__ float   s_val[256];
    __shared__ int32_t s_idx[256];
    __shared__ int32_t s_recent[256];
    __shared__ float   s_f8[8];
    __shared__ int32_t s_i8[8];
    __shared__ float   s_u;

    s_val[tid] = 0.0f; s_idx[tid] = 0; s_recent[tid] = -1;
    if (tid < 8) { s_f8[tid] = 0.0f; s_i8[tid] = 0; }
    if (tid == 0) s_u = 0.0f;
    __syncthreads();

    const float *logits_b = d_logits + (size_t)b * V;
    float *ws_b = d_ws + (size_t)b * V;
    TkmSampleCfg cfg = *d_cfg;
    int hist_len = d_hist_len ? *d_hist_len : 0;
    if (hist_len > max_seq_len) hist_len = max_seq_len;
    if (hist_len < 0) hist_len = 0;
    int mask_active = (d_mask_active && *d_mask_active != 0 && d_bitmask) ? 1 : 0;

    for (int v = tid; v < V; v += 256) {
        float x = logits_b[v];
        if (!isfinite(x)) x = (x > 0.0f) ? 1e30f : -1e30f;
        ws_b[v] = x;
    }
    __syncthreads();

    float gmin = 0.0f, gmax = 0.0f;
    int32_t gargmax = 0, unmasked_cnt = V;
    const int32_t *hist_ptr = (d_history && hist_len > 0) ? (d_history + (size_t)b * max_seq_len) : NULL;
    sample_prepare_logits_256(ws_b, cfg, hist_ptr, hist_len, V, max_seq_len,
                              d_bitmask, mask_active, s_val, s_idx, s_recent, s_i8,
                              &gmin, &gmax, &gargmax, &unmasked_cnt);

    if (cfg.temperature <= 0.0f || cfg.top_k == 1 || cfg.top_p <= 0.0f ||
        unmasked_cnt <= 1 || gmax <= -3.0e38f) {
        if (tid == 0) d_sampled_tok[b] = gargmax;
        return;
    }

    if (tid == 0) {
        uint64_t z = (d_rng_state[b] += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        s_u = (float)((uint32_t)(z >> 40)) * (1.0f / 16777216.0f);
    }
    __syncthreads();

    float inv_temp = 1.0f / fmaxf(cfg.temperature, 1e-5f);
    uint32_t tau_k_ord = 0, tau_p_ord = 0;
    int max_tie_k_v = V - 1, max_tie_p_v = V - 1;
    float final_sum = sample_compute_topk_topp_256(
        ws_b, cfg, V, unmasked_cnt, gmin, gmax, inv_temp,
        s_idx, s_f8, s_i8, &tau_k_ord, &max_tie_k_v, &tau_p_ord, &max_tie_p_v);

    int32_t chosen = sample_from_filtered_cdf_256(
        ws_b, V, gmax, inv_temp, final_sum, s_u,
        tau_k_ord, max_tie_k_v, tau_p_ord, max_tie_p_v,
        -1, gargmax, s_val, s_idx, s_f8, s_i8);
    if (tid == 0) d_sampled_tok[b] = chosen;
}

__global__ __launch_bounds__(32, 1)
void k_spec_stage_history(const int32_t * __restrict__ d_kv_pos,
                          const int32_t * __restrict__ d_spec_m,
                          const int32_t * __restrict__ d_spec_toks,
                          int32_t * __restrict__ d_history,
                          int max_seq_len) {
    if (blockIdx.x != 0) return;
    int start_pos = *d_kv_pos;
    int m = *d_spec_m;
    if (!d_history || start_pos < 0 || m <= 0) return;
    for (int i = threadIdx.x; i < m; i += blockDim.x) {
        if (start_pos + i < max_seq_len) {
            d_history[start_pos + i] = d_spec_toks[i];
        }
    }
}

__global__ __launch_bounds__(256, 2)
void k_speculative_verify_f16(const __half * __restrict__ logits_h,
                              float * __restrict__ ws_b,
                              const int32_t * __restrict__ d_verify_toks,
                              const TkmSampleCfg * __restrict__ d_cfg,
                              uint64_t * __restrict__ d_rng_state,
                              int32_t * __restrict__ d_history,
                              int32_t * __restrict__ d_kv_pos,
                              int32_t * __restrict__ d_sampled_tok,
                              const uint32_t * __restrict__ d_bitmask,
                              const int32_t * __restrict__ d_mask_active,
                              const uint32_t * __restrict__ d_spec_bitmasks,
                              const int32_t * __restrict__ d_spec_mask_steps,
                              int mask_words,
                              int32_t * __restrict__ d_out_accepted,
                              const int32_t * __restrict__ d_num_draft_ptr,
                              int start_pos, int num_draft, int V, int max_seq_len, int is_bf16) {
    if (blockIdx.x != 0 || V <= 0) return;
    int tid = threadIdx.x;
    int cur_start  = d_num_draft_ptr ? (*d_kv_pos)        : start_pos;
    int cur_ndraft = d_num_draft_ptr ? (*d_num_draft_ptr) : num_draft;
    if (cur_ndraft < 1) cur_ndraft = 1;

    __shared__ float   s_val[256];
    __shared__ int32_t s_idx[256];
    __shared__ int32_t s_recent[256];
    __shared__ float   s_f8[8];
    __shared__ int32_t s_i8[8];
    __shared__ float   s_u;
    __shared__ int32_t s_stop;
    __shared__ int32_t s_emitted;
    __shared__ int32_t s_last_tok;

    s_val[tid] = 0.0f; s_idx[tid] = 0; s_recent[tid] = -1;
    if (tid < 8) { s_f8[tid] = 0.0f; s_i8[tid] = 0; }
    if (tid == 0) { s_u = 0.0f; s_stop = 0; s_emitted = 0; s_last_tok = 0; }
    __syncthreads();

    TkmSampleCfg cfg = *d_cfg;
    int mask_active = (d_mask_active && *d_mask_active != 0 && d_bitmask) ? 1 : 0;
    int spec_mask_steps = (d_spec_mask_steps && d_spec_bitmasks && mask_words > 0) ? *d_spec_mask_steps : 0;
    float inv_temp = 1.0f / fmaxf(cfg.temperature, 1e-5f);

    for (int j = 0; j <= cur_ndraft; j++) {
        const __half *row_h = logits_h + (size_t)j * (size_t)V;
        for (int v = tid; v < V; v += 256) {
            float x = tkm_ld_act(&row_h[v], is_bf16);
            if (!isfinite(x)) x = (x > 0.0f) ? 1e30f : -1e30f;
            ws_b[v] = x;
        }
        __syncthreads();

        int hist_len = cur_start + j + 1;
        if (hist_len > max_seq_len) hist_len = max_seq_len;
        float gmin = 0.0f, gmax = 0.0f;
        int32_t gargmax = 0, unmasked_cnt = V;
        const uint32_t *step_bm = (j < spec_mask_steps) ? (d_spec_bitmasks + (size_t)j * (size_t)mask_words) : d_bitmask;
        int step_mask_active = (j < spec_mask_steps) ? 1 : mask_active;
        sample_prepare_logits_256(ws_b, cfg, d_history, hist_len, V, max_seq_len,
                                  step_bm, step_mask_active, s_val, s_idx, s_recent, s_i8,
                                  &gmin, &gmax, &gargmax, &unmasked_cnt);

        int32_t draft_tok = (j < cur_ndraft) ? d_verify_toks[j + 1] : -1;
        int greedy = (cfg.temperature <= 0.0f || cfg.top_k == 1 || cfg.top_p <= 0.0f ||
                      unmasked_cnt <= 1 || gmax <= -3.0e38f);
        if (greedy) {
            if (tid == 0) {
                d_out_accepted[1 + j] = gargmax;
                s_last_tok = gargmax;
                s_emitted = j + 1;
                if (j >= cur_ndraft || gargmax != draft_tok) s_stop = 1;
            }
            __syncthreads();
            if (s_stop) break;
            continue;
        }

        if (tid == 0) {
            uint64_t z = (d_rng_state[0] += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z = z ^ (z >> 31);
            s_u = (float)((uint32_t)(z >> 40)) * (1.0f / 16777216.0f);
        }
        __syncthreads();

        uint32_t tau_k_ord = 0, tau_p_ord = 0;
        int max_tie_k_v = V - 1, max_tie_p_v = V - 1;
        float final_sum = sample_compute_topk_topp_256(
            ws_b, cfg, V, unmasked_cnt, gmin, gmax, inv_temp,
            s_idx, s_f8, s_i8, &tau_k_ord, &max_tie_k_v, &tau_p_ord, &max_tie_p_v);

        if (final_sum <= 0.0f) {
            if (tid == 0) {
                d_out_accepted[1 + j] = gargmax;
                s_last_tok = gargmax;
                s_emitted = j + 1;
                if (j >= cur_ndraft || gargmax != draft_tok) s_stop = 1;
            }
            __syncthreads();
            if (s_stop) break;
            continue;
        }

        if (j < cur_ndraft) {
            float p_d_unnorm = 0.0f;
            if (draft_tok >= 0 && draft_tok < V && ws_b[draft_tok] > -3.0e38f) {
                uint32_t od = sample_flt_to_ord(ws_b[draft_tok]);
                int in_k = (od > tau_k_ord) || (od == tau_k_ord && draft_tok <= max_tie_k_v);
                int in_p = (od > tau_p_ord) || (od == tau_p_ord && draft_tok <= max_tie_p_v);
                if (in_k && in_p) p_d_unnorm = expf((ws_b[draft_tok] - gmax) * inv_temp);
            }
            float p_d = p_d_unnorm / final_sum;
            if (s_u < p_d) {
                if (tid == 0) {
                    d_out_accepted[1 + j] = draft_tok;
                    s_last_tok = draft_tok;
                    s_emitted = j + 1;
                }
                __syncthreads();
                continue;
            }
            float res_sum = final_sum - p_d_unnorm;
            float u_res = (p_d < 1.0f) ? fminf((s_u - p_d) / fmaxf(1.0f - p_d, 1e-7f), 0.9999999f) : 0.0f;
            int32_t fallback = (gargmax != draft_tok) ? gargmax : draft_tok;
            int32_t picked = sample_from_filtered_cdf_256(
                ws_b, V, gmax, inv_temp, res_sum, u_res,
                tau_k_ord, max_tie_k_v, tau_p_ord, max_tie_p_v,
                draft_tok, fallback, s_val, s_idx, s_f8, s_i8);
            if (tid == 0) {
                d_out_accepted[1 + j] = picked;
                s_last_tok = picked;
                s_emitted = j + 1;
                s_stop = 1;
            }
            __syncthreads();
            break;
        } else {
            int32_t picked = sample_from_filtered_cdf_256(
                ws_b, V, gmax, inv_temp, final_sum, s_u,
                tau_k_ord, max_tie_k_v, tau_p_ord, max_tie_p_v,
                -1, gargmax, s_val, s_idx, s_f8, s_i8);
            if (tid == 0) {
                d_out_accepted[1 + j] = picked;
                s_last_tok = picked;
                s_emitted = j + 1;
                s_stop = 1;
            }
            __syncthreads();
            break;
        }
    }

    if (tid == 0) {
        int new_pos = cur_start + s_emitted;
        if (new_pos > max_seq_len) new_pos = max_seq_len;
        d_out_accepted[0] = s_emitted;
        *d_kv_pos = new_pos;
        if (d_sampled_tok) d_sampled_tok[0] = s_last_tok;
    }
}


void tkm_gpu_free_kv_cache(TkmRuntime *rt) {
    if (!rt) return;
    TkmKvCache *kv = &rt->kv;
    if (kv->decode_exec)         cudaGraphExecDestroy(kv->decode_exec);
    if (kv->decode_cgraph)       cudaGraphDestroy(kv->decode_cgraph);
    if (kv->decode_mod)          cuModuleUnload(kv->decode_mod);
    if (kv->d_decode_arena)      cudaFree(kv->d_decode_arena);
    if (kv->d_decode_in_f32)     cudaFree(kv->d_decode_in_f32);
    if (kv->d_decode_tok_i32)    cudaFree(kv->d_decode_tok_i32);
    if (kv->d_decode_logits_f32) cudaFree(kv->d_decode_logits_f32);
    if (kv->spec_exec)           cudaGraphExecDestroy(kv->spec_exec);
    if (kv->spec_cgraph)         cudaGraphDestroy(kv->spec_cgraph);
    if (kv->spec_mod)            cuModuleUnload(kv->spec_mod);
    if (kv->d_spec_arena)        cudaFree(kv->d_spec_arena);
    if (kv->d_spec_ctrl)         cudaFree(kv->d_spec_ctrl);
    if (kv->d_splitkv_ml)        cudaFree(kv->d_splitkv_ml);
    if (kv->d_splitkv_acc)       cudaFree(kv->d_splitkv_acc);
    if (kv->d_sample_ws_f32)     cudaFree(kv->d_sample_ws_f32);
    if (kv->d_sample_cfg)        cudaFree(kv->d_sample_cfg);
    if (kv->d_sample_rng)        cudaFree(kv->d_sample_rng);
    if (kv->d_sampled_tok_i32)   cudaFree(kv->d_sampled_tok_i32);
    if (kv->d_token_history)     cudaFree(kv->d_token_history);
    if (kv->d_vocab_bitmask)       cudaFree(kv->d_vocab_bitmask);
    if (kv->d_vocab_mask_active)   cudaFree(kv->d_vocab_mask_active);
    if (kv->d_spec_vocab_bitmasks) cudaFree(kv->d_spec_vocab_bitmasks);
    if (kv->d_spec_mask_steps)     cudaFree(kv->d_spec_mask_steps);
    if (kv->d_spec_out_i32)        cudaFree(kv->d_spec_out_i32);
    if (kv->d_mm_embeds_h)       cudaFree(kv->d_mm_embeds_h);
    if (kv->d_mm_slot_map)       cudaFree(kv->d_mm_slot_map);
    if (kv->d_kv_pos)            cudaFree(kv->d_kv_pos);
    for (int l = 0; l < kv->num_kv_layers; l++) {
        if (kv->d_k_cache[l]) cudaFree(kv->d_k_cache[l]);
        if (kv->d_v_cache[l]) cudaFree(kv->d_v_cache[l]);
        if (kv->d_k_q8[l])    cudaFree(kv->d_k_q8[l]);
        if (kv->d_v_q8[l])    cudaFree(kv->d_v_q8[l]);
        if (kv->d_k_q4[l])    cudaFree(kv->d_k_q4[l]);
        if (kv->d_v_q4[l])    cudaFree(kv->d_v_q4[l]);
        if (kv->d_k_sc[l])    cudaFree(kv->d_k_sc[l]);
        if (kv->d_v_sc[l])    cudaFree(kv->d_v_sc[l]);
        if (kv->d_k_zp[l])     cudaFree(kv->d_k_zp[l]);
        if (kv->d_v_zp[l])     cudaFree(kv->d_v_zp[l]);
        if (kv->d_k_ex_val[l]) cudaFree(kv->d_k_ex_val[l]);
        if (kv->d_k_ex_idx[l]) cudaFree(kv->d_k_ex_idx[l]);
    }
    tkm_graph_free(&kv->decode_graph);
    tkm_graph_free(&kv->spec_graph);
    free(kv->node_to_kv_slot);
    free(kv->decode_fwd_funcs);
    free(kv->spec_fwd_funcs);
    memset(kv, 0, sizeof(*kv));
}


/* =========================================================================
   Stateful KV-Cache Autoregressive Inference Engine (Milestone 3 / v6.0.0)
   ========================================================================= */
static void *resolve_sub_arg_ptr(TkmRuntime *rt, const TkmGraph *sub_g, uint8_t *sub_arena, const TkmKernelArg *a) {
    int nid = a->node_id;
    const TkmNode *n = (nid >= 0) ? &sub_g->nodes[nid] : NULL;
    switch (a->kind) {
        case KARG_IN_MAIN:
        case KARG_OUT_MAIN:
        case KARG_BRANCH_IN:   return sub_arena + (n ? n->out_offset : 0);
        case KARG_BIAS:        return rt->nstate[nid].d_bias;
        case KARG_WEIGHT_VEC:  return rt->nstate[nid].d_w_vec;
        case KARG_BETA:        return rt->nstate[nid].d_beta;
        case KARG_SAVE_ISTD:   return rt->nstate[nid].d_save_istd;
        case KARG_SAVE_XHAT:   return rt->nstate[nid].d_save_xhat;
        case KARG_SAVE_MASK:   return rt->nstate[nid].d_save_mask;
        case KARG_STEP_SEED:   return rt->d_seed;
        case KARG_POS_OFFSET:  return rt->paged.paged_pos_active ? rt->paged.d_rope_pos : rt->kv.d_kv_pos;
        case KARG_MROPE_POS:   return rt->d_mrope_pos ? (void*)rt->d_mrope_pos : (void*)rt->d_zero_i32;
        default:               return NULL;
    }
}

void tkm_gpu_launch_sub_plasma_sig(TkmRuntime *rt, const TkmGraph *sub_g, uint8_t *sub_arena,
                                  CUfunction fn, const TkmKernelSig *sig) {
    void *ptrs[TKM_MAX_KARGS];
    void *kargs[TKM_MAX_KARGS];
    for (int i = 0; i < sig->num_args; i++) {
        ptrs[i]  = resolve_sub_arg_ptr(rt, sub_g, sub_arena, &sig->args[i]);
        kargs[i] = (void*)&ptrs[i];
    }
    CU_CHECK(cuLaunchKernel(fn, sig->grid_x, 1, 1, sig->block_x, 1, 1, 0, (CUstream)rt->stream, kargs, NULL));
}


static void init_sub_graph_for_seq(const TkmGraph *src_g, TkmGraph *dst_g, int logits_nid, int seq_len) {
    tkm_graph_clone(dst_g, src_g);
    for (int i = logits_nid + 1; i < dst_g->num_nodes; i++) {
        dst_g->nodes[i].dead = 1;
    }
    for (int i = 0; i < dst_g->num_nodes; i++) {
        dst_g->nodes[i].H = 1;
        dst_g->nodes[i].W = seq_len;
    }
    int B = dst_g->batch_size;
    for (int gid = 0; gid < dst_g->num_groups; gid++) {
        PlasmaGroup *pg = &dst_g->groups[gid];
        pg->H = 1; pg->W = seq_len;
        int bx = 256;
        tkm_compute_plasma_group_launch_dims(dst_g, pg, B * seq_len,
                                             &pg->fwd_sig.grid_x, &pg->bwd_sig.grid_x, &bx);
        pg->fwd_sig.block_x = pg->bwd_sig.block_x = bx;
    }
    tkm_plan_memory_ex(dst_g, 0);
}

void tkm_gpu_record_decode_step_stream(TkmRuntime *rt) {
    const TkmGraph *dg = &rt->kv.decode_graph;
    int B = dg->batch_size;
    int has_emb = (tkm_gpu_graph_first_embedding_vocab(dg) > 0);

    int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
    if (!has_emb) {
        int in_elems = B * dg->nodes[0].C;
        k_f32_to_f16<<<(in_elems + 255) / 256, 256, 0, rt->stream>>>(
            rt->kv.d_decode_in_f32, (__half*)(rt->kv.d_decode_arena + dg->nodes[0].out_offset), in_elems, is_bf16);
    }

    uint8_t *executed_grp = rt->h_exec_grp_scratch;
    if (dg->num_groups > 0) memset(executed_grp, 0, (size_t)dg->num_groups);
    for (int i = 1; i <= rt->kv.logits_nid; i++) {
        const TkmNode *n = &dg->nodes[i];
        if (n->dead) continue;

        if (n->plasma_grp >= 0) {
            int gid = n->plasma_grp;
            if (dg->groups[gid].out_node_id == i && !executed_grp[gid]) {
                executed_grp[gid] = 1;
                tkm_gpu_launch_sub_plasma_sig(rt, dg, rt->kv.d_decode_arena, rt->kv.decode_fwd_funcs[gid], &dg->groups[gid].fwd_sig);
            }
            continue;
        }

        void *in_ptr  = rt->kv.d_decode_arena + dg->nodes[n->in0].out_offset;
        void *out_ptr = rt->kv.d_decode_arena + n->out_offset;
        int rows = B;

        switch (n->op) {
            case OP_EMBEDDING: {
                const NodeGpuState *st = &rt->nstate[i];
                int C2 = n->C / 2;
                int total = rows * C2;
                if (st->quant_type == TKM_QUANT_W4A16) {
                    k_embedding_w4_fwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        rt->kv.d_decode_tok_i32, st->d_W_q4, st->d_W_qscales, st->d_W_qzeros,
                        (__half2*)out_ptr, rows, C2, n->vocab_size, st->quant_group_size);
                } else if (st->quant_type == TKM_QUANT_W8A16) {
                    k_embedding_w8_fwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        rt->kv.d_decode_tok_i32, st->d_W_q8, st->d_W_qscales,
                        (__half2*)out_ptr, rows, C2, n->vocab_size, st->quant_group_size);
                } else {
                    k_embedding_fwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        rt->kv.d_decode_tok_i32, (const __half2*)st->d_W_h,
                        (__half2*)out_ptr, rows, C2, n->vocab_size);
                }
                break;
            }
            case OP_POS_EMBED_2D: {
                const NodeGpuState *st = &rt->nstate[i];
                int C2 = n->C / 2, total = rows * C2, G = (n->k > 0) ? n->k : 1;
                k_pos_embed_1d_fwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                    (const __half2*)in_ptr, st->d_W_h, (__half2*)out_ptr, rt->kv.d_kv_pos, B, 1, G, C2);
                break;
            }
            case OP_MOE_FFN: {
                tkm_gpu_exec_moe_fwd_ex(rt, i, n, rows, NULL, 0, in_ptr, out_ptr);
                break;
            }
            case OP_FC:
            case OP_FC_TWIN_FUSED:
            case OP_FC_QKV_FUSED: {
                tkm_gpu_exec_fc_or_quant_lora_fwd(rt, i, n, rows, in_ptr, out_ptr);
                break;
            }
            case OP_CONV1D: {
                tkm_gpu_exec_conv1d_fwd(rt, i, n, B, 1, 1, NULL, NULL, 1, 0, in_ptr, out_ptr);
                break;
            }
            case OP_CROSS_ATTN: {
                tkm_gpu_exec_cross_attn_fwd(rt, i, n, B, 1, NULL, 0, in_ptr, out_ptr);
                break;
            }
            case OP_GATED_DELTANET: {
                tkm_gpu_exec_gdn_fwd(rt, i, n, B, 1, 1, NULL, NULL, 1, 0, 0, in_ptr, out_ptr);
                break;
            }
            case OP_GQA_ATTN: {
                int hd = n->head_dim;
                int fused = (n->in1 < 0);
                const __half *Q_p = (const __half*)in_ptr;
                const __half *K_p = fused ? (Q_p + n->q_heads * hd) : (const __half*)(rt->kv.d_decode_arena + dg->nodes[n->in1].out_offset);
                const __half *V_p = fused ? (Q_p + (n->q_heads + n->kv_heads) * hd) : (const __half*)(rt->kv.d_decode_arena + dg->nodes[n->in2].out_offset);
                int slot = rt->kv.node_to_kv_slot[i];
                tkm_gpu_launch_gqa_kvcache_step(rt, n, slot, B, 1, 1, NULL, Q_p, K_p, V_p, (__half*)out_ptr);
                break;
            }
            case OP_FLATTEN:
                if (out_ptr != in_ptr)
                    CUDA_CHECK(cudaMemcpyAsync(out_ptr, in_ptr, n->out_bytes, cudaMemcpyDeviceToDevice, rt->stream));
                break;
            case OP_SOFTMAX: {
                k_softmax_fwd_h<<<(rows + 255) / 256, 256, 0, rt->stream>>>(
                    (const __half*)in_ptr, (__half*)out_ptr, rows, n->C);
                break;
            }
            default: break;
        }
    }

    int out_c = dg->nodes[rt->kv.logits_nid].C;
    int out_elems = B * out_c;
    k_f16_to_f32<<<(out_elems + 255) / 256, 256, 0, rt->stream>>>(
        (const __half*)(rt->kv.d_decode_arena + dg->nodes[rt->kv.logits_nid].out_offset),
        rt->kv.d_decode_logits_f32, out_elems, is_bf16);
    k_kvcache_record_and_advance<<<1, 256, 0, rt->stream>>>(
        rt->kv.d_kv_pos, rt->kv.max_seq_len, B,
        has_emb ? rt->kv.d_decode_tok_i32 : NULL, rt->kv.d_token_history);
    k_sample_logits_f32<<<B, 256, 0, rt->stream>>>(
        rt->kv.d_decode_logits_f32, rt->kv.d_sample_ws_f32,
        rt->kv.d_sample_cfg, rt->kv.d_sample_rng,
        rt->kv.d_token_history, rt->kv.d_kv_pos,
        rt->kv.d_vocab_bitmask, rt->kv.d_vocab_mask_active,
        rt->kv.d_sampled_tok_i32, B, out_c, rt->kv.max_seq_len);
}

int tkm_runtime_enable_kv_cache_ex(TkmRuntime *rt, int max_seq_len, TkmKvQuantType kv_quant) {
    if (!rt || max_seq_len <= 0) return 0;
    if (rt->compute_dtype == TKM_DTYPE_BF16) {
        fprintf(stderr, "[TKM API Error] KV-cache inference does not yet support BF16 runtimes; use FP16 or standard forward.\n");
        return 0;
    }
    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;
    if (B <= 0) return 0;

    int last_id = g->num_nodes - 1;
    while (last_id > 0 && g->nodes[last_id].dead) last_id--;
    int logits_nid = last_id;
    if (g->nodes[last_id].op == OP_SOFTMAX_CE ||
        g->nodes[last_id].op == OP_SOFTMAX_FOCAL ||
        g->nodes[last_id].op == OP_SOFTMAX_MSE) {
        logits_nid = g->nodes[last_id].in0;
    }
    if (logits_nid <= 0 || g->nodes[logits_nid].out_buf_id < 0) return 0;
    if (!tkm_kv_layout_supported(g, logits_nid)) return 0;

    int num_kv = 0;
    int num_stateful = 0;
    for (int i = 1; i <= logits_nid; i++) {
        const TkmNode *n = &g->nodes[i];
        if (n->dead) continue;
        if (n->cat == CAT_COORD || n->op == OP_MIXPOOL || n->op == OP_AVGPOOL ||
            n->op == OP_CONV || (n->op == OP_CONV1D && !n->causal) ||
            n->op == OP_BN || (n->op == OP_POS_EMBED_2D && n->pos2d_mode != 2) || n->op == OP_PIXEL_SHUFFLE) {
            fprintf(stderr, "[TKM KV-Cache Error] Node #%d (%s) is not compatible with sequence KV-Cache decoding.\n", i, n->tag);
            return 0;
        }
        if (n->op == OP_GQA_ATTN) {
            if (n->head_dim != 64 && n->head_dim != 128) {
                fprintf(stderr, "[TKM KV-Cache Error] KV-Cache requires head_dim 64 or 128 (got %d).\n", n->head_dim);
                return 0;
            }
            if (num_kv >= TKM_MAX_KV_LAYERS) return 0;
            num_kv++;
            num_stateful++;
        } else if (n->op == OP_GATED_DELTANET || n->op == OP_CROSS_ATTN || (n->op == OP_CONV1D && n->causal)) {
            num_stateful++;
        }
    }
    if (num_stateful == 0) {
        fprintf(stderr, "[TKM KV-Cache Error] Graph has no GQA, GatedDeltaNet, CrossGQA, or causal Conv1D layers to cache.\n");
        return 0;
    }

    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    tkm_gpu_free_kv_cache(rt);

    TkmKvCache *kv = &rt->kv;
    size_t n_nodes_alloc = (size_t)(g->num_nodes > 0 ? g->num_nodes : 1);
    kv->node_to_kv_slot = (int*)malloc(n_nodes_alloc * sizeof(int));
    for (size_t i = 0; i < n_nodes_alloc; i++) kv->node_to_kv_slot[i] = -1;
    kv->max_seq_len = max_seq_len;
    kv->logits_nid  = logits_nid;
    kv->kv_quant    = kv_quant;

    for (int i = 1; i <= logits_nid; i++) {
        const TkmNode *n = &g->nodes[i];
        if (!n->dead && n->op == OP_GQA_ATTN) {
            int slot = kv->num_kv_layers++;
            kv->node_to_kv_slot[i] = slot;
            size_t elems = (size_t)B * max_seq_len * n->kv_heads * n->head_dim;
            size_t heads_total = (size_t)B * max_seq_len * n->kv_heads;
            if (kv_quant == TKM_KV_INT8) {
                CUDA_CHECK(cudaMalloc(&kv->d_k_q8[slot], elems * sizeof(int8_t)));
                CUDA_CHECK(cudaMalloc(&kv->d_v_q8[slot], elems * sizeof(int8_t)));
                CUDA_CHECK(cudaMalloc(&kv->d_k_sc[slot], heads_total * sizeof(__half)));
                CUDA_CHECK(cudaMalloc(&kv->d_v_sc[slot], heads_total * sizeof(__half)));
                CUDA_CHECK(cudaMemset(kv->d_k_q8[slot], 0, elems * sizeof(int8_t)));
                CUDA_CHECK(cudaMemset(kv->d_v_q8[slot], 0, elems * sizeof(int8_t)));
                CUDA_CHECK(cudaMemset(kv->d_k_sc[slot], 0, heads_total * sizeof(__half)));
                CUDA_CHECK(cudaMemset(kv->d_v_sc[slot], 0, heads_total * sizeof(__half)));
            } else if (kv_quant == TKM_KV_INT4) {
                size_t grps_total = heads_total * (size_t)(n->head_dim / 32);
                CUDA_CHECK(cudaMalloc(&kv->d_k_q4[slot], (elems / 2) * sizeof(uint8_t)));
                CUDA_CHECK(cudaMalloc(&kv->d_v_q4[slot], (elems / 2) * sizeof(uint8_t)));
                CUDA_CHECK(cudaMalloc(&kv->d_k_sc[slot], grps_total * sizeof(__half)));
                CUDA_CHECK(cudaMalloc(&kv->d_v_sc[slot], grps_total * sizeof(__half)));
                CUDA_CHECK(cudaMalloc(&kv->d_k_zp[slot],     grps_total * sizeof(__half)));
                CUDA_CHECK(cudaMalloc(&kv->d_v_zp[slot],     grps_total * sizeof(__half)));
                CUDA_CHECK(cudaMalloc(&kv->d_k_ex_val[slot], grps_total * 2 * sizeof(__half2)));
                CUDA_CHECK(cudaMalloc(&kv->d_k_ex_idx[slot], grps_total * sizeof(uint8_t)));
                CUDA_CHECK(cudaMemset(kv->d_k_q4[slot],     0, (elems / 2) * sizeof(uint8_t)));
                CUDA_CHECK(cudaMemset(kv->d_v_q4[slot],     0, (elems / 2) * sizeof(uint8_t)));
                CUDA_CHECK(cudaMemset(kv->d_k_sc[slot],     0, grps_total * sizeof(__half)));
                CUDA_CHECK(cudaMemset(kv->d_v_sc[slot],     0, grps_total * sizeof(__half)));
                CUDA_CHECK(cudaMemset(kv->d_k_zp[slot],     0, grps_total * sizeof(__half)));
                CUDA_CHECK(cudaMemset(kv->d_v_zp[slot],     0, grps_total * sizeof(__half)));
                CUDA_CHECK(cudaMemset(kv->d_k_ex_val[slot], 0, grps_total * 2 * sizeof(__half2)));
                CUDA_CHECK(cudaMemset(kv->d_k_ex_idx[slot], 0, grps_total * sizeof(uint8_t)));
            } else {
                CUDA_CHECK(cudaMalloc(&kv->d_k_cache[slot], elems * sizeof(__half)));
                CUDA_CHECK(cudaMalloc(&kv->d_v_cache[slot], elems * sizeof(__half)));
                CUDA_CHECK(cudaMemset(kv->d_k_cache[slot], 0, elems * sizeof(__half)));
                CUDA_CHECK(cudaMemset(kv->d_v_cache[slot], 0, elems * sizeof(__half)));
            }
        }
    }
    CUDA_CHECK(cudaMalloc(&kv->d_kv_pos, sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(kv->d_kv_pos, 0, sizeof(int32_t)));

    int max_q_heads = 0, max_hd = 0;
    for (int i = 1; i <= logits_nid; i++) {
        const TkmNode *n = &g->nodes[i];
        if (!n->dead && n->op == OP_GQA_ATTN) {
            if (n->q_heads > max_q_heads) max_q_heads = n->q_heads;
            if (n->head_dim > max_hd)     max_hd      = n->head_dim;
        }
    }
    int want_splits = (max_seq_len <= TKM_SPLITKV_MIN_CHUNK) ? 1 : ((max_seq_len + TKM_SPLITKV_MIN_CHUNK - 1) / TKM_SPLITKV_MIN_CHUNK);
    if (want_splits > TKM_SPLITKV_MAX_SPLITS) want_splits = TKM_SPLITKV_MAX_SPLITS;
    kv->splitkv_num_splits  = want_splits;
    kv->splitkv_max_q_heads = max_q_heads;
    kv->splitkv_max_hd      = max_hd;
    kv->splitkv_max_clen    = 8;
    if (want_splits > 1 && max_q_heads > 0 && max_hd > 0) {
        size_t ml_cnt = (size_t)B * (size_t)kv->splitkv_max_clen * (size_t)max_q_heads * (size_t)want_splits;
        CUDA_CHECK(cudaMalloc(&kv->d_splitkv_ml,  ml_cnt * sizeof(float2)));
        CUDA_CHECK(cudaMalloc(&kv->d_splitkv_acc, ml_cnt * (size_t)max_hd * sizeof(float)));
        CUDA_CHECK(cudaMemset(kv->d_splitkv_ml,  0, ml_cnt * sizeof(float2)));
        CUDA_CHECK(cudaMemset(kv->d_splitkv_acc, 0, ml_cnt * (size_t)max_hd * sizeof(float)));
    }
    {
        int s_cap = g->nodes[0].H * g->nodes[0].W;
        int max_m = (s_cap < 8) ? s_cap : 8;
        const TkmNode *ln_spec = &g->nodes[logits_nid];
        if (ln_spec->chunk_rows > 0 && ln_spec->chunk_rows < max_m) max_m = ln_spec->chunk_rows;
        kv->spec_seq_cap = max_m;
    }

    init_sub_graph_for_seq(g, &kv->decode_graph, logits_nid, 1);

    char *decode_src = tkm_codegen_cuda_string(&kv->decode_graph);
    if (!tkm_gpu_compile_nvrtc_module_ex2(rt->strict_ieee, rt->compute_dtype, 1,
                                          decode_src, "tkm_decode_seq1.cu", &kv->decode_mod)) {
        free(decode_src);
        fprintf(stderr, "[TKM NVRTC Error] Failed to compile tkm_decode_seq1.cu\n");
        exit(1);
    }
    free(decode_src);
    kv->decode_fwd_funcs = (CUfunction*)calloc((size_t)(kv->decode_graph.num_groups > 0 ? kv->decode_graph.num_groups : 1), sizeof(CUfunction));
    for (int gid = 0; gid < kv->decode_graph.num_groups; gid++) {
        CU_CHECK(cuModuleGetFunction(&kv->decode_fwd_funcs[gid], kv->decode_mod,
                                     kv->decode_graph.groups[gid].fwd_sig.func_name));
    }

    size_t d_arena_sz = kv->decode_graph.total_arena_bytes > 0 ? kv->decode_graph.total_arena_bytes : 256;
    int in_c = kv->decode_graph.nodes[0].C;
    int out_c = kv->decode_graph.nodes[logits_nid].C;
    CUDA_CHECK(cudaMalloc(&kv->d_decode_arena,      d_arena_sz));
    CUDA_CHECK(cudaMemset(kv->d_decode_arena, 0,    d_arena_sz));
    CUDA_CHECK(cudaMalloc(&kv->d_decode_in_f32,     (size_t)B * in_c * sizeof(float)));
    CUDA_CHECK(cudaMemset(kv->d_decode_in_f32, 0,   (size_t)B * in_c * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&kv->d_decode_tok_i32,    (size_t)B * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(kv->d_decode_tok_i32, 0,  (size_t)B * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&kv->d_decode_logits_f32, (size_t)B * out_c * sizeof(float)));
    CUDA_CHECK(cudaMemset(kv->d_decode_logits_f32, 0, (size_t)B * out_c * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&kv->d_sample_ws_f32,     (size_t)B * out_c * sizeof(float)));
    CUDA_CHECK(cudaMemset(kv->d_sample_ws_f32, 0,   (size_t)B * out_c * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&kv->d_sample_cfg,        sizeof(TkmSampleCfg)));
    CUDA_CHECK(cudaMalloc(&kv->d_sample_rng,        (size_t)B * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&kv->d_sampled_tok_i32,   (size_t)B * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(kv->d_sampled_tok_i32, 0, (size_t)B * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&kv->d_token_history,     (size_t)B * max_seq_len * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(kv->d_token_history, 0,   (size_t)B * max_seq_len * sizeof(int32_t)));
    kv->vocab_mask_words = (out_c + 31) / 32;
    CUDA_CHECK(cudaMalloc(&kv->d_vocab_bitmask,     (size_t)kv->vocab_mask_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(kv->d_vocab_bitmask, 0xFF,(size_t)kv->vocab_mask_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&kv->d_vocab_mask_active, sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(kv->d_vocab_mask_active, 0, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&kv->d_spec_vocab_bitmasks,
                          (size_t)(TKM_MAX_SPEC_DRAFT + 1) * (size_t)kv->vocab_mask_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(kv->d_spec_vocab_bitmasks, 0xFF,
                          (size_t)(TKM_MAX_SPEC_DRAFT + 1) * (size_t)kv->vocab_mask_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&kv->d_spec_mask_steps,   sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(kv->d_spec_mask_steps, 0, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&kv->d_spec_out_i32,      (TKM_MAX_SPEC_DRAFT + 2) * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(kv->d_spec_out_i32, 0,    (TKM_MAX_SPEC_DRAFT + 2) * sizeof(int32_t)));
    {
        size_t need_mrope = 4 + 3 * (size_t)B * (size_t)max_seq_len;
        if (need_mrope > rt->mrope_pos_cap) {
            tkm_gpu_invalidate_step_graphs(rt);
            if (rt->d_mrope_pos) cudaFree(rt->d_mrope_pos);
            rt->mrope_pos_cap = need_mrope;
            CUDA_CHECK(cudaMalloc(&rt->d_mrope_pos, rt->mrope_pos_cap * sizeof(int32_t)));
            CUDA_CHECK(cudaMemset(rt->d_mrope_pos, 0, rt->mrope_pos_cap * sizeof(int32_t)));
        }
    }

    kv->h_sample_cfg = tkm_sample_cfg_default();
    kv->h_sample_cfg.temperature = 0.0f; /* Greedy fast-path default until set_sample_cfg is called */
    CUDA_CHECK(cudaMemcpy(kv->d_sample_cfg, &kv->h_sample_cfg, sizeof(TkmSampleCfg), cudaMemcpyHostToDevice));
    {
        uint64_t *h_rng = (uint64_t*)malloc((size_t)B * sizeof(uint64_t));
        for (int b = 0; b < B; b++) {
            uint64_t s = kv->h_sample_cfg.seed + (uint64_t)b * 0x9E3779B97F4A7C15ULL;
            h_rng[b] = s ? s : 0x5DEECE66DULL;
        }
        CUDA_CHECK(cudaMemcpy(kv->d_sample_rng, h_rng, (size_t)B * sizeof(uint64_t), cudaMemcpyHostToDevice));
        free(h_rng);
    }

    kv->enabled = 1;
    kv->cur_pos = 0;

    /* Warm up cuBLAS FP16/BF16 Tensor Core module before stream capture */
    CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        8, 8, 8, rt->d_one, kv->d_decode_arena, rt->act_cuda_type, 8,
        kv->d_decode_arena, rt->act_cuda_type, 8, rt->d_zero,
        kv->d_decode_arena + 128, rt->act_cuda_type, 8,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CUDA_CHECK(cudaMemsetAsync(kv->d_decode_arena, 0, d_arena_sz, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));

    if (rt->has_moe_offload) {
        kv->decode_cgraph = NULL;
        kv->decode_exec   = NULL;
        kv->decode_captured = 1;
    } else {
        CUDA_CHECK(cudaStreamBeginCapture(rt->stream, cudaStreamCaptureModeGlobal));
        tkm_gpu_record_decode_step_stream(rt);
        CUDA_CHECK(cudaStreamEndCapture(rt->stream, &kv->decode_cgraph));
        CUDA_CHECK(tkm_graph_instantiate(&kv->decode_exec, kv->decode_cgraph));
        kv->decode_captured = 1;
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    }
    return 1;
}

void tkm_gpu_destroy_kv_graphs(TkmRuntime *rt) {
    if (!rt || !rt->kv.enabled) return;
    if (rt->kv.decode_exec || rt->kv.decode_cgraph || rt->kv.spec_exec || rt->kv.spec_cgraph) {
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    }
    if (rt->kv.decode_exec)   { cudaGraphExecDestroy(rt->kv.decode_exec); rt->kv.decode_exec = NULL; }
    if (rt->kv.decode_cgraph) { cudaGraphDestroy(rt->kv.decode_cgraph);   rt->kv.decode_cgraph = NULL; }
    if (rt->kv.spec_exec)     { cudaGraphExecDestroy(rt->kv.spec_exec);   rt->kv.spec_exec = NULL; }
    if (rt->kv.spec_cgraph)   { cudaGraphDestroy(rt->kv.spec_cgraph);     rt->kv.spec_cgraph = NULL; }
    rt->kv.spec_captured = 0;
}

void tkm_gpu_recapture_kv_decode_graph(TkmRuntime *rt) {
    if (!rt || !rt->kv.enabled || !rt->kv.decode_captured || rt->has_moe_offload) return;
    if (rt->kv.decode_exec) return;
    CUDA_CHECK(cudaStreamBeginCapture(rt->stream, cudaStreamCaptureModeGlobal));
    tkm_gpu_record_decode_step_stream(rt);
    CUDA_CHECK(cudaStreamEndCapture(rt->stream, &rt->kv.decode_cgraph));
    CUDA_CHECK(tkm_graph_instantiate(&rt->kv.decode_exec, rt->kv.decode_cgraph));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
}

int tkm_runtime_enable_kv_cache(TkmRuntime *rt, int max_seq_len) {
    return tkm_runtime_enable_kv_cache_ex(rt, max_seq_len, rt ? rt->graph.default_kv_quant : TKM_KV_FP16);
}

void tkm_runtime_reset_kv_cache(TkmRuntime *rt) {
    if (!rt || !rt->kv.enabled) return;
    TKM_SET_DEV(rt);
    rt->kv.cur_pos = 0;
    CUDA_CHECK(cudaMemsetAsync(rt->kv.d_kv_pos, 0, sizeof(int32_t), rt->stream));
    for (int i = 1; i < rt->graph.num_nodes; i++) {
        const TkmNode *n = &rt->graph.nodes[i];
        if (n->dead) continue;
        NodeGpuState *st = &rt->nstate[i];
        if (n->op == OP_GATED_DELTANET && st->d_gdn_state) {
            size_t se = (size_t)st->gdn_state_slots * (size_t)n->q_heads * (size_t)n->head_dim * (size_t)n->head_dim;
            CUDA_CHECK(cudaMemsetAsync(st->d_gdn_state, 0, se * sizeof(float), rt->stream));
        } else if (n->op == OP_CONV1D && n->causal && st->d_conv1d_state && n->k > 1) {
            int max_seqs = (rt->graph.batch_size > 64) ? rt->graph.batch_size : 64;
            int in_c = rt->graph.nodes[n->in0].C;
            CUDA_CHECK(cudaMemsetAsync(st->d_conv1d_state, 0,
                                       (size_t)max_seqs * (size_t)(n->k - 1) * (size_t)in_c * sizeof(__half), rt->stream));
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
}

int tkm_runtime_get_kv_cache_pos(const TkmRuntime *rt) {
    if (!rt || !rt->kv.enabled) return 0;
    return rt->kv.cur_pos;
}

size_t tkm_runtime_prefill(TkmRuntime *rt, const float *h_input, int prompt_len,
                           float *h_last_logits, size_t output_capacity) {
    if (!rt || !rt->kv.enabled || !h_input || !h_last_logits || prompt_len <= 0) return 0;
    if (rt->kv.cur_pos + prompt_len > rt->kv.max_seq_len) {
        fprintf(stderr, "[TKM KV-Cache Error] Prefill (%d + %d) exceeds max_seq_len (%d).\n",
                rt->kv.cur_pos, prompt_len, rt->kv.max_seq_len);
        return 0;
    }
    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;
    int S_cap = g->nodes[0].H * g->nodes[0].W;
    int C_in  = g->nodes[0].C;
    int C_out = g->nodes[rt->kv.logits_nid].C;
    size_t out_elems = (size_t)B * C_out;
    if (output_capacity < out_elems) return 0;

    int emb_v = tkm_gpu_graph_first_embedding_vocab(g);
    int in_cap_elems = B * S_cap * C_in;
    int last_clen = 1;

    rt->kv.prefill_active = 1;
    for (int off = 0; off < prompt_len; off += S_cap) {
        int clen = (prompt_len - off < S_cap) ? (prompt_len - off) : S_cap;
        last_clen = clen;
        int32_t base_pos = (int32_t)rt->kv.cur_pos;
        CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_kv_pos, &base_pos, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
        if (clen < S_cap) {
            CUDA_CHECK(cudaMemsetAsync(rt->d_input_f32, 0, (size_t)in_cap_elems * sizeof(float), rt->stream));
        }
        for (int b = 0; b < B; b++) {
            CUDA_CHECK(cudaMemcpyAsync(
                rt->d_input_f32 + (size_t)b * S_cap * C_in,
                h_input + ((size_t)b * prompt_len + off) * C_in,
                (size_t)clen * C_in * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
        }
        if (emb_v > 0) {
            k_f32_to_i32_clamp<<<(in_cap_elems + 255) / 256, 256, 0, rt->stream>>>(
                rt->d_input_f32, rt->d_tokens_i32, in_cap_elems, emb_v);
        } else {
            int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
            k_f32_to_f16<<<(in_cap_elems + 255) / 256, 256, 0, rt->stream>>>(
                rt->d_input_f32, (__half*)(rt->d_arena + g->nodes[0].out_offset), in_cap_elems, is_bf16);
        }
        rt->kv.prefill_chunk_len = clen;
        tkm_gpu_execute_forward_pass(rt, 1, B);
        rt->kv.cur_pos += clen;
    }
    rt->kv.prefill_active = 0;

    int32_t final_pos = (int32_t)rt->kv.cur_pos;
    CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_kv_pos, &final_pos, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    int ext_seq = (g->nodes[rt->kv.logits_nid].chunk_rows > 0) ? 1 : S_cap;
    int ext_tok = (g->nodes[rt->kv.logits_nid].chunk_rows > 0) ? 0 : (last_clen - 1);
    int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
    k_extract_last_token_f32<<<((int)out_elems + 255) / 256, 256, 0, rt->stream>>>(
        (const __half*)(rt->d_arena + g->nodes[rt->kv.logits_nid].out_offset),
        rt->kv.d_decode_logits_f32, B, ext_seq, ext_tok, C_out, is_bf16);
    CUDA_CHECK(cudaMemcpyAsync(h_last_logits, rt->kv.d_decode_logits_f32,
                               out_elems * sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return out_elems;
}

size_t tkm_runtime_prefill_tokens(TkmRuntime *rt, const int32_t *h_tokens, int prompt_len,
                                  float *h_last_logits, size_t output_capacity) {
    if (!rt || !rt->kv.enabled || !h_tokens || !h_last_logits || prompt_len <= 0) return 0;
    if (tkm_gpu_graph_first_embedding_vocab(&rt->graph) <= 0) return 0;
    if (rt->kv.cur_pos + prompt_len > rt->kv.max_seq_len) {
        fprintf(stderr, "[TKM KV-Cache Error] Token prefill (%d + %d) exceeds max_seq_len (%d).\n",
                rt->kv.cur_pos, prompt_len, rt->kv.max_seq_len);
        return 0;
    }
    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;
    int S_cap = g->nodes[0].H * g->nodes[0].W;
    int C_out = g->nodes[rt->kv.logits_nid].C;
    size_t out_elems = (size_t)B * C_out;
    if (output_capacity < out_elems) return 0;

    int last_clen = 1;
    rt->kv.prefill_active = 1;
    for (int off = 0; off < prompt_len; off += S_cap) {
        int clen = (prompt_len - off < S_cap) ? (prompt_len - off) : S_cap;
        last_clen = clen;
        int32_t base_pos = (int32_t)rt->kv.cur_pos;
        CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_kv_pos, &base_pos, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
        if (clen < S_cap) {
            CUDA_CHECK(cudaMemsetAsync(rt->d_tokens_i32, 0, (size_t)B * S_cap * sizeof(int32_t), rt->stream));
        }
        for (int b = 0; b < B; b++) {
            CUDA_CHECK(cudaMemcpyAsync(
                rt->d_tokens_i32 + (size_t)b * S_cap,
                h_tokens + (size_t)b * prompt_len + off,
                (size_t)clen * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
            if (rt->kv.d_token_history) {
                CUDA_CHECK(cudaMemcpyAsync(
                    rt->kv.d_token_history + (size_t)b * rt->kv.max_seq_len + base_pos,
                    h_tokens + (size_t)b * prompt_len + off,
                    (size_t)clen * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
            }
        }
        rt->kv.prefill_chunk_len = clen;
        tkm_gpu_execute_forward_pass(rt, 1, B);
        rt->kv.cur_pos += clen;
    }
    rt->kv.prefill_active = 0;

    int32_t final_pos = (int32_t)rt->kv.cur_pos;
    CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_kv_pos, &final_pos, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    int ext_seq = (g->nodes[rt->kv.logits_nid].chunk_rows > 0) ? 1 : S_cap;
    int ext_tok = (g->nodes[rt->kv.logits_nid].chunk_rows > 0) ? 0 : (last_clen - 1);
    int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
    k_extract_last_token_f32<<<((int)out_elems + 255) / 256, 256, 0, rt->stream>>>(
        (const __half*)(rt->d_arena + g->nodes[rt->kv.logits_nid].out_offset),
        rt->kv.d_decode_logits_f32, B, ext_seq, ext_tok, C_out, is_bf16);
    CUDA_CHECK(cudaMemcpyAsync(h_last_logits, rt->kv.d_decode_logits_f32,
                               out_elems * sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return out_elems;
}

size_t tkm_runtime_decode_step(TkmRuntime *rt, const float *h_step_input,
                               float *h_logits, size_t output_capacity) {
    if (!rt || !rt->kv.enabled || !rt->kv.decode_captured || !h_step_input || !h_logits) return 0;
    if (rt->kv.cur_pos >= rt->kv.max_seq_len) {
        fprintf(stderr, "[TKM KV-Cache Error] KV-Cache full (%d / %d).\n", rt->kv.cur_pos, rt->kv.max_seq_len);
        return 0;
    }
    const TkmGraph *dg = &rt->kv.decode_graph;
    int B = dg->batch_size;
    int in_elems = B * dg->nodes[0].C;
    size_t out_elems = (size_t)B * dg->nodes[rt->kv.logits_nid].C;
    if (output_capacity < out_elems) return 0;

    CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_decode_in_f32, h_step_input,
                               (size_t)in_elems * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
    int emb_v = tkm_gpu_graph_first_embedding_vocab(dg);
    if (emb_v > 0) {
        k_f32_to_i32_clamp<<<(in_elems + 255) / 256, 256, 0, rt->stream>>>(
            rt->kv.d_decode_in_f32, rt->kv.d_decode_tok_i32, in_elems, emb_v);
    }
    if (rt->kv.decode_exec) {
        CUDA_CHECK(cudaGraphLaunch(rt->kv.decode_exec, rt->stream));
    } else {
        tkm_gpu_record_decode_step_stream(rt);
    }
    CUDA_CHECK(cudaMemcpyAsync(h_logits, rt->kv.d_decode_logits_f32,
                               out_elems * sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    rt->kv.cur_pos++;
    return out_elems;
}

size_t tkm_runtime_decode_step_token(TkmRuntime *rt, const int32_t *h_step_tokens,
                                     float *h_logits, size_t output_capacity) {
    if (!rt || !rt->kv.enabled || !rt->kv.decode_captured || !h_step_tokens || !h_logits) return 0;
    if (tkm_gpu_graph_first_embedding_vocab(&rt->kv.decode_graph) <= 0) return 0;
    if (rt->kv.cur_pos >= rt->kv.max_seq_len) {
        fprintf(stderr, "[TKM KV-Cache Error] KV-Cache full (%d / %d).\n", rt->kv.cur_pos, rt->kv.max_seq_len);
        return 0;
    }
    const TkmGraph *dg = &rt->kv.decode_graph;
    int B = dg->batch_size;
    size_t out_elems = (size_t)B * dg->nodes[rt->kv.logits_nid].C;
    if (output_capacity < out_elems) return 0;

    CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_decode_tok_i32, h_step_tokens,
                               (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    if (rt->kv.decode_exec) {
        CUDA_CHECK(cudaGraphLaunch(rt->kv.decode_exec, rt->stream));
    } else {
        tkm_gpu_record_decode_step_stream(rt);
    }
    CUDA_CHECK(cudaMemcpyAsync(h_logits, rt->kv.d_decode_logits_f32,
                               out_elems * sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    rt->kv.cur_pos++;
    return out_elems;
}

TkmSampleCfg tkm_sample_cfg_default(void) {
    TkmSampleCfg cfg;
    cfg.temperature        = 0.7f;
    cfg.top_k              = 40;
    cfg.top_p              = 0.9f;
    cfg.repetition_penalty = 1.0f;
    cfg.repeat_last_n      = 64;
    cfg.seed               = 42ULL;
    return cfg;
}

int tkm_runtime_set_sample_cfg(TkmRuntime *rt, const TkmSampleCfg *cfg) {
    if (!rt || !rt->kv.enabled || !rt->kv.d_sample_cfg || !cfg) return 0;
    TkmSampleCfg clean = *cfg;
    if (clean.repeat_last_n < 0)   clean.repeat_last_n = 0;
    if (clean.repeat_last_n > 256) clean.repeat_last_n = 256;
    rt->kv.h_sample_cfg = clean;
    int B = rt->kv.decode_graph.batch_size;
    CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_sample_cfg, &rt->kv.h_sample_cfg,
                               sizeof(TkmSampleCfg), cudaMemcpyHostToDevice, rt->stream));
    uint64_t *h_rng = (uint64_t*)malloc((size_t)B * sizeof(uint64_t));
    if (!h_rng) return 0;
    for (int b = 0; b < B; b++) {
        uint64_t s = clean.seed + (uint64_t)b * 0x9E3779B97F4A7C15ULL;
        h_rng[b] = s ? s : 0x5DEECE66DULL;
    }
    CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_sample_rng, h_rng,
                               (size_t)B * sizeof(uint64_t), cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    free(h_rng);
    return 1;
}

int tkm_runtime_prefill_sample_tokens(TkmRuntime *rt, const int32_t *h_tokens,
                                      int prompt_len, int32_t *h_next_tokens) {
    if (!rt || !rt->kv.enabled || !h_tokens || !h_next_tokens || prompt_len <= 0) return 0;
    if (tkm_gpu_graph_first_embedding_vocab(&rt->graph) <= 0) return 0;
    if (rt->kv.cur_pos + prompt_len > rt->kv.max_seq_len) {
        fprintf(stderr, "[TKM KV-Cache Error] Token prefill (%d + %d) exceeds max_seq_len (%d).\n",
                rt->kv.cur_pos, prompt_len, rt->kv.max_seq_len);
        return 0;
    }
    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;
    int S_cap = g->nodes[0].H * g->nodes[0].W;
    int C_out = g->nodes[rt->kv.logits_nid].C;
    size_t out_elems = (size_t)B * C_out;

    int last_clen = 1;
    rt->kv.prefill_active = 1;
    for (int off = 0; off < prompt_len; off += S_cap) {
        int clen = (prompt_len - off < S_cap) ? (prompt_len - off) : S_cap;
        last_clen = clen;
        int32_t base_pos = (int32_t)rt->kv.cur_pos;
        CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_kv_pos, &base_pos, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
        if (clen < S_cap) {
            CUDA_CHECK(cudaMemsetAsync(rt->d_tokens_i32, 0, (size_t)B * S_cap * sizeof(int32_t), rt->stream));
        }
        for (int b = 0; b < B; b++) {
            CUDA_CHECK(cudaMemcpyAsync(
                rt->d_tokens_i32 + (size_t)b * S_cap,
                h_tokens + (size_t)b * prompt_len + off,
                (size_t)clen * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
            CUDA_CHECK(cudaMemcpyAsync(
                rt->kv.d_token_history + (size_t)b * rt->kv.max_seq_len + base_pos,
                h_tokens + (size_t)b * prompt_len + off,
                (size_t)clen * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
        }
        rt->kv.prefill_chunk_len = clen;
        tkm_gpu_execute_forward_pass(rt, 1, B);
        rt->kv.cur_pos += clen;
    }
    rt->kv.prefill_active = 0;

    int32_t final_pos = (int32_t)rt->kv.cur_pos;
    CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_kv_pos, &final_pos, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    int ext_seq = (g->nodes[rt->kv.logits_nid].chunk_rows > 0) ? 1 : S_cap;
    int ext_tok = (g->nodes[rt->kv.logits_nid].chunk_rows > 0) ? 0 : (last_clen - 1);
    int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
    k_extract_last_token_f32<<<((int)out_elems + 255) / 256, 256, 0, rt->stream>>>(
        (const __half*)(rt->d_arena + g->nodes[rt->kv.logits_nid].out_offset),
        rt->kv.d_decode_logits_f32, B, ext_seq, ext_tok, C_out, is_bf16);
    k_sample_logits_f32<<<B, 256, 0, rt->stream>>>(
        rt->kv.d_decode_logits_f32, rt->kv.d_sample_ws_f32,
        rt->kv.d_sample_cfg, rt->kv.d_sample_rng,
        rt->kv.d_token_history, rt->kv.d_kv_pos,
        rt->kv.d_vocab_bitmask, rt->kv.d_vocab_mask_active,
        rt->kv.d_sampled_tok_i32, B, C_out, rt->kv.max_seq_len);
    CUDA_CHECK(cudaMemcpyAsync(h_next_tokens, rt->kv.d_sampled_tok_i32,
                               (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_runtime_decode_sample_token(TkmRuntime *rt, const int32_t *h_step_tokens,
                                    int32_t *h_next_tokens) {
    if (!rt || !rt->kv.enabled || !rt->kv.decode_captured || !h_next_tokens) return 0;
    if (tkm_gpu_graph_first_embedding_vocab(&rt->kv.decode_graph) <= 0) return 0;
    if (rt->kv.cur_pos >= rt->kv.max_seq_len) {
        fprintf(stderr, "[TKM KV-Cache Error] KV-Cache full (%d / %d).\n", rt->kv.cur_pos, rt->kv.max_seq_len);
        return 0;
    }
    int B = rt->kv.decode_graph.batch_size;
    if (h_step_tokens) {
        CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_decode_tok_i32, h_step_tokens,
                                   (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    } else {
        CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_decode_tok_i32, rt->kv.d_sampled_tok_i32,
                                   (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToDevice, rt->stream));
    }
    if (rt->kv.decode_exec) {
        CUDA_CHECK(cudaGraphLaunch(rt->kv.decode_exec, rt->stream));
    } else {
        tkm_gpu_record_decode_step_stream(rt);
    }
    CUDA_CHECK(cudaMemcpyAsync(h_next_tokens, rt->kv.d_sampled_tok_i32,
                               (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    rt->kv.cur_pos++;
    return 1;
}

int tkm_runtime_set_kv_cache_pos(TkmRuntime *rt, int new_pos) {
    if (!rt || !rt->kv.enabled || new_pos < 0 || new_pos > rt->kv.max_seq_len) return 0;
    rt->kv.cur_pos = new_pos;
    int32_t p = (int32_t)new_pos;
    CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_kv_pos, &p, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_runtime_set_vocab_bitmask(TkmRuntime *rt, const uint32_t *h_bitmask, int vocab_size) {
    if (!rt || !rt->kv.enabled || !rt->kv.d_vocab_mask_active || !rt->kv.d_vocab_bitmask) return 0;
    if (!h_bitmask) {
        int32_t zero = 0;
        CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_vocab_mask_active, &zero, sizeof(int32_t),
                                   cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
        return 1;
    }
    int out_c = rt->kv.decode_graph.nodes[rt->kv.logits_nid].C;
    if (vocab_size != out_c) return 0;
    int32_t one = 1;
    CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_vocab_bitmask, h_bitmask,
                               (size_t)rt->kv.vocab_mask_words * sizeof(uint32_t),
                               cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_vocab_mask_active, &one, sizeof(int32_t),
                               cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_runtime_set_spec_vocab_bitmasks(TkmRuntime *rt, const uint32_t *h_bitmasks,
                                        int num_steps, int vocab_size) {
    if (!rt || !rt->kv.enabled || !rt->kv.d_spec_mask_steps || !rt->kv.d_spec_vocab_bitmasks) return 0;
    if (!h_bitmasks || num_steps <= 0) {
        int32_t zero = 0;
        CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_spec_mask_steps, &zero, sizeof(int32_t),
                                   cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
        return 1;
    }
    int out_c = rt->kv.decode_graph.nodes[rt->kv.logits_nid].C;
    if (vocab_size != out_c) return 0;
    if (num_steps > TKM_MAX_SPEC_DRAFT + 1) num_steps = TKM_MAX_SPEC_DRAFT + 1;
    int32_t nsteps = (int32_t)num_steps;
    CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_spec_vocab_bitmasks, h_bitmasks,
                               (size_t)num_steps * (size_t)rt->kv.vocab_mask_words * sizeof(uint32_t),
                               cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_spec_mask_steps, &nsteps, sizeof(int32_t),
                               cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_runtime_set_lora_scale(TkmRuntime *rt, float scale_multiplier) {
    if (!rt || !isfinite(scale_multiplier)) return 0;
    int any = 0;
    for (int nid = 1; nid < rt->graph.num_nodes; nid++) {
        NodeGpuState *st = &rt->nstate[nid];
        if (st->lora_r > 0 && st->d_lora_scale) {
            float eff = (st->lora_alpha / (float)st->lora_r) * scale_multiplier;
            CUDA_CHECK(cudaMemcpyAsync(st->d_lora_scale, &eff, sizeof(float), cudaMemcpyHostToDevice, rt->stream));
            any = 1;
        }
    }
    if (any) CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

static void record_spec_verify_stream(TkmRuntime *rt) {
    TkmKvCache *kv = &rt->kv;
    const TkmGraph *sg = &kv->spec_graph;
    int B = sg->batch_size;
    int seq_cap = kv->spec_seq_cap;

    k_spec_stage_history<<<1, 32, 0, rt->stream>>>(
        kv->d_kv_pos, kv->d_spec_m, kv->d_spec_tok_i32, kv->d_token_history, kv->max_seq_len);

    uint8_t *executed_grp = rt->h_exec_grp_scratch;
    if (sg->num_groups > 0) memset(executed_grp, 0, (size_t)sg->num_groups);
    for (int i = 1; i <= kv->logits_nid; i++) {
        const TkmNode *n = &sg->nodes[i];
        if (n->dead) continue;

        if (n->plasma_grp >= 0) {
            int gid = n->plasma_grp;
            if (sg->groups[gid].out_node_id == i && !executed_grp[gid]) {
                executed_grp[gid] = 1;
                tkm_gpu_launch_sub_plasma_sig(rt, sg, kv->d_spec_arena, kv->spec_fwd_funcs[gid], &sg->groups[gid].fwd_sig);
            }
            continue;
        }

        void *in_ptr  = kv->d_spec_arena + sg->nodes[n->in0].out_offset;
        void *out_ptr = kv->d_spec_arena + n->out_offset;
        int rows = B * seq_cap;

        switch (n->op) {
            case OP_EMBEDDING: {
                const NodeGpuState *st = &rt->nstate[i];
                int C2 = n->C / 2;
                int total = rows * C2;
                if (st->quant_type == TKM_QUANT_W4A16) {
                    k_embedding_w4_fwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        kv->d_spec_tok_i32, st->d_W_q4, st->d_W_qscales, st->d_W_qzeros,
                        (__half2*)out_ptr, rows, C2, n->vocab_size, st->quant_group_size);
                } else if (st->quant_type == TKM_QUANT_W8A16) {
                    k_embedding_w8_fwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        kv->d_spec_tok_i32, st->d_W_q8, st->d_W_qscales,
                        (__half2*)out_ptr, rows, C2, n->vocab_size, st->quant_group_size);
                } else {
                    k_embedding_fwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        kv->d_spec_tok_i32, (const __half2*)st->d_W_h,
                        (__half2*)out_ptr, rows, C2, n->vocab_size);
                }
                break;
            }
            case OP_POS_EMBED_2D: {
                const NodeGpuState *st = &rt->nstate[i];
                int C2 = n->C / 2, total = rows * C2, G = (n->k > 0) ? n->k : 1;
                k_pos_embed_1d_fwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                    (const __half2*)in_ptr, st->d_W_h, (__half2*)out_ptr, kv->d_kv_pos, B, seq_cap, G, C2);
                break;
            }
            case OP_MOE_FFN: {
                tkm_gpu_exec_moe_fwd_ex(rt, i, n, rows, kv->d_spec_m, 0, in_ptr, out_ptr);
                break;
            }
            case OP_FC:
            case OP_FC_TWIN_FUSED:
            case OP_FC_QKV_FUSED: {
                tkm_gpu_exec_fc_or_quant_lora_fwd_ex(rt, i, n, rows, kv->d_spec_m, in_ptr, out_ptr);
                break;
            }
            case OP_CONV1D: {
                tkm_gpu_exec_conv1d_fwd(rt, i, n, B, seq_cap, seq_cap, kv->d_spec_m, NULL, 1, 1, in_ptr, out_ptr);
                break;
            }
            case OP_CROSS_ATTN: {
                tkm_gpu_exec_cross_attn_fwd(rt, i, n, B, seq_cap, kv->d_spec_m, 0, in_ptr, out_ptr);
                break;
            }
            case OP_GATED_DELTANET: {
                tkm_gpu_exec_gdn_fwd(rt, i, n, B, seq_cap, seq_cap, kv->d_spec_m, NULL, 1, 1, 0, in_ptr, out_ptr);
                break;
            }
            case OP_GQA_ATTN: {
                int hd = n->head_dim;
                int fused = (n->in1 < 0);
                const __half *Q_p = (const __half*)in_ptr;
                const __half *K_p = fused ? (Q_p + n->q_heads * hd) : (const __half*)(kv->d_spec_arena + sg->nodes[n->in1].out_offset);
                const __half *V_p = fused ? (Q_p + (n->q_heads + n->kv_heads) * hd) : (const __half*)(kv->d_spec_arena + sg->nodes[n->in2].out_offset);
                int slot = kv->node_to_kv_slot[i];
                tkm_gpu_launch_gqa_kvcache_step(rt, n, slot, B, seq_cap, seq_cap, kv->d_spec_m, Q_p, K_p, V_p, (__half*)out_ptr);
                break;
            }
            case OP_FLATTEN:
                if (out_ptr != in_ptr)
                    CUDA_CHECK(cudaMemcpyAsync(out_ptr, in_ptr, n->out_bytes, cudaMemcpyDeviceToDevice, rt->stream));
                break;
            case OP_SOFTMAX: {
                k_softmax_fwd_h<<<(rows + 255) / 256, 256, 0, rt->stream>>>(
                    (const __half*)in_ptr, (__half*)out_ptr, rows, n->C);
                break;
            }
            default: break;
        }
    }

    const TkmNode *ln = &sg->nodes[kv->logits_nid];
    int C_out = ln->C;
    const __half *logits_h = (const __half*)(kv->d_spec_arena + ln->out_offset);
    k_speculative_verify_f16<<<1, 256, 0, rt->stream>>>(
        logits_h, kv->d_sample_ws_f32, kv->d_spec_tok_i32,
        kv->d_sample_cfg, kv->d_sample_rng, kv->d_token_history,
        kv->d_kv_pos, kv->d_sampled_tok_i32,
        kv->d_vocab_bitmask, kv->d_vocab_mask_active,
        kv->d_spec_vocab_bitmasks, kv->d_spec_mask_steps, kv->vocab_mask_words,
        kv->d_spec_out_i32, kv->d_spec_num_draft,
        0, 1, C_out, kv->max_seq_len, (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0);
    for (int i = 1; i <= kv->logits_nid; i++) {
        const TkmNode *n = &sg->nodes[i];
        if (n->dead) continue;
        NodeGpuState *st = &rt->nstate[i];
        if (n->op == OP_GATED_DELTANET && st->d_gdn_state && st->d_gdn_spec_states) {
            size_t tot = (size_t)B * (size_t)n->q_heads * (size_t)n->head_dim * (size_t)n->head_dim;
            k_gdn_commit_spec_state<<<(int)((tot + 255) / 256), 256, 0, rt->stream>>>(
                st->d_gdn_state, st->d_gdn_spec_states, kv->d_spec_out_i32,
                B, n->q_heads, n->head_dim, seq_cap);
        } else if (n->op == OP_CONV1D && n->causal && n->k > 1 && st->d_conv1d_state && st->d_conv1d_spec_in) {
            int in_c = sg->nodes[n->in0].C;
            k_conv1d_causal_state_commit_h<<<(B * in_c + 255) / 256, 256, 0, rt->stream>>>(
                st->d_conv1d_spec_in, st->d_conv1d_state, NULL, kv->d_spec_out_i32,
                B, seq_cap, seq_cap, in_c, n->k - 1);
        }
    }
}

static int ensure_spec_verify_graph(TkmRuntime *rt) {
    if (!rt || !rt->kv.enabled || rt->kv.spec_seq_cap < 2 || rt->has_moe_offload) return 0;
    TkmKvCache *kv = &rt->kv;
    if (kv->spec_captured) return 1;

    init_sub_graph_for_seq(&rt->graph, &kv->spec_graph, kv->logits_nid, kv->spec_seq_cap);
    char *spec_src = tkm_codegen_cuda_string(&kv->spec_graph);
    if (!tkm_gpu_compile_nvrtc_module_ex2(rt->strict_ieee, rt->compute_dtype, 1,
                                          spec_src, "tkm_spec_verify.cu", &kv->spec_mod)) {
        free(spec_src);
        fprintf(stderr, "[TKM NVRTC Error] Failed to compile tkm_spec_verify.cu\n");
        exit(1);
    }
    free(spec_src);
    kv->spec_fwd_funcs = (CUfunction*)calloc((size_t)(kv->spec_graph.num_groups > 0 ? kv->spec_graph.num_groups : 1), sizeof(CUfunction));
    for (int gid = 0; gid < kv->spec_graph.num_groups; gid++) {
        CU_CHECK(cuModuleGetFunction(&kv->spec_fwd_funcs[gid], kv->spec_mod,
                                     kv->spec_graph.groups[gid].fwd_sig.func_name));
    }

    size_t s_arena_sz = kv->spec_graph.total_arena_bytes > 0 ? kv->spec_graph.total_arena_bytes : 256;
    CUDA_CHECK(cudaMalloc(&kv->d_spec_arena, s_arena_sz));
    CUDA_CHECK(cudaMemset(kv->d_spec_arena, 0, s_arena_sz));
    CUDA_CHECK(cudaMalloc(&kv->d_spec_ctrl, 10 * sizeof(int32_t)));
    kv->d_spec_num_draft = &kv->d_spec_ctrl[0];
    kv->d_spec_m         = &kv->d_spec_ctrl[1];
    kv->d_spec_tok_i32   = &kv->d_spec_ctrl[2];
    int32_t init_ctrl[10] = { 1, 2, 0, 0, 0, 0, 0, 0, 0, 0 };
    CUDA_CHECK(cudaMemcpy(kv->d_spec_ctrl, init_ctrl, sizeof(init_ctrl), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    CUDA_CHECK(cudaStreamBeginCapture(rt->stream, cudaStreamCaptureModeGlobal));
    record_spec_verify_stream(rt);
    CUDA_CHECK(cudaStreamEndCapture(rt->stream, &kv->spec_cgraph));
    CUDA_CHECK(tkm_graph_instantiate(&kv->spec_exec, kv->spec_cgraph));
    kv->spec_captured = 1;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_runtime_verify_speculative_tokens(
    TkmRuntime    *target_rt,
    const int32_t *h_verify_tokens,
    int            num_draft,
    int32_t       *h_accepted_tokens,
    int           *out_num_emitted) {
    if (!target_rt || !target_rt->kv.enabled || !h_verify_tokens || !h_accepted_tokens || !out_num_emitted) return 0;
    *out_num_emitted = 0;
    if (num_draft < 1 || num_draft > TKM_MAX_SPEC_DRAFT) return 0;
    const TkmGraph *g = &target_rt->graph;
    if (g->batch_size != 1 || tkm_gpu_graph_first_embedding_vocab(g) <= 0) return 0;

    int M = num_draft + 1;
    int S_cap = g->nodes[0].H * g->nodes[0].W;
    int start_pos = target_rt->kv.cur_pos;
    if (M > S_cap || start_pos + M > target_rt->kv.max_seq_len) return 0;
    const TkmNode *ln = &g->nodes[target_rt->kv.logits_nid];
    if (ln->chunk_rows > 0 && M > ln->chunk_rows) return 0;

    if (M <= target_rt->kv.spec_seq_cap && ensure_spec_verify_graph(target_rt)) {
        int32_t bp = (int32_t)start_pos;
        int32_t h_ctrl[10];
        memset(h_ctrl, 0, sizeof(h_ctrl));
        h_ctrl[0] = (int32_t)num_draft;
        h_ctrl[1] = (int32_t)M;
        for (int j = 0; j < M; j++) h_ctrl[2 + j] = h_verify_tokens[j];
        CUDA_CHECK(cudaMemcpyAsync(target_rt->kv.d_kv_pos, &bp, sizeof(int32_t), cudaMemcpyHostToDevice, target_rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(target_rt->kv.d_spec_ctrl, h_ctrl, sizeof(h_ctrl), cudaMemcpyHostToDevice, target_rt->stream));
        CUDA_CHECK(cudaGraphLaunch(target_rt->kv.spec_exec, target_rt->stream));
        int32_t h_spec[TKM_MAX_SPEC_DRAFT + 2];
        CUDA_CHECK(cudaMemcpyAsync(h_spec, target_rt->kv.d_spec_out_i32,
                                   (size_t)(M + 1) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, target_rt->stream));
        CUDA_CHECK(cudaStreamSynchronize(target_rt->stream));

        int emitted = h_spec[0];
        if (emitted < 1) emitted = 1;
        if (emitted > M) emitted = M;
        for (int i = 0; i < emitted; i++) h_accepted_tokens[i] = h_spec[1 + i];
        *out_num_emitted = emitted;
        int new_pos = start_pos + emitted;
        if (new_pos > target_rt->kv.max_seq_len) new_pos = target_rt->kv.max_seq_len;
        target_rt->kv.cur_pos = new_pos;
        return 1;
    }

    int C_out = ln->C;
    int32_t bp = (int32_t)start_pos;
    CUDA_CHECK(cudaMemcpyAsync(target_rt->kv.d_kv_pos, &bp, sizeof(int32_t), cudaMemcpyHostToDevice, target_rt->stream));
    if (M < S_cap) {
        CUDA_CHECK(cudaMemsetAsync(target_rt->d_tokens_i32, 0, (size_t)S_cap * sizeof(int32_t), target_rt->stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(target_rt->d_tokens_i32, h_verify_tokens,
                               (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, target_rt->stream));
    if (target_rt->kv.d_token_history) {
        CUDA_CHECK(cudaMemcpyAsync(target_rt->kv.d_token_history + start_pos, h_verify_tokens,
                                   (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, target_rt->stream));
    }

    target_rt->kv.prefill_active = 1;
    target_rt->kv.spec_verify_active = 1;
    target_rt->kv.prefill_chunk_len = M;
    tkm_gpu_execute_forward_pass(target_rt, 1, 1);
    target_rt->kv.spec_verify_active = 0;
    target_rt->kv.prefill_active = 0;

    const __half *logits_h = (const __half*)(target_rt->d_arena + ln->out_offset);
    k_speculative_verify_f16<<<1, 256, 0, target_rt->stream>>>(
        logits_h, target_rt->kv.d_sample_ws_f32,
        target_rt->d_tokens_i32,
        target_rt->kv.d_sample_cfg, target_rt->kv.d_sample_rng,
        target_rt->kv.d_token_history,
        target_rt->kv.d_kv_pos, target_rt->kv.d_sampled_tok_i32,
        target_rt->kv.d_vocab_bitmask, target_rt->kv.d_vocab_mask_active,
        target_rt->kv.d_spec_vocab_bitmasks, target_rt->kv.d_spec_mask_steps,
        target_rt->kv.vocab_mask_words,
        target_rt->kv.d_spec_out_i32, NULL,
        start_pos, num_draft, C_out, target_rt->kv.max_seq_len, (target_rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0);

    int32_t h_spec[TKM_MAX_SPEC_DRAFT + 2];
    CUDA_CHECK(cudaMemcpyAsync(h_spec, target_rt->kv.d_spec_out_i32,
                               (size_t)(M + 1) * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, target_rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(target_rt->stream));

    int emitted = h_spec[0];
    if (emitted < 1) emitted = 1;
    if (emitted > M) emitted = M;
    for (int i = 0; i < emitted; i++) h_accepted_tokens[i] = h_spec[1 + i];
    *out_num_emitted = emitted;
    int new_pos = start_pos + emitted;
    if (new_pos > target_rt->kv.max_seq_len) new_pos = target_rt->kv.max_seq_len;
    target_rt->kv.cur_pos = new_pos;
    return 1;
}

int tkm_speculative_ngram_propose(const int32_t *history, int hist_len,
                                  int ngram_min, int ngram_max, int max_draft,
                                  int32_t *out_draft) {
    if (!history || !out_draft || hist_len < 2 || max_draft <= 0) return 0;
    if (ngram_min < 1) ngram_min = 1;
    if (ngram_max < ngram_min) ngram_max = ngram_min;
    if (max_draft > TKM_MAX_SPEC_DRAFT) max_draft = TKM_MAX_SPEC_DRAFT;
    for (int n = ngram_max; n >= ngram_min; n--) {
        if (hist_len <= n) continue;
        const int32_t *tail = history + (hist_len - n);
        for (int pos = hist_len - n - 1; pos >= 0; pos--) {
            if (memcmp(history + pos, tail, (size_t)n * sizeof(int32_t)) == 0) {
                int avail = hist_len - (pos + n);
                int cnt = (avail < max_draft) ? avail : max_draft;
                if (cnt > 0) {
                    memcpy(out_draft, history + pos + n, (size_t)cnt * sizeof(int32_t));
                    return cnt;
                }
            }
        }
    }
    return 0;
}

int tkm_runtime_set_mrope_positions(TkmRuntime *rt, const int32_t *h_pos_thw, int seq_len) {
    if (!rt) return 0;
    TKM_SET_DEV(rt);
    int B = rt->graph.batch_size;
    if (B <= 0) return 0;
    if (!h_pos_thw || seq_len <= 0) {
        if (rt->d_mrope_pos) {
            CUDA_CHECK(cudaMemsetAsync(rt->d_mrope_pos, 0, 4 * sizeof(int32_t), rt->stream));
            CUDA_CHECK(cudaStreamSynchronize(rt->stream));
        }
        return 1;
    }
    size_t need = 4 + 3 * (size_t)B * (size_t)seq_len;
    int reallocated = 0;
    if (need > rt->mrope_pos_cap) {
        reallocated = 1;
        tkm_gpu_invalidate_step_graphs(rt);
        tkm_gpu_destroy_kv_graphs(rt);
        if (rt->d_mrope_pos) cudaFree(rt->d_mrope_pos);
        rt->mrope_pos_cap = need;
        CUDA_CHECK(cudaMalloc(&rt->d_mrope_pos, rt->mrope_pos_cap * sizeof(int32_t)));
    }
    int32_t hdr[4] = { 1, seq_len, seq_len, 0 };
    CUDA_CHECK(cudaMemcpyAsync(rt->d_mrope_pos, hdr, 4 * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaMemcpyAsync(rt->d_mrope_pos + 4, h_pos_thw,
                               3 * (size_t)B * (size_t)seq_len * sizeof(int32_t),
                               cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    if (reallocated) {
        tkm_gpu_recapture_kv_decode_graph(rt);
    }
    return 1;
}

static int prefill_multimodal_core(TkmRuntime *rt, const int32_t *h_tokens, int prompt_len,
                                   int32_t image_token_id, const float *h_vision_embeds,
                                   int num_vision_tokens) {
    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;
    int S_cap = g->nodes[0].H * g->nodes[0].W;
    int emb_nid = -1;
    for (int i = 1; i < g->num_nodes; i++) {
        if (!g->nodes[i].dead && g->nodes[i].op == OP_EMBEDDING) { emb_nid = i; break; }
    }
    if (emb_nid < 0) return 0;
    int emb_dim = g->nodes[emb_nid].C;
    size_t vis_elems = (size_t)num_vision_tokens * (size_t)emb_dim;
    if (vis_elems > rt->kv.mm_embeds_cap) {
        if (rt->kv.d_mm_embeds_h) cudaFree(rt->kv.d_mm_embeds_h);
        rt->kv.mm_embeds_cap = vis_elems;
        CUDA_CHECK(cudaMalloc(&rt->kv.d_mm_embeds_h, vis_elems * sizeof(__half)));
    }
    size_t chunk_slots = (size_t)B * (size_t)S_cap;
    if (chunk_slots > rt->kv.mm_slot_cap) {
        if (rt->kv.d_mm_slot_map) cudaFree(rt->kv.d_mm_slot_map);
        rt->kv.mm_slot_cap = chunk_slots;
        CUDA_CHECK(cudaMalloc(&rt->kv.d_mm_slot_map, chunk_slots * sizeof(int32_t)));
    }

    float *d_vis_f32 = NULL;
    CUDA_CHECK(cudaMalloc(&d_vis_f32, vis_elems * sizeof(float)));
    CUDA_CHECK(cudaMemcpyAsync(d_vis_f32, h_vision_embeds, vis_elems * sizeof(float),
                               cudaMemcpyHostToDevice, rt->stream));
    k_f32_to_f16<<<((int)vis_elems + 255) / 256, 256, 0, rt->stream>>>(
        d_vis_f32, rt->kv.d_mm_embeds_h, (int)vis_elems, (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0);
    CUDA_CHECK(cudaFree(d_vis_f32));

    int32_t *h_slots = (int32_t*)malloc((size_t)B * (size_t)prompt_len * sizeof(int32_t));
    int32_t *chunk_buf = (int32_t*)malloc(chunk_slots * sizeof(int32_t));
    if (!h_slots || !chunk_buf) {
        free(h_slots); free(chunk_buf);
        return 0;
    }
    for (int b = 0; b < B; b++) {
        int cur_vis = 0;
        for (int p = 0; p < prompt_len; p++) {
            size_t idx = (size_t)b * (size_t)prompt_len + (size_t)p;
            if (h_tokens[idx] == image_token_id && cur_vis < num_vision_tokens) {
                h_slots[idx] = cur_vis++;
            } else {
                h_slots[idx] = -1;
            }
        }
    }

    int last_clen = 1;
    rt->kv.prefill_active = 1;
    rt->kv.mm_active = 1;
    rt->kv.mm_num_vis = num_vision_tokens;
    for (int off = 0; off < prompt_len; off += S_cap) {
        int clen = (prompt_len - off < S_cap) ? (prompt_len - off) : S_cap;
        last_clen = clen;
        int32_t base_pos = (int32_t)rt->kv.cur_pos;
        CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_kv_pos, &base_pos, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
        if (clen < S_cap) {
            CUDA_CHECK(cudaMemsetAsync(rt->d_tokens_i32, 0, (size_t)B * (size_t)S_cap * sizeof(int32_t), rt->stream));
        }
        for (size_t k = 0; k < chunk_slots; k++) chunk_buf[k] = -1;
        for (int b = 0; b < B; b++) {
            CUDA_CHECK(cudaMemcpyAsync(
                rt->d_tokens_i32 + (size_t)b * (size_t)S_cap,
                h_tokens + (size_t)b * (size_t)prompt_len + off,
                (size_t)clen * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
            memcpy(chunk_buf + (size_t)b * (size_t)S_cap,
                   h_slots + (size_t)b * (size_t)prompt_len + off,
                   (size_t)clen * sizeof(int32_t));
            if (rt->kv.d_token_history) {
                CUDA_CHECK(cudaMemcpyAsync(
                    rt->kv.d_token_history + (size_t)b * (size_t)rt->kv.max_seq_len + base_pos,
                    h_tokens + (size_t)b * (size_t)prompt_len + off,
                    (size_t)clen * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_mm_slot_map, chunk_buf,
                                   chunk_slots * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
        rt->kv.prefill_chunk_len = clen;
        tkm_gpu_execute_forward_pass(rt, 1, B);
        rt->kv.cur_pos += clen;
    }
    rt->kv.mm_active = 0;
    rt->kv.prefill_active = 0;
    free(h_slots);
    free(chunk_buf);
    return last_clen;
}

size_t tkm_runtime_prefill_multimodal(TkmRuntime *rt, const int32_t *h_tokens, int prompt_len,
                                      int32_t image_token_id, const float *h_vision_embeds,
                                      int num_vision_tokens, float *h_last_logits, size_t output_capacity) {
    if (!h_vision_embeds || num_vision_tokens <= 0) {
        return tkm_runtime_prefill_tokens(rt, h_tokens, prompt_len, h_last_logits, output_capacity);
    }
    if (!rt || !rt->kv.enabled || !h_tokens || !h_last_logits || prompt_len <= 0) return 0;
    if (rt->kv.cur_pos + prompt_len > rt->kv.max_seq_len) return 0;
    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;
    int S_cap = g->nodes[0].H * g->nodes[0].W;
    int C_out = g->nodes[rt->kv.logits_nid].C;
    size_t out_elems = (size_t)B * (size_t)C_out;
    if (output_capacity < out_elems) return 0;

    int last_clen = prefill_multimodal_core(rt, h_tokens, prompt_len, image_token_id,
                                            h_vision_embeds, num_vision_tokens);
    if (last_clen <= 0) return 0;

    int32_t final_pos = (int32_t)rt->kv.cur_pos;
    CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_kv_pos, &final_pos, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    int ext_seq = (g->nodes[rt->kv.logits_nid].chunk_rows > 0) ? 1 : S_cap;
    int ext_tok = (g->nodes[rt->kv.logits_nid].chunk_rows > 0) ? 0 : (last_clen - 1);
    int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
    k_extract_last_token_f32<<<((int)out_elems + 255) / 256, 256, 0, rt->stream>>>(
        (const __half*)(rt->d_arena + g->nodes[rt->kv.logits_nid].out_offset),
        rt->kv.d_decode_logits_f32, B, ext_seq, ext_tok, C_out, is_bf16);
    CUDA_CHECK(cudaMemcpyAsync(h_last_logits, rt->kv.d_decode_logits_f32,
                               out_elems * sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return out_elems;
}

int tkm_runtime_prefill_multimodal_sample(TkmRuntime *rt, const int32_t *h_tokens, int prompt_len,
                                          int32_t image_token_id, const float *h_vision_embeds,
                                          int num_vision_tokens, int32_t *h_next_tokens) {
    if (!h_vision_embeds || num_vision_tokens <= 0) {
        return tkm_runtime_prefill_sample_tokens(rt, h_tokens, prompt_len, h_next_tokens);
    }
    if (!rt || !rt->kv.enabled || !h_tokens || !h_next_tokens || prompt_len <= 0) return 0;
    if (rt->kv.cur_pos + prompt_len > rt->kv.max_seq_len) return 0;
    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;
    int S_cap = g->nodes[0].H * g->nodes[0].W;
    int C_out = g->nodes[rt->kv.logits_nid].C;
    size_t out_elems = (size_t)B * (size_t)C_out;

    int last_clen = prefill_multimodal_core(rt, h_tokens, prompt_len, image_token_id,
                                            h_vision_embeds, num_vision_tokens);
    if (last_clen <= 0) return 0;

    int32_t final_pos = (int32_t)rt->kv.cur_pos;
    CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_kv_pos, &final_pos, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    int ext_seq = (g->nodes[rt->kv.logits_nid].chunk_rows > 0) ? 1 : S_cap;
    int ext_tok = (g->nodes[rt->kv.logits_nid].chunk_rows > 0) ? 0 : (last_clen - 1);
    int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
    k_extract_last_token_f32<<<((int)out_elems + 255) / 256, 256, 0, rt->stream>>>(
        (const __half*)(rt->d_arena + g->nodes[rt->kv.logits_nid].out_offset),
        rt->kv.d_decode_logits_f32, B, ext_seq, ext_tok, C_out, is_bf16);
    k_sample_logits_f32<<<B, 256, 0, rt->stream>>>(
        rt->kv.d_decode_logits_f32, rt->kv.d_sample_ws_f32,
        rt->kv.d_sample_cfg, rt->kv.d_sample_rng,
        rt->kv.d_token_history, rt->kv.d_kv_pos,
        rt->kv.d_vocab_bitmask, rt->kv.d_vocab_mask_active,
        rt->kv.d_sampled_tok_i32, B, C_out, rt->kv.max_seq_len);
    CUDA_CHECK(cudaMemcpyAsync(h_next_tokens, rt->kv.d_sampled_tok_i32,
                               (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

TkmDpoCfg tkm_dpo_cfg_default(void) {
    TkmDpoCfg c;
    c.beta            = 0.1f;
    c.simpo_gamma     = 0.0f;
    c.reference_free  = 0;
    c.label_smoothing = 0.0f;
    return c;
}

TkmGrpoCfg tkm_grpo_cfg_default(void) {
    TkmGrpoCfg c;
    c.group_size      = 4;
    c.max_new_tokens  = 64;
    c.clip_eps        = 0.2f;
    c.kl_beta         = 0.04f;
    c.ppo_epochs      = 1;
    c.eos_token_id    = -1;
    c.rollout_sample  = tkm_sample_cfg_default();
    c.rollout_sample.temperature = 0.8f;
    return c;
}

static int find_lm_head_and_loss(const TkmGraph *g, int *out_logits_nid, int *out_loss_nid) {
    if (!g) return 0;
    int last_id = g->num_nodes - 1;
    while (last_id > 0 && g->nodes[last_id].dead) last_id--;
    if (last_id <= 0) return 0;
    const TkmNode *ln = &g->nodes[last_id];
    if (ln->op == OP_SOFTMAX_CE || ln->op == OP_SOFTMAX_FOCAL || ln->op == OP_SOFTMAX_MSE) {
        if (out_loss_nid) *out_loss_nid = last_id;
        if (out_logits_nid) *out_logits_nid = ln->in0;
        return (ln->in0 > 0) ? 1 : 0;
    }
    if (out_loss_nid) *out_loss_nid = -1;
    if (out_logits_nid) *out_logits_nid = last_id;
    return 1;
}

static int ensure_tok_align_scratch(TkmRuntime *rt, size_t rows) {
    if (!rt || rows == 0) return 0;
    if (rows > rt->tok_align_cap) {
        if (rt->d_tok_weights_f32)  cudaFree(rt->d_tok_weights_f32);
        if (rt->d_tok_logprobs_f32) cudaFree(rt->d_tok_logprobs_f32);
        rt->tok_align_cap = rows;
        CUDA_CHECK(cudaMalloc(&rt->d_tok_weights_f32,  rows * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&rt->d_tok_logprobs_f32, rows * sizeof(float)));
    }
    return 1;
}

int tkm_runtime_eval_logprobs_tokens(
    TkmRuntime    *rt,
    const int32_t *h_tokens,
    const int32_t *h_labels,
    float         *out_seq_logprobs,
    int           *out_valid_counts,
    float         *out_token_logprobs) {
    if (!rt || !h_tokens || !h_labels) return 0;
    const TkmGraph *g = &rt->graph;
    int logits_nid = -1, loss_nid = -1;
    if (!find_lm_head_and_loss(g, &logits_nid, &loss_nid)) return 0;
    const TkmNode *hn = &g->nodes[logits_nid];
    int B = g->batch_size;
    int Seq = g->nodes[0].H * g->nodes[0].W;
    int rows = B * Seq;
    int vocab = hn->C;
    if (B <= 0 || Seq <= 0 || vocab <= 0 || !ensure_tok_align_scratch(rt, (size_t)rows)) return 0;

    CUDA_CHECK(cudaMemcpyAsync(rt->d_tokens_i32, h_tokens, (size_t)rows * sizeof(int32_t),
                               cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaMemcpyAsync(rt->d_labels_i32, h_labels, (size_t)rows * sizeof(int32_t),
                               cudaMemcpyHostToDevice, rt->stream));
    tkm_gpu_execute_forward_pass_upto(rt, 1, B, logits_nid);

    int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
    if (hn->chunk_rows > 0) {
        int chunk = hn->chunk_rows;
        int K_in = g->nodes[hn->in0].C;
        const __half *head_in = (const __half*)(rt->d_arena + g->nodes[hn->in0].out_offset);
        __half *logits_buf = (__half*)(rt->d_arena + hn->out_offset);
        for (int r0 = 0; r0 < rows; r0 += chunk) {
            int cur = (rows - r0 < chunk) ? (rows - r0) : chunk;
            tkm_gpu_exec_fc_or_quant_lora_fwd(rt, logits_nid, hn, cur, head_in + (size_t)r0 * (size_t)K_in, logits_buf);
            k_token_logprob_and_weighted_grad_h<<<(cur + 7) / 8, 256, 0, rt->stream>>>(
                logits_buf, rt->d_labels_i32 + r0, NULL, NULL,
                rt->d_tok_logprobs_f32 + r0, NULL, NULL, cur, vocab, is_bf16);
        }
    } else {
        const __half *logits_buf = (const __half*)(rt->d_arena + hn->out_offset);
        k_token_logprob_and_weighted_grad_h<<<(rows + 7) / 8, 256, 0, rt->stream>>>(
            logits_buf, rt->d_labels_i32, NULL, NULL,
            rt->d_tok_logprobs_f32, NULL, NULL, rows, vocab, is_bf16);
    }

    float *h_lp = (float*)malloc((size_t)rows * sizeof(float));
    if (!h_lp) return 0;
    CUDA_CHECK(cudaMemcpyAsync(h_lp, rt->d_tok_logprobs_f32, (size_t)rows * sizeof(float),
                               cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));

    if (out_token_logprobs) memcpy(out_token_logprobs, h_lp, (size_t)rows * sizeof(float));
    for (int b = 0; b < B; b++) {
        double sum_lp = 0.0;
        int cnt = 0;
        for (int s = 0; s < Seq; s++) {
            int idx = b * Seq + s;
            int lbl = h_labels[idx];
            if (lbl >= 0 && lbl < vocab) {
                sum_lp += (double)h_lp[idx];
                cnt++;
            }
        }
        if (out_seq_logprobs) out_seq_logprobs[b] = (float)sum_lp;
        if (out_valid_counts) out_valid_counts[b] = cnt;
    }
    free(h_lp);
    return 1;
}

int tkm_runtime_backward_weighted_tokens(
    TkmRuntime    *rt,
    const int32_t *h_tokens,
    const int32_t *h_labels,
    const float   *h_token_weights,
    int            zero_grads_first,
    int            apply_optimizer,
    float          lr) {
    if (!rt || !rt->training_enabled || !h_tokens || !h_labels || !h_token_weights) return 0;
    const TkmGraph *g = &rt->graph;
    int logits_nid = -1, loss_nid = -1;
    if (!find_lm_head_and_loss(g, &logits_nid, &loss_nid)) return 0;
    const TkmNode *hn = &g->nodes[logits_nid];
    int B = g->batch_size;
    int Seq = g->nodes[0].H * g->nodes[0].W;
    int rows = B * Seq;
    int vocab = hn->C;
    if (B <= 0 || Seq <= 0 || vocab <= 0 || !ensure_tok_align_scratch(rt, (size_t)rows)) return 0;

    if (zero_grads_first) {
        CUDA_CHECK(cudaMemsetAsync(rt->d_loss_buf, 0, sizeof(float), rt->stream));
        for (int t = 0; t < rt->h_sgd.count; t++) {
            if (rt->h_sgd.grad[t]) {
                CUDA_CHECK(cudaMemsetAsync((void*)rt->h_sgd.grad[t], 0,
                                           (size_t)rt->h_sgd.size[t] * sizeof(float), rt->stream));
            }
        }
    }
    if (rt->d_grad_arena && g->grad_arena_bytes > 0) {
        CUDA_CHECK(cudaMemsetAsync(rt->d_grad_arena, 0, g->grad_arena_bytes, rt->stream));
    }

    CUDA_CHECK(cudaMemcpyAsync(rt->d_tokens_i32, h_tokens, (size_t)rows * sizeof(int32_t),
                               cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaMemcpyAsync(rt->d_labels_i32, h_labels, (size_t)rows * sizeof(int32_t),
                               cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaMemcpyAsync(rt->d_tok_weights_f32, h_token_weights, (size_t)rows * sizeof(float),
                               cudaMemcpyHostToDevice, rt->stream));

    tkm_gpu_execute_forward_pass_upto(rt, 0, B, logits_nid);

    const float *d_ls = rt->d_opt_state ? &rt->d_opt_state->loss_scale : NULL;
    __half *dlogits_buf = rt->d_grad_arena ? (__half*)(rt->d_grad_arena + hn->grad_offset) : NULL;
    if (!dlogits_buf) return 0;

    int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
    if (hn->chunk_rows > 0) {
        int chunk = hn->chunk_rows;
        int K_in = g->nodes[hn->in0].C;
        const __half *head_in = (const __half*)(rt->d_arena + g->nodes[hn->in0].out_offset);
        __half *head_din = (__half*)(rt->d_grad_arena + g->nodes[hn->in0].grad_offset);
        __half *logits_buf = (__half*)(rt->d_arena + hn->out_offset);
        for (int r0 = 0; r0 < rows; r0 += chunk) {
            int cur = (rows - r0 < chunk) ? (rows - r0) : chunk;
            tkm_gpu_exec_fc_or_quant_lora_fwd(rt, logits_nid, hn, cur, head_in + (size_t)r0 * (size_t)K_in, logits_buf);
            k_token_logprob_and_weighted_grad_h<<<(cur + 7) / 8, 256, 0, rt->stream>>>(
                logits_buf, rt->d_labels_i32 + r0, rt->d_tok_weights_f32 + r0, d_ls,
                rt->d_tok_logprobs_f32 + r0, dlogits_buf, rt->d_loss_buf, cur, vocab, is_bf16);
            tkm_gpu_exec_fc_or_quant_lora_bwd(rt, logits_nid, hn, cur,
                head_in + (size_t)r0 * (size_t)K_in, dlogits_buf,
                head_din + (size_t)r0 * (size_t)K_in, (!zero_grads_first || r0 > 0) ? 1 : 0);
        }
    } else {
        const __half *logits_buf = (const __half*)(rt->d_arena + hn->out_offset);
        k_token_logprob_and_weighted_grad_h<<<(rows + 7) / 8, 256, 0, rt->stream>>>(
            logits_buf, rt->d_labels_i32, rt->d_tok_weights_f32, d_ls,
            rt->d_tok_logprobs_f32, dlogits_buf, rt->d_loss_buf, rows, vocab, is_bf16);
    }

    tkm_gpu_execute_backward_pass_ex(rt, logits_nid, zero_grads_first ? 0 : 1);

    if (apply_optimizer) {
        tkm_gpu_stage_step_lr(rt, lr);
        k_opt_begin_step<<<1, 1, 0, rt->stream>>>(rt->d_opt_state);
        tkm_gpu_run_optimizer_or_advance_rng(rt, 1, 1, 1);
    }
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

float tkm_runtime_step_dpo_tokens(
    TkmRuntime      *rt,
    const int32_t   *h_chosen_tokens,
    const int32_t   *h_chosen_labels,
    const int32_t   *h_rejected_tokens,
    const int32_t   *h_rejected_labels,
    const TkmDpoCfg *cfg_in,
    float            lr,
    float           *out_reward_margin) {
    if (out_reward_margin) *out_reward_margin = 0.0f;
    if (!rt || !rt->training_enabled || !h_chosen_tokens || !h_chosen_labels ||
        !h_rejected_tokens || !h_rejected_labels) return 0.0f;
    TkmDpoCfg cfg = cfg_in ? *cfg_in : tkm_dpo_cfg_default();
    const TkmGraph *g = &rt->graph;
    int logits_nid = -1, loss_nid = -1;
    if (!find_lm_head_and_loss(g, &logits_nid, &loss_nid)) return 0.0f;
    int vocab = g->nodes[logits_nid].C;
    int B = g->batch_size;
    int Seq = g->nodes[0].H * g->nodes[0].W;
    int rows = B * Seq;

    float *pi_c  = (float*)calloc((size_t)B, sizeof(float));
    float *pi_r  = (float*)calloc((size_t)B, sizeof(float));
    float *ref_c = (float*)calloc((size_t)B, sizeof(float));
    float *ref_r = (float*)calloc((size_t)B, sizeof(float));
    int   *cnt_c = (int*)calloc((size_t)B, sizeof(int));
    int   *cnt_r = (int*)calloc((size_t)B, sizeof(int));
    float *w_c   = (float*)calloc((size_t)rows, sizeof(float));
    float *w_r   = (float*)calloc((size_t)rows, sizeof(float));
    if (!pi_c || !pi_r || !ref_c || !ref_r || !cnt_c || !cnt_r || !w_c || !w_r) {
        free(pi_c); free(pi_r); free(ref_c); free(ref_r); free(cnt_c); free(cnt_r); free(w_c); free(w_r);
        return 0.0f;
    }

    if (!cfg.reference_free) {
        tkm_runtime_set_lora_scale(rt, 0.0f);
        tkm_runtime_eval_logprobs_tokens(rt, h_chosen_tokens,   h_chosen_labels,   ref_c, NULL, NULL);
        tkm_runtime_eval_logprobs_tokens(rt, h_rejected_tokens, h_rejected_labels, ref_r, NULL, NULL);
        tkm_runtime_set_lora_scale(rt, 1.0f);
    }

    tkm_runtime_eval_logprobs_tokens(rt, h_chosen_tokens,   h_chosen_labels,   pi_c, cnt_c, NULL);
    tkm_runtime_eval_logprobs_tokens(rt, h_rejected_tokens, h_rejected_labels, pi_r, cnt_r, NULL);

    double total_loss = 0.0, total_margin = 0.0;
    float lsmooth = cfg.label_smoothing;
    if (lsmooth < 0.0f) lsmooth = 0.0f;
    if (lsmooth > 0.499f) lsmooth = 0.499f;

    for (int b = 0; b < B; b++) {
        float wc = 0.0f, wr = 0.0f;
        if (cfg.reference_free) {
            float nc = (float)(cnt_c[b] > 0 ? cnt_c[b] : 1);
            float nr = (float)(cnt_r[b] > 0 ? cnt_r[b] : 1);
            float r_c = cfg.beta * (pi_c[b] / nc);
            float r_r = cfg.beta * (pi_r[b] / nr);
            float u = (r_c - r_r) - cfg.simpo_gamma;
            float pos_l = (u >= 0.0f) ? log1pf(expf(-u)) : (-u + log1pf(expf(u)));
            float sig_neg = 1.0f / (1.0f + expf(u));
            total_loss   += (double)pos_l / (double)B;
            total_margin += (double)(r_c - r_r) / (double)B;
            wc = (cfg.beta * sig_neg) / ((float)B * nc);
            wr = -(cfg.beta * sig_neg) / ((float)B * nr);
        } else {
            float dc = pi_c[b] - ref_c[b];
            float dr = pi_r[b] - ref_r[b];
            float u = cfg.beta * (dc - dr);
            float pos_l = (u >= 0.0f) ? log1pf(expf(-u)) : (-u + log1pf(expf(u)));
            float neg_l = (u >= 0.0f) ? (u + log1pf(expf(-u))) : log1pf(expf(u));
            float sig_neg = 1.0f / (1.0f + expf(u));
            float sig_pos = 1.0f / (1.0f + expf(-u));
            float loss_b = (1.0f - lsmooth) * pos_l + lsmooth * neg_l;
            float g_u = -((1.0f - lsmooth) * sig_neg) + (lsmooth * sig_pos);
            total_loss   += (double)loss_b / (double)B;
            total_margin += (double)u / (double)B;
            wc = (-g_u * cfg.beta) / (float)B;
            wr = ( g_u * cfg.beta) / (float)B;
        }
        for (int s = 0; s < Seq; s++) {
            int idx = b * Seq + s;
            if (h_chosen_labels[idx]   >= 0 && h_chosen_labels[idx]   < vocab) w_c[idx] = wc;
            if (h_rejected_labels[idx] >= 0 && h_rejected_labels[idx] < vocab) w_r[idx] = wr;
        }
    }

    tkm_runtime_backward_weighted_tokens(rt, h_chosen_tokens,   h_chosen_labels,   w_c, 1, 0, lr);
    tkm_runtime_backward_weighted_tokens(rt, h_rejected_tokens, h_rejected_labels, w_r, 0, 1, lr);

    if (out_reward_margin) *out_reward_margin = (float)total_margin;
    free(pi_c); free(pi_r); free(ref_c); free(ref_r); free(cnt_c); free(cnt_r); free(w_c); free(w_r);
    return (float)total_loss;
}

float tkm_runtime_step_grpo_tokens(
    TkmRuntime       *rt,
    const int32_t    *h_prompt_tokens,
    int               prompt_len,
    const TkmGrpoCfg *cfg_in,
    TkmRewardFn       reward_fn,
    void             *reward_ctx,
    float             lr,
    float            *out_mean_reward) {
    if (out_mean_reward) *out_mean_reward = 0.0f;
    if (!rt || !rt->training_enabled || !h_prompt_tokens || prompt_len <= 0 || !reward_fn) return 0.0f;
    const TkmGraph *g = &rt->graph;
    if (g->batch_size != 1) {
        fprintf(stderr, "[TKM GRPO Error] tkm_runtime_step_grpo_tokens requires batch_size == 1 (got %d).\n", g->batch_size);
        return 0.0f;
    }
    int Seq = g->nodes[0].H * g->nodes[0].W;
    if (prompt_len >= Seq) return 0.0f;

    TkmGrpoCfg cfg = cfg_in ? *cfg_in : tkm_grpo_cfg_default();
    int G = cfg.group_size;
    if (G < 1) G = 1;
    if (G > 16) G = 16;
    int max_new = cfg.max_new_tokens;
    int max_cap = Seq - prompt_len + 1;
    if (max_new <= 0 || max_new > max_cap) max_new = max_cap;
    int epochs = (cfg.ppo_epochs > 0) ? cfg.ppo_epochs : 1;

    if (!rt->kv.enabled) {
        if (!tkm_runtime_enable_kv_cache_ex(rt, Seq + 4, g->default_kv_quant)) return 0.0f;
    } else if (rt->kv.max_seq_len < Seq + 1) {
        fprintf(stderr, "[TKM GRPO Error] KV-Cache max_seq_len (%d) < Seq+1 (%d).\n", rt->kv.max_seq_len, Seq + 1);
        return 0.0f;
    }

    TkmSampleCfg saved_scfg = rt->kv.h_sample_cfg;
    uint64_t step_id = ++rt->grpo_step_ctr;

    int32_t *roll_tok  = (int32_t*)calloc((size_t)G * (size_t)Seq, sizeof(int32_t));
    int32_t *roll_lbl  = (int32_t*)malloc((size_t)G * (size_t)Seq * sizeof(int32_t));
    float   *old_lp    = (float*)calloc((size_t)G * (size_t)Seq, sizeof(float));
    float   *ref_lp    = (float*)calloc((size_t)G * (size_t)Seq, sizeof(float));
    float   *cur_lp    = (float*)calloc((size_t)G * (size_t)Seq, sizeof(float));
    float   *w_buf     = (float*)calloc((size_t)Seq, sizeof(float));
    int     *comp_lens = (int*)calloc((size_t)G, sizeof(int));
    float    rewards[16];
    float    adv[16];
    if (!roll_tok || !roll_lbl || !old_lp || !ref_lp || !cur_lp || !w_buf || !comp_lens) {
        free(roll_tok); free(roll_lbl); free(old_lp); free(ref_lp); free(cur_lp); free(w_buf); free(comp_lens);
        return 0.0f;
    }
    for (size_t i = 0; i < (size_t)G * (size_t)Seq; i++) roll_lbl[i] = -1;

    int32_t *comp_tmp = (int32_t*)malloc((size_t)max_new * sizeof(int32_t));
    for (int r = 0; r < G; r++) {
        TkmSampleCfg rcfg = cfg.rollout_sample;
        rcfg.seed = cfg.rollout_sample.seed + step_id * 131ULL + (uint64_t)r * 0x9E3779B97F4A7C15ULL;
        tkm_runtime_set_sample_cfg(rt, &rcfg);
        tkm_runtime_reset_kv_cache(rt);

        int clen = 0;
        int32_t nxt = 0;
        if (tkm_runtime_prefill_sample_tokens(rt, h_prompt_tokens, prompt_len, &nxt)) {
            comp_tmp[clen++] = nxt;
            while (clen < max_new && !(cfg.eos_token_id >= 0 && nxt == cfg.eos_token_id)) {
                int32_t prev = nxt;
                if (!tkm_runtime_decode_sample_token(rt, &prev, &nxt)) break;
                comp_tmp[clen++] = nxt;
            }
        }
        if (clen == 0) comp_tmp[clen++] = 0;
        comp_lens[r] = clen;

        int32_t *rtok = roll_tok + (size_t)r * (size_t)Seq;
        int32_t *rlbl = roll_lbl + (size_t)r * (size_t)Seq;
        memcpy(rtok, h_prompt_tokens, (size_t)prompt_len * sizeof(int32_t));
        for (int k = 0; k < clen; k++) {
            if (k + 1 < clen && prompt_len + k < Seq) {
                rtok[prompt_len + k] = comp_tmp[k];
            }
            if (prompt_len - 1 + k < Seq) {
                rlbl[prompt_len - 1 + k] = comp_tmp[k];
            }
        }
        rewards[r] = reward_fn(reward_ctx, h_prompt_tokens, prompt_len, comp_tmp, clen, r);
    }
    free(comp_tmp);

    double mean_r = 0.0;
    for (int r = 0; r < G; r++) mean_r += (double)rewards[r];
    mean_r /= (double)G;
    double var_r = 0.0;
    for (int r = 0; r < G; r++) {
        double d = (double)rewards[r] - mean_r;
        var_r += d * d;
    }
    double std_r = sqrt(var_r / (double)G);
    for (int r = 0; r < G; r++) {
        adv[r] = (std_r > 1e-6) ? (float)(((double)rewards[r] - mean_r) / (std_r + 1e-5)) : 0.0f;
    }
    if (out_mean_reward) *out_mean_reward = (float)mean_r;

    for (int r = 0; r < G; r++) {
        tkm_runtime_eval_logprobs_tokens(rt, roll_tok + (size_t)r * (size_t)Seq,
                                         roll_lbl + (size_t)r * (size_t)Seq,
                                         NULL, NULL, old_lp + (size_t)r * (size_t)Seq);
    }
    if (cfg.kl_beta > 0.0f) {
        tkm_runtime_set_lora_scale(rt, 0.0f);
        for (int r = 0; r < G; r++) {
            tkm_runtime_eval_logprobs_tokens(rt, roll_tok + (size_t)r * (size_t)Seq,
                                             roll_lbl + (size_t)r * (size_t)Seq,
                                             NULL, NULL, ref_lp + (size_t)r * (size_t)Seq);
        }
        tkm_runtime_set_lora_scale(rt, 1.0f);
    }

    double last_obj = 0.0;
    for (int ep = 0; ep < epochs; ep++) {
        double ep_obj = 0.0;
        for (int r = 0; r < G; r++) {
            const int32_t *rtok = roll_tok + (size_t)r * (size_t)Seq;
            const int32_t *rlbl = roll_lbl + (size_t)r * (size_t)Seq;
            const float   *olp  = old_lp   + (size_t)r * (size_t)Seq;
            const float   *rlp  = ref_lp   + (size_t)r * (size_t)Seq;
            float         *clp  = (ep == 0) ? (old_lp + (size_t)r * (size_t)Seq)
                                            : (cur_lp + (size_t)r * (size_t)Seq);
            if (ep > 0) {
                tkm_runtime_eval_logprobs_tokens(rt, rtok, rlbl, NULL, NULL, clp);
            }
            float clen_f = (float)(comp_lens[r] > 0 ? comp_lens[r] : 1);
            memset(w_buf, 0, (size_t)Seq * sizeof(float));
            for (int t = 0; t < Seq; t++) {
                if (rlbl[t] < 0) continue;
                float d_lp = clp[t] - olp[t];
                if (d_lp > 10.0f) d_lp = 10.0f;
                if (d_lp < -10.0f) d_lp = -10.0f;
                float rho = expf(d_lp);
                float rho_c = rho;
                if (rho_c > 1.0f + cfg.clip_eps) rho_c = 1.0f + cfg.clip_eps;
                if (rho_c < 1.0f - cfg.clip_eps) rho_c = 1.0f - cfg.clip_eps;
                float s1 = rho * adv[r], s2 = rho_c * adv[r];
                float surr = (s1 < s2) ? s1 : s2;
                int unclipped = (adv[r] >= 0.0f) ? (rho <= 1.0f + cfg.clip_eps) : (rho >= 1.0f - cfg.clip_eps);
                float pg_term = unclipped ? (rho * adv[r]) : 0.0f;
                float kl_val = 0.0f, kl_grad = 0.0f;
                if (cfg.kl_beta > 0.0f) {
                    float diff = rlp[t] - clp[t];
                    if (diff > 10.0f) diff = 10.0f;
                    if (diff < -10.0f) diff = -10.0f;
                    float r_kl = expf(diff);
                    kl_val  = cfg.kl_beta * (r_kl - diff - 1.0f);
                    kl_grad = cfg.kl_beta * (1.0f - r_kl);
                }
                ep_obj += (double)((-surr + kl_val) / (clen_f * (float)G));
                w_buf[t] = (pg_term - kl_grad) / (clen_f * (float)G);
            }
            tkm_runtime_backward_weighted_tokens(rt, rtok, rlbl, w_buf, (r == 0) ? 1 : 0, (r == G - 1) ? 1 : 0, lr);
        }
        last_obj = ep_obj;
    }

    tkm_runtime_set_sample_cfg(rt, &saved_scfg);
    tkm_runtime_reset_kv_cache(rt);
    free(roll_tok); free(roll_lbl); free(old_lp); free(ref_lp); free(cur_lp); free(w_buf); free(comp_lens);
    return (float)last_obj;
}

extern "C" int tkm_audit_inspect_kv_decode_graph(TkmRuntime *rt, int *out_num_nodes) {
    if (out_num_nodes) *out_num_nodes = 0;
    if (!rt || !rt->kv.enabled || !rt->kv.decode_captured || !rt->kv.decode_cgraph) return 1;
    size_t n = 0;
    CUDA_CHECK(cudaGraphGetNodes(rt->kv.decode_cgraph, NULL, &n));
    if (out_num_nodes) *out_num_nodes = (int)n;
    return (n > 0) ? 0 : 1;
}

extern "C" int tkm_audit_inspect_kv_spec_graph(TkmRuntime *rt, int *out_num_nodes) {
    if (out_num_nodes) *out_num_nodes = 0;
    if (!rt || !rt->kv.enabled || !rt->kv.spec_captured || !rt->kv.spec_cgraph) return 1;
    size_t n = 0;
    CUDA_CHECK(cudaGraphGetNodes(rt->kv.spec_cgraph, NULL, &n));
    if (out_num_nodes) *out_num_nodes = (int)n;
    return (n > 0) ? 0 : 1;
}

static int compare_subgraph_against_core_abi(const TkmGraph *sub_g, const TkmGraph *ref_g,
                                             int logits_nid, const char *label,
                                             char *err_buf, size_t err_cap) {
    if (sub_g->num_groups != ref_g->num_groups) {
        if (err_buf && err_cap > 0)
            snprintf(err_buf, err_cap, "%s num_groups mismatch (%d vs %d)",
                     label, sub_g->num_groups, ref_g->num_groups);
        return 0;
    }
    for (int gid = 0; gid < sub_g->num_groups; gid++) {
        const PlasmaGroup *a = &sub_g->groups[gid];
        const PlasmaGroup *b = &ref_g->groups[gid];
        if (a->out_node_id != b->out_node_id || a->anchor_id != b->anchor_id ||
            a->out_node_id < 0 || a->out_node_id >= sub_g->num_nodes ||
            a->out_node_id >= ref_g->num_nodes ||
            sub_g->nodes[a->out_node_id].dead != ref_g->nodes[b->out_node_id].dead) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "%s gid=%d invalid binding", label, gid);
            return 0;
        }
        if (a->out_node_id > logits_nid || sub_g->nodes[a->out_node_id].dead) continue;
        if (a->fwd_sig.grid_x != b->fwd_sig.grid_x ||
            a->fwd_sig.block_x != b->fwd_sig.block_x ||
            a->bwd_sig.grid_x != b->bwd_sig.grid_x ||
            a->bwd_sig.block_x != b->bwd_sig.block_x ||
            a->is_vec4_pointwise != b->is_vec4_pointwise ||
            a->dup_of_group != b->dup_of_group ||
            strcmp(a->fwd_sig.func_name, b->fwd_sig.func_name) != 0 ||
            strcmp(a->bwd_sig.func_name, b->bwd_sig.func_name) != 0 ||
            a->fwd_sig.num_args != b->fwd_sig.num_args ||
            a->bwd_sig.num_args != b->bwd_sig.num_args) {
            if (err_buf && err_cap > 0) {
                snprintf(err_buf, err_cap,
                         "%s gid=%d (C=%d) ABI mismatch: sub fwd=(%d,%d,args=%d) bwd=(%d,%d) vec4=%d vs core fwd=(%d,%d,args=%d) bwd=(%d,%d) vec4=%d",
                         label, gid, a->C,
                         a->fwd_sig.grid_x, a->fwd_sig.block_x, a->fwd_sig.num_args,
                         a->bwd_sig.grid_x, a->bwd_sig.block_x, a->is_vec4_pointwise,
                         b->fwd_sig.grid_x, b->fwd_sig.block_x, b->fwd_sig.num_args,
                         b->bwd_sig.grid_x, b->bwd_sig.block_x, b->is_vec4_pointwise);
            }
            return 0;
        }
        for (int back = 0; back <= 1; ++back) {
            const TkmKernelSig *x = back ? &a->bwd_sig : &a->fwd_sig;
            const TkmKernelSig *y = back ? &b->bwd_sig : &b->fwd_sig;
            if (x->num_args <= 0 || x->num_args > TKM_MAX_KARGS) return 0;
            for (int k = 0; k < x->num_args; k++) {
                const TkmKernelArg *lhs = &x->args[k], *rhs = &y->args[k];
                if (lhs->kind == rhs->kind && lhs->node_id == rhs->node_id &&
                    !strcmp(lhs->c_type, rhs->c_type) && !strcmp(lhs->c_name, rhs->c_name)) continue;
                if (err_buf && err_cap > 0)
                    snprintf(err_buf, err_cap, "%s gid=%d %s arg[%d] mismatch", label, gid, back ? "bwd" : "fwd", k);
                return 0;
            }
        }
    }
    return 1;
}

extern "C" int tkm_audit_verify_kv_subgraph_abi_parity(const TkmGraph *base_g, int logits_nid,
                                                       int batch_sz, int seq_len,
                                                       char *err_buf, size_t err_cap) {
    if (!base_g || batch_sz <= 0 || seq_len <= 0) return 0;
    if (logits_nid < 0 || logits_nid >= base_g->num_nodes) logits_nid = base_g->num_nodes - 1;

    TkmGraph ref_g;
    memset(&ref_g, 0, sizeof(ref_g));
    if (!tkm_graph_clone(&ref_g, base_g)) return 0;
    ref_g.batch_size = batch_sz;
    for (int i = logits_nid + 1; i < ref_g.num_nodes; i++) ref_g.nodes[i].dead = 1;
    for (int i = 0; i < ref_g.num_nodes; i++) { ref_g.nodes[i].H = 1; ref_g.nodes[i].W = seq_len; }
    for (int gid = 0; gid < ref_g.num_groups; gid++) {
        ref_g.groups[gid].H = 1;
        ref_g.groups[gid].W = seq_len;
    }
    tkm_rebuild_all_group_abis(&ref_g);
    tkm_plan_memory_ex(&ref_g, 0);

    int ok = 1;
    if (batch_sz == base_g->batch_size) {
        TkmGraph kv_sub;
        memset(&kv_sub, 0, sizeof(kv_sub));
        init_sub_graph_for_seq(base_g, &kv_sub, logits_nid, seq_len);
        ok = compare_subgraph_against_core_abi(&kv_sub, &ref_g, logits_nid, "kv_infer", err_buf, err_cap);
        tkm_graph_free(&kv_sub);
    }
    if (ok) {
        TkmGraph paged_sub;
        memset(&paged_sub, 0, sizeof(paged_sub));
        tkm_build_paged_sub_graph_for_audit(base_g, &paged_sub, logits_nid, batch_sz, seq_len);
        ok = compare_subgraph_against_core_abi(&paged_sub, &ref_g, logits_nid, "paged_kv", err_buf, err_cap);
        tkm_graph_free(&paged_sub);
    }
    tkm_graph_free(&ref_g);
    return ok;
}

/* =========================================================================
   v9.0.0 Opaque Prefix KV-Cache Snapshots & Pooled Hidden-State Embeddings
   ========================================================================= */

TkmKvSnapshot *tkm_kv_snapshot_create(const TkmRuntime *rt, int max_tokens) {
    if (!rt || !rt->kv.enabled || max_tokens <= 0 || max_tokens > rt->kv.max_seq_len) return NULL;
    const TkmGraph *g = &rt->graph;
    const TkmKvCache *kv = &rt->kv;
    int B = g->batch_size;
    if (B <= 0 || kv->num_kv_layers <= 0) return NULL;

    TkmKvSnapshot *snap = (TkmKvSnapshot*)calloc(1, sizeof(TkmKvSnapshot));
    if (!snap) return NULL;
    snap->batch_size    = B;
    snap->max_tokens    = max_tokens;
    snap->saved_tokens  = 0;
    snap->num_kv_layers = kv->num_kv_layers;
    snap->kv_quant      = kv->kv_quant;

    for (int nid = 1; nid <= kv->logits_nid; nid++) {
        int slot = kv->node_to_kv_slot[nid];
        if (slot < 0 || slot >= kv->num_kv_layers) continue;
        snap->layer_kv_heads[slot] = g->nodes[nid].kv_heads;
        snap->layer_head_dim[slot] = g->nodes[nid].head_dim;
    }

    int alloc_fail = 0;
    snap->h_token_history = (int32_t*)calloc((size_t)B * (size_t)max_tokens, sizeof(int32_t));
    if (!snap->h_token_history) alloc_fail = 1;

    for (int l = 0; l < kv->num_kv_layers && !alloc_fail; l++) {
        int kvh = snap->layer_kv_heads[l];
        int hd  = snap->layer_head_dim[l];
        if (kvh <= 0 || hd <= 0) { alloc_fail = 1; break; }
        size_t elems = (size_t)B * (size_t)max_tokens * (size_t)kvh * (size_t)hd;
        size_t heads = (size_t)B * (size_t)max_tokens * (size_t)kvh;
        if (kv->kv_quant == TKM_KV_INT8) {
            snap->h_k_q8[l] = (int8_t*)malloc(elems * sizeof(int8_t));
            snap->h_v_q8[l] = (int8_t*)malloc(elems * sizeof(int8_t));
            snap->h_k_sc[l] = (__half*)malloc(heads * sizeof(__half));
            snap->h_v_sc[l] = (__half*)malloc(heads * sizeof(__half));
            if (!snap->h_k_q8[l] || !snap->h_v_q8[l] || !snap->h_k_sc[l] || !snap->h_v_sc[l]) alloc_fail = 1;
        } else if (kv->kv_quant == TKM_KV_INT4) {
            size_t grps = heads * (size_t)(hd / 32);
            snap->h_k_q4[l]     = (uint8_t*)malloc((elems / 2) * sizeof(uint8_t));
            snap->h_v_q4[l]     = (uint8_t*)malloc((elems / 2) * sizeof(uint8_t));
            snap->h_k_sc[l]     = (__half*)malloc(grps * sizeof(__half));
            snap->h_v_sc[l]     = (__half*)malloc(grps * sizeof(__half));
            snap->h_k_zp[l]     = (__half*)malloc(grps * sizeof(__half));
            snap->h_v_zp[l]     = (__half*)malloc(grps * sizeof(__half));
            snap->h_k_ex_val[l] = (__half2*)malloc(grps * 2 * sizeof(__half2));
            snap->h_k_ex_idx[l] = (uint8_t*)malloc(grps * sizeof(uint8_t));
            if (!snap->h_k_q4[l] || !snap->h_v_q4[l] || !snap->h_k_sc[l] || !snap->h_v_sc[l] ||
                !snap->h_k_zp[l] || !snap->h_v_zp[l] || !snap->h_k_ex_val[l] || !snap->h_k_ex_idx[l]) alloc_fail = 1;
        } else {
            snap->h_k_cache[l] = (__half*)malloc(elems * sizeof(__half));
            snap->h_v_cache[l] = (__half*)malloc(elems * sizeof(__half));
            if (!snap->h_k_cache[l] || !snap->h_v_cache[l]) alloc_fail = 1;
        }
    }
    if (alloc_fail) {
        tkm_kv_snapshot_free(snap);
        return NULL;
    }
    return snap;
}

void tkm_kv_snapshot_free(TkmKvSnapshot *snap) {
    if (!snap) return;
    free(snap->h_token_history);
    for (int l = 0; l < snap->num_kv_layers; l++) {
        free(snap->h_k_cache[l]);
        free(snap->h_v_cache[l]);
        free(snap->h_k_q8[l]);
        free(snap->h_v_q8[l]);
        free(snap->h_k_q4[l]);
        free(snap->h_v_q4[l]);
        free(snap->h_k_sc[l]);
        free(snap->h_v_sc[l]);
        free(snap->h_k_zp[l]);
        free(snap->h_v_zp[l]);
        free(snap->h_k_ex_val[l]);
        free(snap->h_k_ex_idx[l]);
    }
    free(snap);
}

int tkm_kv_snapshot_num_tokens(const TkmKvSnapshot *snap) {
    return snap ? snap->saved_tokens : 0;
}

static int kv_snapshot_transfer(TkmRuntime *rt, TkmKvSnapshot *snap, int num_tokens, int to_host) {
    if (!rt || !rt->kv.enabled || !snap) return 0;
    const TkmKvCache *kv = &rt->kv;
    int B = rt->graph.batch_size;
    if (snap->batch_size != B || snap->num_kv_layers != kv->num_kv_layers ||
        snap->kv_quant != kv->kv_quant) return 0;
    if (num_tokens < 0 || num_tokens > snap->max_tokens || num_tokens > kv->max_seq_len) return 0;
    if (!to_host && num_tokens > snap->saved_tokens) return 0;

    enum cudaMemcpyKind kind = to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
    if (num_tokens > 0) {
        for (int b = 0; b < B; b++) {
            int32_t *hp = snap->h_token_history + (size_t)b * (size_t)snap->max_tokens;
            int32_t *dp = kv->d_token_history + (size_t)b * (size_t)kv->max_seq_len;
            if (kv->d_token_history && hp) {
                CUDA_CHECK(cudaMemcpyAsync(to_host ? (void*)hp : (void*)dp,
                                           to_host ? (const void*)dp : (const void*)hp,
                                           (size_t)num_tokens * sizeof(int32_t), kind, rt->stream));
            }
            for (int l = 0; l < kv->num_kv_layers; l++) {
                size_t kvh = (size_t)snap->layer_kv_heads[l];
                size_t hd  = (size_t)snap->layer_head_dim[l];
                size_t ds  = (size_t)b * (size_t)kv->max_seq_len;
                size_t hs  = (size_t)b * (size_t)snap->max_tokens;
                if (kv->kv_quant == TKM_KV_INT8) {
                    size_t ne = (size_t)num_tokens * kvh * hd;
                    size_t nh = (size_t)num_tokens * kvh;
                    CUDA_CHECK(cudaMemcpyAsync(to_host ? (void*)(snap->h_k_q8[l] + hs * kvh * hd) : (void*)(kv->d_k_q8[l] + ds * kvh * hd),
                                               to_host ? (const void*)(kv->d_k_q8[l] + ds * kvh * hd) : (const void*)(snap->h_k_q8[l] + hs * kvh * hd),
                                               ne * sizeof(int8_t), kind, rt->stream));
                    CUDA_CHECK(cudaMemcpyAsync(to_host ? (void*)(snap->h_v_q8[l] + hs * kvh * hd) : (void*)(kv->d_v_q8[l] + ds * kvh * hd),
                                               to_host ? (const void*)(kv->d_v_q8[l] + ds * kvh * hd) : (const void*)(snap->h_v_q8[l] + hs * kvh * hd),
                                               ne * sizeof(int8_t), kind, rt->stream));
                    CUDA_CHECK(cudaMemcpyAsync(to_host ? (void*)(snap->h_k_sc[l] + hs * kvh) : (void*)(kv->d_k_sc[l] + ds * kvh),
                                               to_host ? (const void*)(kv->d_k_sc[l] + ds * kvh) : (const void*)(snap->h_k_sc[l] + hs * kvh),
                                               nh * sizeof(__half), kind, rt->stream));
                    CUDA_CHECK(cudaMemcpyAsync(to_host ? (void*)(snap->h_v_sc[l] + hs * kvh) : (void*)(kv->d_v_sc[l] + ds * kvh),
                                               to_host ? (const void*)(kv->d_v_sc[l] + ds * kvh) : (const void*)(snap->h_v_sc[l] + hs * kvh),
                                               nh * sizeof(__half), kind, rt->stream));
                } else if (kv->kv_quant == TKM_KV_INT4) {
                    size_t ng = hd / 32;
                    size_t nq = (size_t)num_tokens * kvh * (hd / 2);
                    size_t nr = (size_t)num_tokens * kvh * ng;
                    CUDA_CHECK(cudaMemcpyAsync(to_host ? (void*)(snap->h_k_q4[l] + hs * kvh * (hd / 2)) : (void*)(kv->d_k_q4[l] + ds * kvh * (hd / 2)),
                                               to_host ? (const void*)(kv->d_k_q4[l] + ds * kvh * (hd / 2)) : (const void*)(snap->h_k_q4[l] + hs * kvh * (hd / 2)),
                                               nq * sizeof(uint8_t), kind, rt->stream));
                    CUDA_CHECK(cudaMemcpyAsync(to_host ? (void*)(snap->h_v_q4[l] + hs * kvh * (hd / 2)) : (void*)(kv->d_v_q4[l] + ds * kvh * (hd / 2)),
                                               to_host ? (const void*)(kv->d_v_q4[l] + ds * kvh * (hd / 2)) : (const void*)(snap->h_v_q4[l] + hs * kvh * (hd / 2)),
                                               nq * sizeof(uint8_t), kind, rt->stream));
                    CUDA_CHECK(cudaMemcpyAsync(to_host ? (void*)(snap->h_k_sc[l] + hs * kvh * ng) : (void*)(kv->d_k_sc[l] + ds * kvh * ng),
                                               to_host ? (const void*)(kv->d_k_sc[l] + ds * kvh * ng) : (const void*)(snap->h_k_sc[l] + hs * kvh * ng),
                                               nr * sizeof(__half), kind, rt->stream));
                    CUDA_CHECK(cudaMemcpyAsync(to_host ? (void*)(snap->h_v_sc[l] + hs * kvh * ng) : (void*)(kv->d_v_sc[l] + ds * kvh * ng),
                                               to_host ? (const void*)(kv->d_v_sc[l] + ds * kvh * ng) : (const void*)(snap->h_v_sc[l] + hs * kvh * ng),
                                               nr * sizeof(__half), kind, rt->stream));
                    CUDA_CHECK(cudaMemcpyAsync(to_host ? (void*)(snap->h_k_zp[l] + hs * kvh * ng) : (void*)(kv->d_k_zp[l] + ds * kvh * ng),
                                               to_host ? (const void*)(kv->d_k_zp[l] + ds * kvh * ng) : (const void*)(snap->h_k_zp[l] + hs * kvh * ng),
                                               nr * sizeof(__half), kind, rt->stream));
                    CUDA_CHECK(cudaMemcpyAsync(to_host ? (void*)(snap->h_v_zp[l] + hs * kvh * ng) : (void*)(kv->d_v_zp[l] + ds * kvh * ng),
                                               to_host ? (const void*)(kv->d_v_zp[l] + ds * kvh * ng) : (const void*)(snap->h_v_zp[l] + hs * kvh * ng),
                                               nr * sizeof(__half), kind, rt->stream));
                    CUDA_CHECK(cudaMemcpyAsync(to_host ? (void*)(snap->h_k_ex_val[l] + hs * kvh * ng * 2) : (void*)(kv->d_k_ex_val[l] + ds * kvh * ng * 2),
                                               to_host ? (const void*)(kv->d_k_ex_val[l] + ds * kvh * ng * 2) : (const void*)(snap->h_k_ex_val[l] + hs * kvh * ng * 2),
                                               nr * 2 * sizeof(__half2), kind, rt->stream));
                    CUDA_CHECK(cudaMemcpyAsync(to_host ? (void*)(snap->h_k_ex_idx[l] + hs * kvh * ng) : (void*)(kv->d_k_ex_idx[l] + ds * kvh * ng),
                                               to_host ? (const void*)(kv->d_k_ex_idx[l] + ds * kvh * ng) : (const void*)(snap->h_k_ex_idx[l] + hs * kvh * ng),
                                               nr * sizeof(uint8_t), kind, rt->stream));
                } else {
                    size_t ne = (size_t)num_tokens * kvh * hd;
                    CUDA_CHECK(cudaMemcpyAsync(to_host ? (void*)(snap->h_k_cache[l] + hs * kvh * hd) : (void*)(kv->d_k_cache[l] + ds * kvh * hd),
                                               to_host ? (const void*)(kv->d_k_cache[l] + ds * kvh * hd) : (const void*)(snap->h_k_cache[l] + hs * kvh * hd),
                                               ne * sizeof(__half), kind, rt->stream));
                    CUDA_CHECK(cudaMemcpyAsync(to_host ? (void*)(snap->h_v_cache[l] + hs * kvh * hd) : (void*)(kv->d_v_cache[l] + ds * kvh * hd),
                                               to_host ? (const void*)(kv->d_v_cache[l] + ds * kvh * hd) : (const void*)(snap->h_v_cache[l] + hs * kvh * hd),
                                               ne * sizeof(__half), kind, rt->stream));
                }
            }
        }
    }

    if (to_host) {
        snap->saved_tokens = num_tokens;
    } else {
        rt->kv.cur_pos = num_tokens;
        int32_t p = (int32_t)num_tokens;
        CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_kv_pos, &p, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_runtime_save_kv_snapshot(TkmRuntime *rt, TkmKvSnapshot *snap, int num_tokens) {
    if (!rt || !rt->kv.enabled || !snap) return 0;
    if (num_tokens < 0 || num_tokens > rt->kv.cur_pos) return 0;
    return kv_snapshot_transfer(rt, snap, num_tokens, 1);
}

int tkm_runtime_restore_kv_snapshot(TkmRuntime *rt, const TkmKvSnapshot *snap, int num_tokens) {
    if (!rt || !rt->kv.enabled || !snap) return 0;
    return kv_snapshot_transfer(rt, (TkmKvSnapshot*)snap, num_tokens, 0);
}

static int find_embedding_hidden_nid(const TkmGraph *g) {
    int logits_nid = -1, loss_nid = -1;
    if (!find_lm_head_and_loss(g, &logits_nid, &loss_nid) || logits_nid <= 0) return -1;
    int cur = logits_nid;
    if (tkm_gpu_graph_first_embedding_vocab(g) > 0) {
        if (g->nodes[cur].op == OP_SOFTCAP && g->nodes[cur].in0 > 0) cur = g->nodes[cur].in0;
        if (g->nodes[cur].op == OP_FC && g->nodes[cur].in0 > 0) cur = g->nodes[cur].in0;
    }
    if (cur <= 0 || g->nodes[cur].out_buf_id < 0) cur = logits_nid;
    return (cur > 0 && g->nodes[cur].out_buf_id >= 0) ? cur : -1;
}

int tkm_runtime_hidden_dim(const TkmRuntime *rt) {
    if (!rt) return 0;
    int hnid = find_embedding_hidden_nid(&rt->graph);
    return (hnid > 0) ? rt->graph.nodes[hnid].C : 0;
}

int tkm_runtime_embed_tokens(
    TkmRuntime      *rt,
    const int32_t   *h_tokens,
    int              num_tokens,
    TkmEmbedPoolMode pool_mode,
    int              l2_normalize,
    float           *h_out_embedding,
    size_t           out_capacity) {
    if (!rt || !h_tokens || !h_out_embedding || num_tokens <= 0) return 0;
    const TkmGraph *g = &rt->graph;
    if (tkm_gpu_graph_first_embedding_vocab(g) <= 0) return 0;
    int hnid = find_embedding_hidden_nid(g);
    if (hnid <= 0) return 0;

    int B = g->batch_size;
    int S_cap = g->nodes[0].H * g->nodes[0].W;
    int H = g->nodes[hnid].C;
    if (B <= 0 || S_cap <= 0 || H <= 0) return 0;
    size_t out_elems = (size_t)B * (size_t)H;
    if (out_capacity < out_elems) return 0;

    if (out_elems > rt->emb_pool_cap) {
        if (rt->d_emb_pool_f32) cudaFree(rt->d_emb_pool_f32);
        rt->emb_pool_cap = out_elems;
        CUDA_CHECK(cudaMalloc(&rt->d_emb_pool_f32, out_elems * sizeof(float)));
    }
    CUDA_CHECK(cudaMemsetAsync(rt->d_emb_pool_f32, 0, out_elems * sizeof(float), rt->stream));

    const __half *hidden_ptr = (const __half*)(rt->d_arena + g->nodes[hnid].out_offset);
    if (rt->kv.enabled) {
        if (num_tokens > rt->kv.max_seq_len) return 0;
        rt->kv.cur_pos = 0;
        rt->kv.prefill_active = 1;
        for (int off = 0; off < num_tokens; off += S_cap) {
            int clen = (num_tokens - off < S_cap) ? (num_tokens - off) : S_cap;
            int32_t base_pos = (int32_t)rt->kv.cur_pos;
            CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_kv_pos, &base_pos, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
            if (clen < S_cap) {
                CUDA_CHECK(cudaMemsetAsync(rt->d_tokens_i32, 0, (size_t)B * (size_t)S_cap * sizeof(int32_t), rt->stream));
            }
            for (int b = 0; b < B; b++) {
                CUDA_CHECK(cudaMemcpyAsync(
                    rt->d_tokens_i32 + (size_t)b * (size_t)S_cap,
                    h_tokens + (size_t)b * (size_t)num_tokens + off,
                    (size_t)clen * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
            }
            rt->kv.prefill_chunk_len = clen;
            tkm_gpu_execute_forward_pass_upto(rt, 1, B, hnid);
            int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
            if (pool_mode == TKM_EMBED_POOL_MEAN) {
                k_accum_hidden_rows_f32<<<((int)out_elems + 255) / 256, 256, 0, rt->stream>>>(
                    hidden_ptr, rt->d_emb_pool_f32, B, S_cap, 0, clen, H, is_bf16);
            } else if (off + clen == num_tokens) {
                k_accum_hidden_rows_f32<<<((int)out_elems + 255) / 256, 256, 0, rt->stream>>>(
                    hidden_ptr, rt->d_emb_pool_f32, B, S_cap, clen - 1, 1, H, is_bf16);
            }
            rt->kv.cur_pos += clen;
        }
        rt->kv.prefill_active = 0;
        rt->kv.cur_pos = 0;
        int32_t zpos = 0;
        CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_kv_pos, &zpos, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    } else {
        if (num_tokens > S_cap) return 0;
        if (num_tokens < S_cap) {
            CUDA_CHECK(cudaMemsetAsync(rt->d_tokens_i32, 0, (size_t)B * (size_t)S_cap * sizeof(int32_t), rt->stream));
        }
        for (int b = 0; b < B; b++) {
            CUDA_CHECK(cudaMemcpyAsync(
                rt->d_tokens_i32 + (size_t)b * (size_t)S_cap,
                h_tokens + (size_t)b * (size_t)num_tokens,
                (size_t)num_tokens * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
        }
        tkm_gpu_execute_forward_pass_upto(rt, 1, B, hnid);
        int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
        if (pool_mode == TKM_EMBED_POOL_MEAN) {
            k_accum_hidden_rows_f32<<<((int)out_elems + 255) / 256, 256, 0, rt->stream>>>(
                hidden_ptr, rt->d_emb_pool_f32, B, S_cap, 0, num_tokens, H, is_bf16);
        } else {
            k_accum_hidden_rows_f32<<<((int)out_elems + 255) / 256, 256, 0, rt->stream>>>(
                hidden_ptr, rt->d_emb_pool_f32, B, S_cap, num_tokens - 1, 1, H, is_bf16);
        }
    }

    CUDA_CHECK(cudaMemcpyAsync(h_out_embedding, rt->d_emb_pool_f32,
                               out_elems * sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));

    for (int b = 0; b < B; b++) {
        float *vec = h_out_embedding + (size_t)b * (size_t)H;
        if (pool_mode == TKM_EMBED_POOL_MEAN && num_tokens > 1) {
            double inv_n = 1.0 / (double)num_tokens;
            for (int c = 0; c < H; c++) vec[c] = (float)((double)vec[c] * inv_n);
        }
        if (l2_normalize) {
            double sq = 0.0;
            for (int c = 0; c < H; c++) sq += (double)vec[c] * (double)vec[c];
            double norm = sqrt(sq);
            if (norm > 1e-12) {
                double inv_norm = 1.0 / norm;
                for (int c = 0; c < H; c++) vec[c] = (float)((double)vec[c] * inv_norm);
            }
        }
    }
    return 1;
}


/* =========================================================================
   v10.0.0 Multimodal VLM Fine-Tuning & End-to-End Encoder Backprop APIs
   ========================================================================= */
int tkm_runtime_set_multimodal_features(
    TkmRuntime    *rt,
    const int32_t *h_tokens,
    int32_t        image_token_id,
    const float   *h_vision_embeds,
    int            num_vision_tokens) {
    if (!rt || !h_tokens || !rt->d_mm_train_ctrl || !rt->d_mm_train_slots || !rt->d_mm_train_embeds_h) {
        return 0;
    }
    if (!h_vision_embeds || num_vision_tokens <= 0) {
        tkm_runtime_clear_multimodal_features(rt);
        return 1;
    }
    int B = rt->graph.batch_size;
    int Seq = rt->graph.nodes[0].H * rt->graph.nodes[0].W;
    int rows = B * Seq;
    int C = rt->mm_train_emb_dim;
    if (rows <= 0 || C <= 0) return 0;

    int32_t *slots = (int32_t*)malloc((size_t)rows * sizeof(int32_t));
    if (!slots) return 0;
    int vis_idx = 0;
    for (int r = 0; r < rows; r++) {
        if (h_tokens[r] == image_token_id && vis_idx < num_vision_tokens && vis_idx < rows) {
            slots[r] = vis_idx++;
        } else {
            slots[r] = -1;
        }
    }
    int32_t ctrl[2] = { (vis_idx > 0) ? 1 : 0, vis_idx };
    rt->mm_train_last_num_vis = vis_idx;
    CUDA_CHECK(cudaMemcpyAsync(rt->d_mm_train_slots, slots, (size_t)rows * sizeof(int32_t),
                               cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaMemcpyAsync(rt->d_mm_train_ctrl, ctrl, sizeof(ctrl),
                               cudaMemcpyHostToDevice, rt->stream));
    if (vis_idx > 0) {
        size_t n_elems = (size_t)vis_idx * (size_t)C;
        float *d_tmp = NULL;
        CUDA_CHECK(cudaMalloc(&d_tmp, n_elems * sizeof(float)));
        CUDA_CHECK(cudaMemcpyAsync(d_tmp, h_vision_embeds, n_elems * sizeof(float),
                                   cudaMemcpyHostToDevice, rt->stream));
        k_f32_to_f16<<<(int)((n_elems + 255) / 256), 256, 0, rt->stream>>>(
            d_tmp, rt->d_mm_train_embeds_h, (int)n_elems, (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0);
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
        CUDA_CHECK(cudaFree(d_tmp));
    } else {
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    }
    free(slots);
    return 1;
}

void tkm_runtime_clear_multimodal_features(TkmRuntime *rt) {
    if (!rt || !rt->d_mm_train_ctrl) return;
    int32_t ctrl[2] = { 0, 0 };
    CUDA_CHECK(cudaMemcpyAsync(rt->d_mm_train_ctrl, ctrl, sizeof(ctrl), cudaMemcpyHostToDevice, rt->stream));
    rt->mm_train_last_num_vis = 0;
}

int tkm_runtime_get_multimodal_grads(
    TkmRuntime *rt,
    float      *h_out_vision_grads,
    size_t      grad_capacity) {
    if (!rt || !h_out_vision_grads || !rt->d_mm_train_grads_f32 || rt->mm_train_last_num_vis <= 0) {
        return 0;
    }
    size_t n_elems = (size_t)rt->mm_train_last_num_vis * (size_t)rt->mm_train_emb_dim;
    if (grad_capacity < n_elems) return 0;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    CUDA_CHECK(cudaMemcpy(h_out_vision_grads, rt->d_mm_train_grads_f32,
                          n_elems * sizeof(float), cudaMemcpyDeviceToHost));
    return rt->mm_train_last_num_vis;
}

float tkm_runtime_step_multimodal_tokens(
    TkmRuntime    *rt,
    const int32_t *h_tokens,
    const int32_t *h_labels,
    int32_t        image_token_id,
    const float   *h_vision_embeds,
    int            num_vision_tokens,
    float          lr) {
    if (!tkm_runtime_set_multimodal_features(rt, h_tokens, image_token_id, h_vision_embeds, num_vision_tokens)) {
        return 0.0f;
    }
    return tkm_runtime_step_tokens(rt, h_tokens, h_labels, lr);
}

float tkm_runtime_step_dpo_multimodal_tokens(
    TkmRuntime      *rt,
    const int32_t   *h_chosen_tokens,
    const int32_t   *h_chosen_labels,
    const int32_t   *h_rejected_tokens,
    const int32_t   *h_rejected_labels,
    int32_t          image_token_id,
    const float     *h_vision_embeds,
    int              num_vision_tokens,
    const TkmDpoCfg *cfg,
    float            lr,
    float           *out_reward_margin) {
    if (!tkm_runtime_set_multimodal_features(rt, h_chosen_tokens, image_token_id, h_vision_embeds, num_vision_tokens)) {
        if (out_reward_margin) *out_reward_margin = 0.0f;
        return 0.0f;
    }
    return tkm_runtime_step_dpo_tokens(rt, h_chosen_tokens, h_chosen_labels,
                                       h_rejected_tokens, h_rejected_labels,
                                       cfg, lr, out_reward_margin);
}

int tkm_runtime_step_with_dout(
    TkmRuntime  *rt,
    const float *h_input,
    const float *h_ext_dout,
    float        lr) {
    if (!rt || !rt->training_enabled || !h_input || !h_ext_dout) return 0;
    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;
    int last_nid = g->num_nodes - 1;
    while (last_nid > 0 && g->nodes[last_nid].dead) last_nid--;
    if (last_nid > 0 &&
        (g->nodes[last_nid].op == OP_SOFTMAX_CE ||
         g->nodes[last_nid].op == OP_SOFTMAX_FOCAL ||
         g->nodes[last_nid].op == OP_SOFTMAX_MSE ||
         g->nodes[last_nid].op == OP_MSE_LOSS)) {
        last_nid = g->nodes[last_nid].in0;
    }
    if (last_nid <= 0) return 0;

    tkm_gpu_stage_step_lr(rt, lr);

    int K = (g->opt.grad_accum_steps > 1) ? g->opt.grad_accum_steps : 1;
    int idx = (K > 1) ? rt->grad_accum_idx : 0;
    if (idx < 0 || idx >= K) idx = 0;
    int zero_params = (idx == 0) ? 1 : 0;
    int accum_param = (idx == 0) ? 0 : 1;
    int run_opt     = (idx == K - 1) ? 1 : 0;

    size_t in_elems = (size_t)B * (size_t)g->nodes[0].H * (size_t)g->nodes[0].W * (size_t)g->nodes[0].C;
    size_t out_elems = (size_t)B * (size_t)g->nodes[last_nid].H * (size_t)g->nodes[last_nid].W * (size_t)g->nodes[last_nid].C;

    CUDA_CHECK(cudaMemsetAsync(rt->d_grad_arena, 0, g->grad_arena_bytes, rt->stream));
    if (zero_params) {
        for (int i = 0; i < rt->h_sgd.count; i++) {
            if (rt->h_sgd.zero_grad_each_step[i]) {
                CUDA_CHECK(cudaMemsetAsync((void*)rt->h_sgd.grad[i], 0, (size_t)rt->h_sgd.size[i] * sizeof(float), rt->stream));
            }
        }
        if (rt->d_diff_cond_grad_f32 && rt->diff_cond_dim > 0) {
            CUDA_CHECK(cudaMemsetAsync(rt->d_diff_cond_grad_f32, 0,
                                       (size_t)B * (size_t)rt->diff_cond_dim * sizeof(float), rt->stream));
        }
        k_opt_begin_step<<<1, 1, 0, rt->stream>>>(rt->d_opt_state);
    }

    int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
    CUDA_CHECK(cudaMemcpyAsync(rt->d_input_f32, h_input, in_elems * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
    k_f32_to_f16<<<(int)((in_elems + 255) / 256), 256, 0, rt->stream>>>(
        rt->d_input_f32, (__half*)(rt->d_arena + g->nodes[0].out_offset), (int)in_elems, is_bf16);

    tkm_gpu_execute_forward_pass_upto(rt, 0, B, last_nid);

    float *d_dout_f32 = NULL;
    CUDA_CHECK(cudaMalloc(&d_dout_f32, out_elems * sizeof(float)));
    CUDA_CHECK(cudaMemcpyAsync(d_dout_f32, h_ext_dout, out_elems * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
    k_f32_to_f16<<<(int)((out_elems + 255) / 256), 256, 0, rt->stream>>>(
        d_dout_f32, (__half*)(rt->d_grad_arena + g->nodes[last_nid].grad_offset), (int)out_elems, is_bf16);

    tkm_gpu_execute_backward_pass_ex(rt, last_nid, accum_param);
    tkm_gpu_run_optimizer_or_advance_rng(rt, run_opt, K, 1);
    rt->grad_accum_idx = (K > 1) ? ((idx + 1) % K) : 0;

    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    CUDA_CHECK(cudaFree(d_dout_f32));
    return 1;
}


int tkm_runtime_set_cross_context(TkmRuntime *rt, const float *h_encoder_hidden, int enc_seq_len, int enc_dim) {
    if (!rt || !h_encoder_hidden || enc_seq_len <= 0 || enc_dim <= 0) return 0;
    TKM_SET_DEV(rt);
    int B = rt->graph.batch_size;
    if (B <= 0) return 0;

    if (!rt->d_cross_ctx_len) {
        CUDA_CHECK(cudaMalloc(&rt->d_cross_ctx_len, sizeof(int32_t)));
    }
    int prev_active = rt->cross_ctx_active;
    int prev_len    = rt->cross_ctx_len;
    int need_ctx_realloc = (enc_seq_len > rt->cross_ctx_cap_len || enc_dim != rt->cross_ctx_dim || !rt->d_cross_ctx_h);
    int need_kv_realloc = 0;
    for (int i = 1; i < rt->graph.num_nodes; i++) {
        const TkmNode *n = &rt->graph.nodes[i];
        if (!n->dead && n->op == OP_CROSS_ATTN && enc_seq_len > rt->nstate[i].cross_kv_cap) {
            need_kv_realloc = 1;
            break;
        }
    }
    int graphs_invalidated = (need_ctx_realloc || need_kv_realloc || !prev_active || prev_len != enc_seq_len);
    if (graphs_invalidated) {
        tkm_gpu_invalidate_step_graphs(rt);
        tkm_gpu_destroy_kv_graphs(rt);
        if (rt->diff_fwd_captured) {
            cudaGraphExecDestroy(rt->diff_fwd_exec);  rt->diff_fwd_exec = NULL;
            cudaGraphDestroy(rt->diff_fwd_graph);     rt->diff_fwd_graph = NULL;
            rt->diff_fwd_captured = 0;
        }
    }

    if (need_ctx_realloc) {
        int new_cap = (enc_seq_len > 2048) ? enc_seq_len : 2048;
        if (rt->d_cross_ctx_h)        { cudaFree(rt->d_cross_ctx_h);        rt->d_cross_ctx_h = NULL; }
        if (rt->d_cross_ctx_grad_h)   { cudaFree(rt->d_cross_ctx_grad_h);   rt->d_cross_ctx_grad_h = NULL; }
        if (rt->d_cross_ctx_grad_f32) { cudaFree(rt->d_cross_ctx_grad_f32); rt->d_cross_ctx_grad_f32 = NULL; }
        size_t tot = (size_t)B * (size_t)new_cap * (size_t)enc_dim;
        CUDA_CHECK(cudaMalloc(&rt->d_cross_ctx_h, tot * sizeof(__half)));
        if (rt->training_enabled) {
            CUDA_CHECK(cudaMalloc(&rt->d_cross_ctx_grad_h,   tot * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&rt->d_cross_ctx_grad_f32, tot * sizeof(float)));
        }
        rt->cross_ctx_cap_len = new_cap;
    }

    size_t elems = (size_t)B * (size_t)enc_seq_len * (size_t)enc_dim;
    float *d_tmp = NULL;
    CUDA_CHECK(cudaMalloc(&d_tmp, elems * sizeof(float)));
    CUDA_CHECK(cudaMemcpyAsync(d_tmp, h_encoder_hidden, elems * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
    k_f32_to_f16<<<(int)((elems + 255) / 256), 256, 0, rt->stream>>>(d_tmp, rt->d_cross_ctx_h, (int)elems, (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0);
    int32_t el = (int32_t)enc_seq_len;
    CUDA_CHECK(cudaMemcpyAsync(rt->d_cross_ctx_len, &el, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    if (rt->training_enabled && rt->d_cross_ctx_grad_h) {
        CUDA_CHECK(cudaMemsetAsync(rt->d_cross_ctx_grad_h, 0, elems * sizeof(__half), rt->stream));
    }

    rt->cross_ctx_active = 1;
    rt->cross_ctx_len    = enc_seq_len;
    rt->cross_ctx_dim    = enc_dim;

    for (int i = 1; i < rt->graph.num_nodes; i++) {
        const TkmNode *n = &rt->graph.nodes[i];
        if (n->dead || n->op != OP_CROSS_ATTN) continue;
        NodeGpuState *st = &rt->nstate[i];
        int hd  = n->head_dim > 0 ? n->head_dim : 64;
        int kvh = n->kv_heads > 0 ? n->kv_heads : n->q_heads;
        int KV_dim = kvh * hd;
        if (enc_seq_len > st->cross_kv_cap) {
            if (st->d_cross_k)  cudaFree(st->d_cross_k);
            if (st->d_cross_v)  cudaFree(st->d_cross_v);
            if (st->d_cross_dk) { cudaFree(st->d_cross_dk); st->d_cross_dk = NULL; }
            if (st->d_cross_dv) { cudaFree(st->d_cross_dv); st->d_cross_dv = NULL; }
            st->cross_kv_cap = enc_seq_len;
            CUDA_CHECK(cudaMalloc(&st->d_cross_k, (size_t)B * (size_t)enc_seq_len * (size_t)KV_dim * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&st->d_cross_v, (size_t)B * (size_t)enc_seq_len * (size_t)KV_dim * sizeof(__half)));
            if (rt->training_enabled) {
                CUDA_CHECK(cudaMalloc(&st->d_cross_dk, (size_t)B * (size_t)enc_seq_len * (size_t)KV_dim * sizeof(__half)));
                CUDA_CHECK(cudaMalloc(&st->d_cross_dv, (size_t)B * (size_t)enc_seq_len * (size_t)KV_dim * sizeof(__half)));
            }
        }
        tkm_gpu_project_cross_kv_node(rt, i, n, rt->d_cross_ctx_h, B, enc_seq_len);
    }

    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    CUDA_CHECK(cudaFree(d_tmp));
    if (graphs_invalidated) {
        tkm_gpu_recapture_kv_decode_graph(rt);
    }
    return 1;
}

void tkm_runtime_clear_cross_context(TkmRuntime *rt) {
    if (!rt) return;
    TKM_SET_DEV(rt);
    int was_active = rt->cross_ctx_active;
    rt->cross_ctx_active = 0;
    rt->cross_ctx_len    = 0;
    if (was_active) {
        tkm_gpu_invalidate_step_graphs(rt);
        tkm_gpu_destroy_kv_graphs(rt);
        if (rt->diff_fwd_captured) {
            cudaGraphExecDestroy(rt->diff_fwd_exec);  rt->diff_fwd_exec = NULL;
            cudaGraphDestroy(rt->diff_fwd_graph);     rt->diff_fwd_graph = NULL;
            rt->diff_fwd_captured = 0;
        }
    }
    if (rt->d_cross_ctx_len) {
        CUDA_CHECK(cudaMemsetAsync(rt->d_cross_ctx_len, 0, sizeof(int32_t), rt->stream));
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    }
    if (was_active) {
        tkm_gpu_recapture_kv_decode_graph(rt);
    }
}

int tkm_runtime_get_cross_context_grads(TkmRuntime *rt, float *h_out_enc_grads, size_t grad_capacity) {
    if (!rt || !h_out_enc_grads || !rt->cross_ctx_active || !rt->d_cross_ctx_grad_h || !rt->d_cross_ctx_grad_f32) return 0;
    size_t elems = (size_t)rt->graph.batch_size * (size_t)rt->cross_ctx_len * (size_t)rt->cross_ctx_dim;
    if (grad_capacity < elems) return 0;
    k_f16_to_f32<<<(int)((elems + 255) / 256), 256, 0, rt->stream>>>(
        rt->d_cross_ctx_grad_h, rt->d_cross_ctx_grad_f32, (int)elems, (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0);
    CUDA_CHECK(cudaMemcpyAsync(h_out_enc_grads, rt->d_cross_ctx_grad_f32,
                               elems * sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

