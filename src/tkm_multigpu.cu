// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/* src/tkm_multigpu.cu -- Single-Node Multi-GPU Pipeline & Tensor Parallelism (CUDA 13.3 P2P + Pinned Fallback) */
#include "tkm_gpu_internal.cuh"

static int find_last_live_node(const TkmGraph *g) {
    if (!g || g->num_nodes <= 0) return -1;
    for (int i = g->num_nodes - 1; i >= 0; i--) {
        if (!g->nodes[i].dead) return i;
    }
    return -1;
}

__global__ void k_tp_accum_act_to_f32(const __half * __restrict__ src_act,
                                      float * __restrict__ dst_f32,
                                      int n, int is_bf16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst_f32[i] += tkm_ld_act(&src_act[i], is_bf16);
    }
}

extern "C" int tkm_gpu_device_count(void) {
    int cnt = 0;
    if (cudaGetDeviceCount(&cnt) != cudaSuccess) return 0;
    return cnt;
}

extern "C" int tkm_gpu_can_access_peer(int src_dev, int dst_dev) {
    int cnt = tkm_gpu_device_count();
    if (src_dev < 0 || dst_dev < 0 || src_dev >= cnt || dst_dev >= cnt) return 0;
    if (src_dev == dst_dev) return 1;
    int can = 0;
    if (cudaDeviceCanAccessPeer(&can, dst_dev, src_dev) != cudaSuccess) return 0;
    return can ? 1 : 0;
}

struct TkmPipelineEngine {
    int          num_stages;
    TkmRuntime **stages;
    int         *out_nids;
    int         *use_p2p;
    size_t      *link_bytes;
    cudaEvent_t *stage_done;
    void       **h_staging;
};

extern "C" TkmPipelineEngine *tkm_pipeline_create(TkmRuntime **stages, int num_stages) {
    if (!stages || num_stages <= 0) return NULL;
    for (int i = 0; i < num_stages; i++) {
        if (!stages[i]) return NULL;
    }

    TkmPipelineEngine *pipe = (TkmPipelineEngine*)calloc(1, sizeof(TkmPipelineEngine));
    if (!pipe) return NULL;
    pipe->num_stages = num_stages;
    pipe->stages     = (TkmRuntime**)calloc((size_t)num_stages, sizeof(TkmRuntime*));
    pipe->out_nids   = (int*)calloc((size_t)num_stages, sizeof(int));
    pipe->use_p2p    = (int*)calloc((size_t)num_stages, sizeof(int));
    pipe->link_bytes = (size_t*)calloc((size_t)num_stages, sizeof(size_t));
    pipe->stage_done = (cudaEvent_t*)calloc((size_t)num_stages, sizeof(cudaEvent_t));
    pipe->h_staging  = (void**)calloc((size_t)num_stages, sizeof(void*));
    if (!pipe->stages || !pipe->out_nids || !pipe->use_p2p || !pipe->link_bytes ||
        !pipe->stage_done || !pipe->h_staging) {
        tkm_pipeline_free(pipe);
        return NULL;
    }

    int saved_dev = 0;
    (void)cudaGetDevice(&saved_dev);

    for (int i = 0; i < num_stages; i++) {
        pipe->stages[i] = stages[i];
        int oid = find_last_live_node(&stages[i]->graph);
        if (oid < 0) {
            (void)cudaSetDevice(saved_dev);
            tkm_pipeline_free(pipe);
            return NULL;
        }
        pipe->out_nids[i] = oid;

        CUDA_CHECK(cudaSetDevice(stages[i]->device_id));
        CUDA_CHECK(cudaEventCreateWithFlags(&pipe->stage_done[i], cudaEventDisableTiming));
    }

    for (int i = 0; i < num_stages - 1; i++) {
        const TkmRuntime *s0 = pipe->stages[i];
        const TkmRuntime *s1 = pipe->stages[i + 1];
        const TkmNode *n_out = &s0->graph.nodes[pipe->out_nids[i]];
        const TkmNode *n_in  = &s1->graph.nodes[0];
        size_t out_elems = (size_t)s0->graph.batch_size * n_out->H * n_out->W * n_out->C;
        size_t in_elems  = (size_t)s1->graph.batch_size * n_in->H  * n_in->W  * n_in->C;
        if (out_elems != in_elems || out_elems == 0 || s0->compute_dtype != s1->compute_dtype) {
            fprintf(stderr, "[TKM MultiGPU Error] Pipeline link %d->%d mismatch (out=%zu, in=%zu, dtype=%d vs %d).\n",
                    i, i + 1, out_elems, in_elems, (int)s0->compute_dtype, (int)s1->compute_dtype);
            (void)cudaSetDevice(saved_dev);
            tkm_pipeline_free(pipe);
            return NULL;
        }
        size_t bytes = out_elems * sizeof(__half);
        pipe->link_bytes[i] = bytes;

        if (s0->device_id == s1->device_id) {
            pipe->use_p2p[i] = 1;
        } else {
            int can = 0;
            if (cudaDeviceCanAccessPeer(&can, s1->device_id, s0->device_id) == cudaSuccess && can) {
                CUDA_CHECK(cudaSetDevice(s1->device_id));
                cudaError_t pe = cudaDeviceEnablePeerAccess(s0->device_id, 0);
                if (pe == cudaErrorPeerAccessAlreadyEnabled) {
                    (void)cudaGetLastError();
                    pe = cudaSuccess;
                }
                if (pe == cudaSuccess) {
                    pipe->use_p2p[i] = 1;
                }
            }
            if (!pipe->use_p2p[i]) {
                if (cudaHostAlloc(&pipe->h_staging[i], bytes, cudaHostAllocPortable) != cudaSuccess) {
                    (void)cudaSetDevice(saved_dev);
                    tkm_pipeline_free(pipe);
                    return NULL;
                }
            }
        }
    }

    (void)cudaSetDevice(saved_dev);
    return pipe;
}

extern "C" int tkm_pipeline_uses_p2p(const TkmPipelineEngine *pipe, int link_idx) {
    if (!pipe || link_idx < 0 || link_idx >= pipe->num_stages - 1) return 0;
    return pipe->use_p2p[link_idx];
}

static size_t pipeline_execute_stages(TkmPipelineEngine *pipe, float *h_output, size_t output_capacity) {
    int last_idx = pipe->num_stages - 1;
    TkmRuntime *s_last = pipe->stages[last_idx];
    const TkmNode *n_final = &s_last->graph.nodes[pipe->out_nids[last_idx]];
    size_t out_elems = (size_t)s_last->graph.batch_size * n_final->H * n_final->W * n_final->C;
    if (out_elems == 0 || output_capacity < out_elems) return 0;

    int saved_dev = 0;
    (void)cudaGetDevice(&saved_dev);

    for (int i = 0; i < pipe->num_stages; i++) {
        TkmRuntime *si = pipe->stages[i];
        CUDA_CHECK(cudaSetDevice(si->device_id));
        tkm_gpu_execute_forward_pass(si, 1, si->graph.batch_size);

        if (i < last_idx) {
            TkmRuntime *sj = pipe->stages[i + 1];
            const void *src_ptr = si->d_arena + si->graph.nodes[pipe->out_nids[i]].out_offset;
            void       *dst_ptr = sj->d_arena + sj->graph.nodes[0].out_offset;
            size_t      bytes   = pipe->link_bytes[i];

            if (si->device_id == sj->device_id) {
                CUDA_CHECK(cudaEventRecord(pipe->stage_done[i], si->stream));
                CUDA_CHECK(cudaStreamWaitEvent(sj->stream, pipe->stage_done[i], 0));
                CUDA_CHECK(cudaMemcpyAsync(dst_ptr, src_ptr, bytes, cudaMemcpyDeviceToDevice, sj->stream));
            } else if (pipe->use_p2p[i]) {
                CUDA_CHECK(cudaEventRecord(pipe->stage_done[i], si->stream));
                CUDA_CHECK(cudaSetDevice(sj->device_id));
                CUDA_CHECK(cudaStreamWaitEvent(sj->stream, pipe->stage_done[i], 0));
                CUDA_CHECK(cudaMemcpyPeerAsync(dst_ptr, sj->device_id, src_ptr, si->device_id, bytes, sj->stream));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(pipe->h_staging[i], src_ptr, bytes, cudaMemcpyDeviceToHost, si->stream));
                CUDA_CHECK(cudaEventRecord(pipe->stage_done[i], si->stream));
                CUDA_CHECK(cudaSetDevice(sj->device_id));
                CUDA_CHECK(cudaStreamWaitEvent(sj->stream, pipe->stage_done[i], 0));
                CUDA_CHECK(cudaMemcpyAsync(dst_ptr, pipe->h_staging[i], bytes, cudaMemcpyHostToDevice, sj->stream));
            }
        }
    }

    CUDA_CHECK(cudaSetDevice(s_last->device_id));
    int is_bf16 = (s_last->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
    float *d_out_f32 = NULL;
    CUDA_CHECK(cudaMalloc(&d_out_f32, out_elems * sizeof(float)));
    k_f16_to_f32<<<((int)out_elems + 255) / 256, 256, 0, s_last->stream>>>(
        (const __half*)(s_last->d_arena + n_final->out_offset), d_out_f32, (int)out_elems, is_bf16);
    CUDA_CHECK(cudaMemcpyAsync(h_output, d_out_f32, out_elems * sizeof(float), cudaMemcpyDeviceToHost, s_last->stream));
    CUDA_CHECK(cudaStreamSynchronize(s_last->stream));
    CUDA_CHECK(cudaFree(d_out_f32));
    (void)cudaSetDevice(saved_dev);
    return out_elems;
}

extern "C" size_t tkm_pipeline_forward(TkmPipelineEngine *pipe,
                                       const float *h_input,
                                       float *h_output,
                                       size_t output_capacity) {
    if (!pipe || !h_input || !h_output || pipe->num_stages <= 0) return 0;
    TkmRuntime *s0 = pipe->stages[0];
    int saved_dev = 0;
    (void)cudaGetDevice(&saved_dev);
    CUDA_CHECK(cudaSetDevice(s0->device_id));

    int in_elems = s0->graph.batch_size * s0->graph.nodes[0].H * s0->graph.nodes[0].W * s0->graph.nodes[0].C;
    int is_bf16 = (s0->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
    CUDA_CHECK(cudaMemcpyAsync(s0->d_input_f32, h_input, (size_t)in_elems * sizeof(float),
                               cudaMemcpyHostToDevice, s0->stream));
    k_f32_to_f16<<<(in_elems + 255) / 256, 256, 0, s0->stream>>>(
        s0->d_input_f32, (__half*)(s0->d_arena + s0->graph.nodes[0].out_offset), in_elems, is_bf16);
    (void)cudaSetDevice(saved_dev);
    return pipeline_execute_stages(pipe, h_output, output_capacity);
}

extern "C" size_t tkm_pipeline_forward_tokens(TkmPipelineEngine *pipe,
                                              const int32_t *h_tokens,
                                              float *h_output,
                                              size_t output_capacity) {
    if (!pipe || !h_tokens || !h_output || pipe->num_stages <= 0) return 0;
    TkmRuntime *s0 = pipe->stages[0];
    int saved_dev = 0;
    (void)cudaGetDevice(&saved_dev);
    CUDA_CHECK(cudaSetDevice(s0->device_id));

    size_t tok_elems = (size_t)s0->graph.batch_size * s0->graph.nodes[0].H * s0->graph.nodes[0].W;
    CUDA_CHECK(cudaMemcpyAsync(s0->d_tokens_i32, h_tokens, tok_elems * sizeof(int32_t),
                               cudaMemcpyHostToDevice, s0->stream));
    (void)cudaSetDevice(saved_dev);
    return pipeline_execute_stages(pipe, h_output, output_capacity);
}

extern "C" void tkm_pipeline_free(TkmPipelineEngine *pipe) {
    if (!pipe) return;
    int saved_dev = 0;
    (void)cudaGetDevice(&saved_dev);
    for (int i = 0; i < pipe->num_stages; i++) {
        if (pipe->stage_done && pipe->stage_done[i] && pipe->stages && pipe->stages[i]) {
            (void)cudaSetDevice(pipe->stages[i]->device_id);
            cudaEventDestroy(pipe->stage_done[i]);
        }
        if (pipe->h_staging && pipe->h_staging[i]) {
            cudaFreeHost(pipe->h_staging[i]);
        }
    }
    (void)cudaSetDevice(saved_dev);
    free(pipe->stages);
    free(pipe->out_nids);
    free(pipe->use_p2p);
    free(pipe->link_bytes);
    free(pipe->stage_done);
    free(pipe->h_staging);
    free(pipe);
}

/* Row-Parallel Tensor Parallelism: run each shard concurrently on its device/stream,
   then reduce-sum all shard outputs onto shard[0] via P2P / pinned staging + GPU reduction. */
extern "C" int tkm_tp_allreduce_sum_f32(TkmRuntime **shards, int num_shards,
                                        const float *const *h_inputs,
                                        float *h_out_sum, size_t elems) {
    if (!shards || num_shards <= 0 || !h_inputs || !h_out_sum || elems == 0) return 0;
    int saved_dev = 0;
    (void)cudaGetDevice(&saved_dev);

    cudaEvent_t *ev = (cudaEvent_t*)calloc((size_t)num_shards, sizeof(cudaEvent_t));
    int *out_nids = (int*)calloc((size_t)num_shards, sizeof(int));
    if (!ev || !out_nids) {
        free(ev);
        free(out_nids);
        return 0;
    }

    /* 1. Launch all shards concurrently on their respective devices & non-blocking streams */
    for (int s = 0; s < num_shards; s++) {
        TkmRuntime *rt = shards[s];
        if (!rt || !h_inputs[s]) {
            free(ev);
            free(out_nids);
            (void)cudaSetDevice(saved_dev);
            return 0;
        }
        int oid = find_last_live_node(&rt->graph);
        if (oid < 0) {
            free(ev);
            free(out_nids);
            (void)cudaSetDevice(saved_dev);
            return 0;
        }
        out_nids[s] = oid;
        CUDA_CHECK(cudaSetDevice(rt->device_id));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev[s], cudaEventDisableTiming));
        int in_elems = rt->graph.batch_size * rt->graph.nodes[0].H * rt->graph.nodes[0].W * rt->graph.nodes[0].C;
        int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
        CUDA_CHECK(cudaMemcpyAsync(rt->d_input_f32, h_inputs[s], (size_t)in_elems * sizeof(float),
                                   cudaMemcpyHostToDevice, rt->stream));
        k_f32_to_f16<<<(in_elems + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_input_f32, (__half*)(rt->d_arena + rt->graph.nodes[0].out_offset), in_elems, is_bf16);
        tkm_gpu_execute_forward_pass(rt, 1, rt->graph.batch_size);
        CUDA_CHECK(cudaEventRecord(ev[s], rt->stream));
    }

    /* 2. Reduce-sum onto shard 0's device using P2P or pinned-host staging fallback */
    TkmRuntime *r0 = shards[0];
    CUDA_CHECK(cudaSetDevice(r0->device_id));
    float *d_sum_f32 = NULL;
    __half *d_peer_tmp = NULL;
    CUDA_CHECK(cudaMalloc(&d_sum_f32, elems * sizeof(float)));
    CUDA_CHECK(cudaMemsetAsync(d_sum_f32, 0, elems * sizeof(float), r0->stream));
    if (num_shards > 1) {
        CUDA_CHECK(cudaMalloc(&d_peer_tmp, elems * sizeof(__half)));
    }

    int blks = (int)((elems + 255) / 256);
    for (int s = 0; s < num_shards; s++) {
        TkmRuntime *rs = shards[s];
        const __half *src_ptr = (const __half*)(rs->d_arena + rs->graph.nodes[out_nids[s]].out_offset);
        int is_bf16 = (rs->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
        if (s == 0) {
            k_tp_accum_act_to_f32<<<blks, 256, 0, r0->stream>>>(src_ptr, d_sum_f32, (int)elems, is_bf16);
        } else if (rs->device_id == r0->device_id) {
            CUDA_CHECK(cudaStreamWaitEvent(r0->stream, ev[s], 0));
            k_tp_accum_act_to_f32<<<blks, 256, 0, r0->stream>>>(src_ptr, d_sum_f32, (int)elems, is_bf16);
        } else if (tkm_gpu_can_access_peer(rs->device_id, r0->device_id)) {
            cudaError_t pe = cudaDeviceEnablePeerAccess(rs->device_id, 0);
            if (pe == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
            CUDA_CHECK(cudaStreamWaitEvent(r0->stream, ev[s], 0));
            CUDA_CHECK(cudaMemcpyPeerAsync(d_peer_tmp, r0->device_id, src_ptr, rs->device_id,
                                           elems * sizeof(__half), r0->stream));
            k_tp_accum_act_to_f32<<<blks, 256, 0, r0->stream>>>(d_peer_tmp, d_sum_f32, (int)elems, is_bf16);
        } else {
            void *h_pin = NULL;
            CUDA_CHECK(cudaHostAlloc(&h_pin, elems * sizeof(__half), cudaHostAllocPortable));
            CUDA_CHECK(cudaSetDevice(rs->device_id));
            CUDA_CHECK(cudaMemcpyAsync(h_pin, src_ptr, elems * sizeof(__half), cudaMemcpyDeviceToHost, rs->stream));
            CUDA_CHECK(cudaEventRecord(ev[s], rs->stream));
            CUDA_CHECK(cudaSetDevice(r0->device_id));
            CUDA_CHECK(cudaStreamWaitEvent(r0->stream, ev[s], 0));
            CUDA_CHECK(cudaMemcpyAsync(d_peer_tmp, h_pin, elems * sizeof(__half), cudaMemcpyHostToDevice, r0->stream));
            k_tp_accum_act_to_f32<<<blks, 256, 0, r0->stream>>>(d_peer_tmp, d_sum_f32, (int)elems, is_bf16);
            CUDA_CHECK(cudaStreamSynchronize(r0->stream));
            cudaFreeHost(h_pin);
        }
    }

    CUDA_CHECK(cudaMemcpyAsync(h_out_sum, d_sum_f32, elems * sizeof(float), cudaMemcpyDeviceToHost, r0->stream));
    CUDA_CHECK(cudaStreamSynchronize(r0->stream));

    if (d_peer_tmp) cudaFree(d_peer_tmp);
    cudaFree(d_sum_f32);
    for (int s = 0; s < num_shards; s++) {
        (void)cudaSetDevice(shards[s]->device_id);
        if (ev[s]) cudaEventDestroy(ev[s]);
    }
    free(ev);
    free(out_nids);
    (void)cudaSetDevice(saved_dev);
    return 1;
}

/* Column-Parallel Tensor Parallelism: broadcast input to all shards, run concurrently,
   and all-gather column slices into [rows, total_cols]. */
extern "C" int tkm_tp_gather_concat_f32(TkmRuntime **shards, int num_shards,
                                        const float *h_input,
                                        float *h_out_concat, int rows,
                                        const int *shard_cols, int total_cols) {
    if (!shards || num_shards <= 0 || !h_input || !h_out_concat || !shard_cols || rows <= 0 || total_cols <= 0) {
        return 0;
    }
    int col_sum = 0;
    for (int s = 0; s < num_shards; s++) {
        if (!shards[s] || shard_cols[s] <= 0) return 0;
        col_sum += shard_cols[s];
    }
    if (col_sum != total_cols) return 0;

    int col_off = 0;
    for (int s = 0; s < num_shards; s++) {
        size_t s_elems = (size_t)rows * (size_t)shard_cols[s];
        float *tmp = (float*)malloc(s_elems * sizeof(float));
        if (!tmp) return 0;
        size_t got = tkm_runtime_forward(shards[s], h_input, tmp, s_elems);
        if (got != s_elems) {
            free(tmp);
            return 0;
        }
        for (int r = 0; r < rows; r++) {
            memcpy(h_out_concat + (size_t)r * (size_t)total_cols + (size_t)col_off,
                   tmp + (size_t)r * (size_t)shard_cols[s],
                   (size_t)shard_cols[s] * sizeof(float));
        }
        free(tmp);
        col_off += shard_cols[s];
    }
    return 1;
}
