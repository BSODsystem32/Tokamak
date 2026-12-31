// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/* src/tkm_multigpu.cu -- Single-Node Multi-GPU Pipeline & Tensor Parallelism (CUDA 13.3 P2P + Pinned Fallback)
   Note: tkm_pipeline_forward / tkm_pipeline_forward_tokens currently execute a single batch
   sequentially across stages (no micro-batch 1F1B overlap yet). */
#include "tkm_gpu_internal.cuh"

#define MG_CUDA_OK(call)                                                                           \
    do {                                                                                           \
        cudaError_t _e = (call);                                                                   \
        if (_e != cudaSuccess) {                                                                   \
            fprintf(stderr, "[TKM MultiGPU Error] %s failed: %s\n", #call, cudaGetErrorString(_e));\
            goto cleanup;                                                                          \
        }                                                                                          \
    } while (0)

/* Called only after validating every shard. Do not borrow
   storage for mixed-device calls or for aliased gather destinations. */
static bool local_runtimes(TkmRuntime *const *r, int count) {
    if (count < 2) return false;
    for (int i = 1; i < count; ++i) {
        if (r[i]->device_id != r[0]->device_id) return false;
        for (int j = 0; j < i; ++j) if (r[i] == r[j]) return false;
    }
    return true;
}

/* The owning device is current. Publish new capacity only after allocation
   succeeds. A failed growth must leave the previous allocation usable. */
static cudaError_t reserve_local_output(TkmRuntime *rt, size_t elems, float **out) {
    if (!elems || elems > (size_t)INT_MAX) return cudaErrorInvalidValue;
    if (elems > rt->local_capacity) {
        float *next = NULL;
        cudaError_t status = cudaMalloc(&next, elems * sizeof(float));
        if (status != cudaSuccess) return status;
        if (rt->local_output) {
            status = cudaFree(rt->local_output);
            if (status != cudaSuccess) {
                (void)cudaFree(next);
                return status;
            }
        }
        rt->local_output = next;
        rt->local_capacity = elems;
    }
    *out = rt->local_output;
    return cudaSuccess;
}

static void drain_local_streams(TkmRuntime *const *r, int count) {
    (void)cudaSetDevice(r[0]->device_id);
    for (int i = 0; i < count; ++i) (void)cudaStreamSynchronize(r[i]->stream);
}

/* Internal audit seam. Exercise the actual reserve path without exposing
   the runtime layout or a mutable graph to the audit executable. */
extern "C" int tkm_audit_local_buffers(TkmRuntime *rt, int seed, size_t n,
                                        const void **buffer, const void **ready) {
    if (!rt || !buffer || !ready) return 0;
    if (seed) {
        if (rt->local_output || rt->local_capacity || rt->local_ready) return 0;
        float *small = NULL;
        if (reserve_local_output(rt, n, &small) != cudaSuccess || !small ||
            reserve_local_output(rt, (size_t)INT_MAX + 1, &small) != cudaErrorInvalidValue ||
            rt->local_output != small) return 0;
    }
    *buffer = rt->local_output;
    *ready = rt->local_ready;
    return rt->local_capacity == n && (rt->local_output != NULL) == (n != 0);
}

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

/* Each shard covers its own columns of a shared row-major result. */
extern "C" __global__ void k_tp_local_concat(const __half * __restrict__ src,
                                            float * __restrict__ dst,
                                            int n, int width, int stride, int bf16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int row = i / width;
        dst[row * stride + (i - row * width)] = tkm_ld_act(src + i, bf16);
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
        if (oid < 0) goto cleanup;
        pipe->out_nids[i] = oid;

        MG_CUDA_OK(cudaSetDevice(stages[i]->device_id));
        MG_CUDA_OK(cudaEventCreateWithFlags(&pipe->stage_done[i], cudaEventDisableTiming));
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
            goto cleanup;
        }
        size_t bytes = out_elems * sizeof(__half);
        pipe->link_bytes[i] = bytes;

        if (s0->device_id == s1->device_id) {
            pipe->use_p2p[i] = 1;
        } else {
            int can = 0;
            if (cudaDeviceCanAccessPeer(&can, s1->device_id, s0->device_id) == cudaSuccess && can) {
                MG_CUDA_OK(cudaSetDevice(s1->device_id));
                cudaError_t pe = cudaDeviceEnablePeerAccess(s0->device_id, 0);
                if (pe == cudaErrorPeerAccessAlreadyEnabled) {
                    (void)cudaGetLastError();
                    pe = cudaSuccess;
                }
                if (pe == cudaSuccess) {
                    pipe->use_p2p[i] = 1;
                } else {
                    (void)cudaGetLastError();
                }
            }
            if (!pipe->use_p2p[i]) {
                MG_CUDA_OK(cudaHostAlloc(&pipe->h_staging[i], bytes, cudaHostAllocPortable));
            }
        }
    }

    (void)cudaSetDevice(saved_dev);
    return pipe;

cleanup:
    (void)cudaSetDevice(saved_dev);
    tkm_pipeline_free(pipe);
    return NULL;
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
    float *d_out_f32 = NULL;
    size_t ret = 0;

    for (int i = 0; i < pipe->num_stages; i++) {
        TkmRuntime *si = pipe->stages[i];
        MG_CUDA_OK(cudaSetDevice(si->device_id));
        tkm_gpu_execute_forward_pass(si, 1, si->graph.batch_size);

        if (i < last_idx) {
            TkmRuntime *sj = pipe->stages[i + 1];
            const void *src_ptr = si->d_arena + si->graph.nodes[pipe->out_nids[i]].out_offset;
            void       *dst_ptr = sj->d_arena + sj->graph.nodes[0].out_offset;
            size_t      bytes   = pipe->link_bytes[i];

            if (si->device_id == sj->device_id) {
                MG_CUDA_OK(cudaEventRecord(pipe->stage_done[i], si->stream));
                MG_CUDA_OK(cudaStreamWaitEvent(sj->stream, pipe->stage_done[i], 0));
                MG_CUDA_OK(cudaMemcpyAsync(dst_ptr, src_ptr, bytes, cudaMemcpyDeviceToDevice, sj->stream));
            } else if (pipe->use_p2p[i]) {
                MG_CUDA_OK(cudaEventRecord(pipe->stage_done[i], si->stream));
                MG_CUDA_OK(cudaSetDevice(sj->device_id));
                MG_CUDA_OK(cudaStreamWaitEvent(sj->stream, pipe->stage_done[i], 0));
                MG_CUDA_OK(cudaMemcpyPeerAsync(dst_ptr, sj->device_id, src_ptr, si->device_id, bytes, sj->stream));
            } else {
                MG_CUDA_OK(cudaMemcpyAsync(pipe->h_staging[i], src_ptr, bytes, cudaMemcpyDeviceToHost, si->stream));
                MG_CUDA_OK(cudaEventRecord(pipe->stage_done[i], si->stream));
                MG_CUDA_OK(cudaSetDevice(sj->device_id));
                MG_CUDA_OK(cudaStreamWaitEvent(sj->stream, pipe->stage_done[i], 0));
                MG_CUDA_OK(cudaMemcpyAsync(dst_ptr, pipe->h_staging[i], bytes, cudaMemcpyHostToDevice, sj->stream));
            }
        }
    }

    {
        int is_bf16 = (s_last->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
        MG_CUDA_OK(cudaSetDevice(s_last->device_id));
        MG_CUDA_OK(cudaMalloc(&d_out_f32, out_elems * sizeof(float)));
        k_f16_to_f32<<<((int)out_elems + 255) / 256, 256, 0, s_last->stream>>>(
            (const __half*)(s_last->d_arena + n_final->out_offset), d_out_f32, (int)out_elems, is_bf16);
        MG_CUDA_OK(cudaMemcpyAsync(h_output, d_out_f32, out_elems * sizeof(float), cudaMemcpyDeviceToHost, s_last->stream));
        MG_CUDA_OK(cudaStreamSynchronize(s_last->stream));
        ret = out_elems;
    }

cleanup:
    if (d_out_f32) {
        (void)cudaSetDevice(s_last->device_id);
        cudaFree(d_out_f32);
    }
    (void)cudaSetDevice(saved_dev);
    return ret;
}

extern "C" size_t tkm_pipeline_forward(TkmPipelineEngine *pipe,
                                       const float *h_input,
                                       float *h_output,
                                       size_t output_capacity) {
    if (!pipe || !h_input || !h_output || pipe->num_stages <= 0) return 0;
    TkmRuntime *s0 = pipe->stages[0];
    int saved_dev = 0;
    (void)cudaGetDevice(&saved_dev);
    int staged = 0;

    {
        size_t in_elems = (size_t)s0->graph.batch_size * (size_t)s0->graph.nodes[0].H *
                          (size_t)s0->graph.nodes[0].W * (size_t)s0->graph.nodes[0].C;
        if (in_elems == 0 || in_elems > (size_t)INT_MAX) goto cleanup;
        int is_bf16 = (s0->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
        MG_CUDA_OK(cudaSetDevice(s0->device_id));
        MG_CUDA_OK(cudaMemcpyAsync(s0->d_input_f32, h_input, in_elems * sizeof(float),
                                   cudaMemcpyHostToDevice, s0->stream));
        k_f32_to_f16<<<(int)((in_elems + 255) / 256), 256, 0, s0->stream>>>(
            s0->d_input_f32, (__half*)(s0->d_arena + s0->graph.nodes[0].out_offset), (int)in_elems, is_bf16);
        staged = 1;
    }

cleanup:
    (void)cudaSetDevice(saved_dev);
    return staged ? pipeline_execute_stages(pipe, h_output, output_capacity) : 0;
}

extern "C" size_t tkm_pipeline_forward_tokens(TkmPipelineEngine *pipe,
                                              const int32_t *h_tokens,
                                              float *h_output,
                                              size_t output_capacity) {
    if (!pipe || !h_tokens || !h_output || pipe->num_stages <= 0) return 0;
    TkmRuntime *s0 = pipe->stages[0];
    int saved_dev = 0;
    (void)cudaGetDevice(&saved_dev);
    int staged = 0;

    {
        size_t tok_elems = (size_t)s0->graph.batch_size * s0->graph.nodes[0].H * s0->graph.nodes[0].W;
        MG_CUDA_OK(cudaSetDevice(s0->device_id));
        MG_CUDA_OK(cudaMemcpyAsync(s0->d_tokens_i32, h_tokens, tok_elems * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, s0->stream));
        staged = 1;
    }

cleanup:
    (void)cudaSetDevice(saved_dev);
    return staged ? pipeline_execute_stages(pipe, h_output, output_capacity) : 0;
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

struct LocalSum {
    const __half *src[4];
    int bf16[4];
};

/* Keep the original FP32 accumulation order, including the initial zero. */
extern "C" __global__ void k_tp_local_sum(LocalSum in, int count, float *dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float total = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s)
            if (s < count) total = __fadd_rn(total, tkm_ld_act(in.src[s] + i, in.bf16[s]));
        dst[i] = total;
    }
}

/* Only share the host upload when every graph consumes the same
   number of floats. Keep the general path for other shapes. */
static size_t local_tp_input(TkmRuntime **shards, int count, int rows,
                                 const int *widths, int total_cols) {
    if (!local_runtimes(shards, count) || (size_t)rows * total_cols > INT_MAX) return 0;
    size_t elems = 0;
    int remaining = widths ? total_cols : 0;
    for (int i = 0; i < count; ++i) {
        const TkmGraph *g = &shards[i]->graph;
        const TkmNode *in = g->nodes;
        size_t n = (size_t)g->batch_size * in->H * in->W * in->C;
        if (!n || n > INT_MAX || (i && n != elems)) return 0;
        if (widths) {
            if (widths[i] > remaining) return 0;
            remaining -= widths[i];
        }
        elems = n;
    }
    return remaining ? 0 : elems;
}

/* Gather receives one input. Sum may also share an upload when every
   input pointer matches, or upload different contents on each stream. */
static int run_local_tp(TkmRuntime **shards, int count, const int *out_nids,
                        const float *input, const float *const *inputs, size_t n,
                        float *output, int rows,
                        const int *widths, int total_cols) {
    TkmRuntime *owner = shards[0];
    size_t total = (size_t)rows * total_cols;
    float *dst = NULL;
    int col = 0;
    bool shared = inputs == NULL;
    LocalSum sum = {};
    MG_CUDA_OK(cudaSetDevice(owner->device_id));
    MG_CUDA_OK(reserve_local_output(owner, total, &dst));
    for (int s = 0; s < count; ++s) {
        if (!shards[s]->local_ready) {
            cudaEvent_t ready = NULL;
            MG_CUDA_OK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
            shards[s]->local_ready = ready;
        }
    }
    if (shared) {
        MG_CUDA_OK(cudaMemcpyAsync(owner->d_input_f32, input, n * sizeof(float),
                                   cudaMemcpyHostToDevice, owner->stream));
        MG_CUDA_OK(cudaEventRecord(owner->local_ready, owner->stream));
    }
    for (int s = 0; s < count; ++s) {
        TkmRuntime *rt = shards[s];
        int bf16 = rt->compute_dtype == TKM_DTYPE_BF16;
        if (!shared) {
            MG_CUDA_OK(cudaMemcpyAsync(rt->d_input_f32, inputs[s], n * sizeof(float),
                                       cudaMemcpyHostToDevice, rt->stream));
        } else if (s) {
            MG_CUDA_OK(cudaStreamWaitEvent(rt->stream, owner->local_ready, 0));
        }
        k_f32_to_f16<<<(int)((n + 255) / 256), 256, 0, rt->stream>>>(
            shared ? owner->d_input_f32 : rt->d_input_f32,
            (__half*)(rt->d_arena + rt->graph.nodes[0].out_offset), (int)n, bf16);
        MG_CUDA_OK(cudaPeekAtLastError());
        tkm_gpu_execute_forward_pass(rt, 1, rt->graph.batch_size);
        const __half *src = (const __half*)(rt->d_arena + rt->graph.nodes[out_nids[s]].out_offset);
        if (widths) {
            size_t len = (size_t)rows * widths[s];
            k_tp_local_concat<<<(int)((len + 255) / 256), 256, 0, rt->stream>>>(
                src, dst + col, (int)len, widths[s], total_cols, bf16);
            MG_CUDA_OK(cudaPeekAtLastError());
            col += widths[s];
        } else {
            sum.src[s] = src;
            sum.bf16[s] = bf16;
        }
        if (s) MG_CUDA_OK(cudaEventRecord(rt->local_ready, rt->stream));
    }
    for (int s = 1; s < count; ++s)
        MG_CUDA_OK(cudaStreamWaitEvent(owner->stream, shards[s]->local_ready, 0));
    if (!widths) {
        k_tp_local_sum<<<(int)((total + 255) / 256), 256, 0, owner->stream>>>(sum, count, dst, (int)total);
        MG_CUDA_OK(cudaPeekAtLastError());
    }
    MG_CUDA_OK(cudaMemcpyAsync(output, dst, total * sizeof(float),
                               cudaMemcpyDeviceToHost, owner->stream));
    MG_CUDA_OK(cudaStreamSynchronize(owner->stream));
    return 1;
cleanup:
    drain_local_streams(shards, count);
    return 0;
}

/* Row-Parallel Tensor Parallelism: run each shard concurrently on its device/stream,
   then reduce-sum all shard outputs onto shard[0] via P2P / pinned staging + GPU reduction. */
extern "C" int tkm_tp_allreduce_sum_f32(TkmRuntime **shards, int num_shards,
                                        const float *const *h_inputs,
                                        float *h_out_sum, size_t elems) {
    if (!shards || num_shards <= 0 || !h_inputs || !h_out_sum || elems == 0) return 0;
    int saved_dev = 0;
    (void)cudaGetDevice(&saved_dev);

    int ok = 0;
    cudaEvent_t *ev = (cudaEvent_t*)calloc((size_t)num_shards, sizeof(cudaEvent_t));
    int *out_nids = (int*)calloc((size_t)num_shards, sizeof(int));
    float *d_sum_f32 = NULL;
    __half *d_peer_tmp = NULL;
    void *h_pin = NULL;
    if (!ev || !out_nids) goto cleanup;

    /* 0. Validate every shard & verify output element count matches elems (prevents OOB GPU reads) */
    for (int s = 0; s < num_shards; s++) {
        TkmRuntime *rt = shards[s];
        if (!rt || !h_inputs[s]) goto cleanup;
        int oid = find_last_live_node(&rt->graph);
        if (oid < 0) goto cleanup;
        const TkmNode *n_out = &rt->graph.nodes[oid];
        size_t shard_elems = (size_t)rt->graph.batch_size * n_out->H * n_out->W * n_out->C;
        if (shard_elems != elems) {
            fprintf(stderr, "[TKM MultiGPU Error] TP allreduce shard %d output elems (%zu) != elems (%zu).\n",
                    s, shard_elems, elems);
            goto cleanup;
        }
        out_nids[s] = oid;
    }

    if (num_shards <= 4 && elems <= INT_MAX) {
        size_t n = local_tp_input(shards, num_shards, 1, NULL, (int)elems);
        bool shared = true;
        for (int s = 1; s < num_shards; ++s)
            if (h_inputs[s] != h_inputs[0]) shared = false;
        // Larger independent uploads can outweigh the saved launches.
        // Bound both sides of that path to 128 KiB per shard in FP32.
        const size_t limit = 32768;
        if (n && (shared || (n <= limit && elems <= limit))) {
            ok = run_local_tp(shards, num_shards, out_nids, h_inputs[0],
                              shared ? NULL : h_inputs, n, h_out_sum, 1, NULL, (int)elems);
            goto cleanup;
        }
    }

    /* 1. Launch all shards concurrently on their respective devices & non-blocking streams */
    for (int s = 0; s < num_shards; s++) {
        TkmRuntime *rt = shards[s];
        MG_CUDA_OK(cudaSetDevice(rt->device_id));
        MG_CUDA_OK(cudaEventCreateWithFlags(&ev[s], cudaEventDisableTiming));
        size_t in_elems = (size_t)rt->graph.batch_size * (size_t)rt->graph.nodes[0].H *
                          (size_t)rt->graph.nodes[0].W * (size_t)rt->graph.nodes[0].C;
        if (in_elems == 0 || in_elems > (size_t)INT_MAX) goto cleanup;
        int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
        MG_CUDA_OK(cudaMemcpyAsync(rt->d_input_f32, h_inputs[s], in_elems * sizeof(float),
                                   cudaMemcpyHostToDevice, rt->stream));
        k_f32_to_f16<<<(int)((in_elems + 255) / 256), 256, 0, rt->stream>>>(
            rt->d_input_f32, (__half*)(rt->d_arena + rt->graph.nodes[0].out_offset), (int)in_elems, is_bf16);
        tkm_gpu_execute_forward_pass(rt, 1, rt->graph.batch_size);
        MG_CUDA_OK(cudaEventRecord(ev[s], rt->stream));
    }

    /* 2. Reduce-sum onto shard 0's device using P2P or a single pre-allocated pinned-host buffer */
    {
        TkmRuntime *r0 = shards[0];
        MG_CUDA_OK(cudaSetDevice(r0->device_id));
        MG_CUDA_OK(cudaMalloc(&d_sum_f32, elems * sizeof(float)));
        MG_CUDA_OK(cudaMemsetAsync(d_sum_f32, 0, elems * sizeof(float), r0->stream));
        if (num_shards > 1) {
            MG_CUDA_OK(cudaMalloc(&d_peer_tmp, elems * sizeof(__half)));
        }

        int blks = (int)((elems + 255) / 256);
        for (int s = 0; s < num_shards; s++) {
            TkmRuntime *rs = shards[s];
            const __half *src_ptr = (const __half*)(rs->d_arena + rs->graph.nodes[out_nids[s]].out_offset);
            int is_bf16 = (rs->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
            if (s == 0) {
                k_tp_accum_act_to_f32<<<blks, 256, 0, r0->stream>>>(src_ptr, d_sum_f32, (int)elems, is_bf16);
            } else if (rs->device_id == r0->device_id) {
                MG_CUDA_OK(cudaStreamWaitEvent(r0->stream, ev[s], 0));
                k_tp_accum_act_to_f32<<<blks, 256, 0, r0->stream>>>(src_ptr, d_sum_f32, (int)elems, is_bf16);
            } else if (tkm_gpu_can_access_peer(rs->device_id, r0->device_id)) {
                cudaError_t pe = cudaDeviceEnablePeerAccess(rs->device_id, 0);
                if (pe == cudaErrorPeerAccessAlreadyEnabled) { (void)cudaGetLastError(); pe = cudaSuccess; }
                MG_CUDA_OK(pe);
                MG_CUDA_OK(cudaStreamWaitEvent(r0->stream, ev[s], 0));
                MG_CUDA_OK(cudaMemcpyPeerAsync(d_peer_tmp, r0->device_id, src_ptr, rs->device_id,
                                               elems * sizeof(__half), r0->stream));
                k_tp_accum_act_to_f32<<<blks, 256, 0, r0->stream>>>(d_peer_tmp, d_sum_f32, (int)elems, is_bf16);
            } else {
                if (!h_pin) {
                    MG_CUDA_OK(cudaHostAlloc(&h_pin, elems * sizeof(__half), cudaHostAllocPortable));
                }
                MG_CUDA_OK(cudaSetDevice(rs->device_id));
                MG_CUDA_OK(cudaMemcpyAsync(h_pin, src_ptr, elems * sizeof(__half), cudaMemcpyDeviceToHost, rs->stream));
                MG_CUDA_OK(cudaEventRecord(ev[s], rs->stream));
                MG_CUDA_OK(cudaSetDevice(r0->device_id));
                MG_CUDA_OK(cudaStreamWaitEvent(r0->stream, ev[s], 0));
                MG_CUDA_OK(cudaMemcpyAsync(d_peer_tmp, h_pin, elems * sizeof(__half), cudaMemcpyHostToDevice, r0->stream));
                k_tp_accum_act_to_f32<<<blks, 256, 0, r0->stream>>>(d_peer_tmp, d_sum_f32, (int)elems, is_bf16);
                MG_CUDA_OK(cudaStreamSynchronize(r0->stream));
            }
        }

        MG_CUDA_OK(cudaMemcpyAsync(h_out_sum, d_sum_f32, elems * sizeof(float), cudaMemcpyDeviceToHost, r0->stream));
        MG_CUDA_OK(cudaStreamSynchronize(r0->stream));
        ok = 1;
    }

cleanup:
    if (shards && h_pin) {
        for (int s = 0; s < num_shards; s++) {
            if (shards[s]) {
                (void)cudaSetDevice(shards[s]->device_id);
                (void)cudaStreamSynchronize(shards[s]->stream);
            }
        }
    }
    if (h_pin) cudaFreeHost(h_pin);
    if (shards && shards[0]) {
        (void)cudaSetDevice(shards[0]->device_id);
        if (d_peer_tmp) cudaFree(d_peer_tmp);
        if (d_sum_f32)  cudaFree(d_sum_f32);
    }
    if (ev) {
        for (int s = 0; s < num_shards; s++) {
            if (ev[s] && shards && shards[s]) {
                (void)cudaSetDevice(shards[s]->device_id);
                cudaEventDestroy(ev[s]);
            }
        }
        free(ev);
    }
    free(out_nids);
    (void)cudaSetDevice(saved_dev);
    return ok;
}

/* Column-Parallel Tensor Parallelism: broadcast input to all shards, launch concurrently
   across shard devices/streams, and all-gather column slices into [rows, total_cols]. */
extern "C" int tkm_tp_gather_concat_f32(TkmRuntime **shards, int num_shards,
                                        const float *h_input,
                                        float *h_out_concat, int rows,
                                        const int *shard_cols, int total_cols) {
    if (!shards || num_shards <= 0 || !h_input || !h_out_concat || !shard_cols || rows <= 0 || total_cols <= 0) {
        return 0;
    }
    int saved_dev = 0;
    (void)cudaGetDevice(&saved_dev);

    int ok = 0;
    int col_sum = 0;
    size_t max_shard_elems = 0;
    int *out_nids = (int*)calloc((size_t)num_shards, sizeof(int));
    float **d_out_f32 = (float**)calloc((size_t)num_shards, sizeof(float*));
    float *tmp = NULL;
    if (!out_nids || !d_out_f32) goto cleanup;

    for (int s = 0; s < num_shards; s++) {
        if (!shards[s] || shard_cols[s] <= 0) goto cleanup;
        int oid = find_last_live_node(&shards[s]->graph);
        if (oid < 0) goto cleanup;
        const TkmNode *n_out = &shards[s]->graph.nodes[oid];
        size_t s_elems = (size_t)rows * (size_t)shard_cols[s];
        size_t shard_elems = (size_t)shards[s]->graph.batch_size * n_out->H * n_out->W * n_out->C;
        if (shard_elems != s_elems) goto cleanup;
        out_nids[s] = oid;
        if (s_elems > max_shard_elems) max_shard_elems = s_elems;
        col_sum += shard_cols[s];
    }
    if (col_sum != total_cols) goto cleanup;

    {
        size_t n = local_tp_input(shards, num_shards, rows, shard_cols, total_cols);
        if (n) {
            ok = run_local_tp(shards, num_shards, out_nids, h_input, NULL, n,
                              h_out_concat, rows, shard_cols, total_cols);
            goto cleanup;
        }
    }

    tmp = (float*)malloc(max_shard_elems * sizeof(float));
    if (!tmp) goto cleanup;

    /* 1. Launch all shards concurrently on their respective devices & streams */
    for (int s = 0; s < num_shards; s++) {
        TkmRuntime *rt = shards[s];
        size_t s_elems = (size_t)rows * (size_t)shard_cols[s];
        size_t in_elems = (size_t)rt->graph.batch_size * (size_t)rt->graph.nodes[0].H *
                          (size_t)rt->graph.nodes[0].W * (size_t)rt->graph.nodes[0].C;
        if (in_elems == 0 || in_elems > (size_t)INT_MAX || s_elems > (size_t)INT_MAX) goto cleanup;
        int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
        MG_CUDA_OK(cudaSetDevice(rt->device_id));
        MG_CUDA_OK(cudaMalloc(&d_out_f32[s], s_elems * sizeof(float)));
        MG_CUDA_OK(cudaMemcpyAsync(rt->d_input_f32, h_input, in_elems * sizeof(float),
                                   cudaMemcpyHostToDevice, rt->stream));
        k_f32_to_f16<<<(int)((in_elems + 255) / 256), 256, 0, rt->stream>>>(
            rt->d_input_f32, (__half*)(rt->d_arena + rt->graph.nodes[0].out_offset), (int)in_elems, is_bf16);
        tkm_gpu_execute_forward_pass(rt, 1, rt->graph.batch_size);
        k_f16_to_f32<<<(int)((s_elems + 255) / 256), 256, 0, rt->stream>>>(
            (const __half*)(rt->d_arena + rt->graph.nodes[out_nids[s]].out_offset),
            d_out_f32[s], (int)s_elems, is_bf16);
    }

    /* 2. Collect each shard's output into h_out_concat using a single reusable host buffer */
    {
        int col_off = 0;
        for (int s = 0; s < num_shards; s++) {
            TkmRuntime *rt = shards[s];
            size_t s_elems = (size_t)rows * (size_t)shard_cols[s];
            MG_CUDA_OK(cudaSetDevice(rt->device_id));
            MG_CUDA_OK(cudaMemcpyAsync(tmp, d_out_f32[s], s_elems * sizeof(float),
                                       cudaMemcpyDeviceToHost, rt->stream));
            MG_CUDA_OK(cudaStreamSynchronize(rt->stream));
            for (int r = 0; r < rows; r++) {
                memcpy(h_out_concat + (size_t)r * (size_t)total_cols + (size_t)col_off,
                       tmp + (size_t)r * (size_t)shard_cols[s],
                       (size_t)shard_cols[s] * sizeof(float));
            }
            col_off += shard_cols[s];
        }
        ok = 1;
    }

cleanup:
    free(tmp);
    if (d_out_f32) {
        for (int s = 0; s < num_shards; s++) {
            if (d_out_f32[s] && shards && shards[s]) {
                (void)cudaSetDevice(shards[s]->device_id);
                cudaFree(d_out_f32[s]);
            }
        }
        free(d_out_f32);
    }
    free(out_nids);
    (void)cudaSetDevice(saved_dev);
    return ok;
}
