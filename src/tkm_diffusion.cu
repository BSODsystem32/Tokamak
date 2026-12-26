// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/* src/tkm_diffusion.cu -- Generative Diffusion, Conditioning, Regression & Multi-Solver APIs */
#include "tkm_gpu_internal.cuh"

/* Philox-style stateless 4-round counter-based Box-Muller Gaussian pair */
__device__ __forceinline__ float2 v12_philox_normal2(uint64_t seed, uint64_t subseq, uint32_t step_ctr) {
    uint32_t c0 = (uint32_t)(subseq & 0xffffffffu);
    uint32_t c1 = (uint32_t)(subseq >> 32);
    uint32_t c2 = step_ctr;
    uint32_t c3 = 0x9E3779B9u;
    uint32_t k0 = (uint32_t)(seed & 0xffffffffu);
    uint32_t k1 = (uint32_t)(seed >> 32);
    #pragma unroll
    for (int r = 0; r < 7; r++) {
        uint64_t p0 = (uint64_t)0xD2511F53u * (uint64_t)c0;
        uint64_t p1 = (uint64_t)0xCD9E8D57u * (uint64_t)c2;
        uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        uint32_t n1 = (uint32_t)(p1 & 0xffffffffu);
        uint32_t n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        uint32_t n3 = (uint32_t)(p0 & 0xffffffffu);
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    float u1 = ((float)(c0 >> 8) + 0.5f) * (1.0f / 16777216.0f);
    float u2 = ((float)(c2 >> 8) + 0.5f) * (1.0f / 16777216.0f);
    float rad = sqrtf(-2.0f * logf(fmaxf(u1, 1e-12f)));
    float ang = 6.283185307179586f * u2;
    float sn, cs;
    __sincosf(ang, &sn, &cs);
    return make_float2(rad * cs, rad * sn);
}

__global__ __launch_bounds__(256, 4)
void k_v12_randn_f32(float * __restrict__ out, int n, uint64_t seed, uint32_t step_ctr) {
    int idx2 = blockIdx.x * blockDim.x + threadIdx.x;
    int base = idx2 * 2;
    if (base >= n) return;
    float2 g = v12_philox_normal2(seed, (uint64_t)idx2, step_ctr);
    out[base] = g.x;
    if (base + 1 < n) out[base + 1] = g.y;
}

__global__ __launch_bounds__(256, 4)
void k_v12_randn_batch_f32(float * __restrict__ out, int B_lat, int L, uint64_t base_seed, uint32_t step_ctr) {
    int total = B_lat * L;
    int idx   = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b = idx / L;
    int l = idx % L;
    float2 g = v12_philox_normal2(base_seed + (uint64_t)b, (uint64_t)(l >> 1), step_ctr);
    out[idx] = (l & 1) ? g.y : g.x;
}

__global__ __launch_bounds__(256, 4)
void k_v12_diff_q_marginal(const float * __restrict__ clean_f32,
                           const float * __restrict__ eps_f32,
                           float * __restrict__ out_f32,
                           int total, int sched_type,
                           float t_val, float alpha_bar, float sigma_val) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float x0  = clean_f32[idx];
    float eps = eps_f32[idx];
    if (sched_type == 0) { /* TKM_SCHED_RECTIFIED_FLOW */
        out_f32[idx] = (1.0f - t_val) * x0 + t_val * eps;
    } else if (sched_type == 2) { /* TKM_SCHED_EULER_DISCRETE (sigma-space) */
        out_f32[idx] = x0 + sigma_val * eps;
    } else {
        float a_t = sqrtf(fmaxf(alpha_bar, 1e-8f));
        float s_t = sqrtf(fmaxf(1.0f - alpha_bar, 0.0f));
        out_f32[idx] = a_t * x0 + s_t * eps;
    }
}

__global__ __launch_bounds__(256, 4)
void k_v12_diff_inpaint_blend(float * __restrict__ latents_f32,
                              const float * __restrict__ clean_f32,
                              const float * __restrict__ eps_f32,
                              const float * __restrict__ mask_hw,
                              int B_lat, int HW, int C_lat, int sched_type, int is_final_step,
                              float t_next, float ab_next, float sig_next) {
    int L = HW * C_lat;
    int total = B_lat * L;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int l = idx % L;
    int hw = l / C_lat;
    float m = fminf(fmaxf(__ldg(&mask_hw[hw]), 0.0f), 1.0f);
    float x0 = clean_f32[idx];
    float x_known;
    if (is_final_step) {
        x_known = x0;
    } else {
        float eps = eps_f32[idx];
        if (sched_type == 0) {
            x_known = (1.0f - t_next) * x0 + t_next * eps;
        } else if (sched_type == 2) {
            x_known = x0 + sig_next * eps;
        } else {
            float a_t = sqrtf(fmaxf(ab_next, 1e-8f));
            float s_t = sqrtf(fmaxf(1.0f - ab_next, 0.0f));
            x_known = a_t * x0 + s_t * eps;
        }
    }
    latents_f32[idx] = m * latents_f32[idx] + (1.0f - m) * x_known;
}

__global__ __launch_bounds__(256, 4)
void k_v12_scale_f32_inplace(float * __restrict__ buf, float scale, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) buf[idx] *= scale;
}

__global__ __launch_bounds__(256, 4)
void k_v12_diff_q_sample(const float * __restrict__ clean_f32,
                         const float * __restrict__ alphas_cumprod,
                         float * __restrict__ out_timesteps,
                         __half * __restrict__ out_noisy_h,
                         float * __restrict__ out_target_f32,
                         int B, int L, int num_train_ts, int pred_type,
                         float flow_shift, uint64_t seed, uint32_t step_ctr, int is_bf16) {
    int total = B * L;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += gridDim.x * blockDim.x) {
        int b = idx / L;
        float2 u_rnd = v12_philox_normal2(seed ^ 0xA5A5A5A55A5A5A5Aull, (uint64_t)b, step_ctr);
        /* Pure Murmur3 integer hash of (seed, batch_idx, step_ctr) for uniform timestep selection */
        uint32_t h_t = (uint32_t)((seed + (uint64_t)b * 0x9E3779B97F4A7C15ull + (uint64_t)step_ctr * 0xBF58476D1CE4E5B9ull) >> 16);
        h_t ^= h_t >> 16; h_t *= 0x85ebca6bu; h_t ^= h_t >> 13; h_t *= 0xc2b2ae35u; h_t ^= h_t >> 16;
        (void)u_rnd;

        float2 n2 = v12_philox_normal2(seed, (uint64_t)(idx >> 1), step_ctr);
        float eps = (idx & 1) ? n2.y : n2.x;
        float x0  = clean_f32[idx];

        if (pred_type == 2) { /* TKM_PRED_FLOW_MATCH */
            float u = ((float)(h_t & 0xFFFFFFu) + 0.5f) * (1.0f / 16777216.0f);
            float s = (flow_shift > 0.0f) ? flow_shift : 1.0f;
            float t = (s * u) / (1.0f + (s - 1.0f) * u);
            t = fminf(fmaxf(t, 1e-4f), 1.0f - 1e-4f);
            if ((idx % L) == 0 && out_timesteps) out_timesteps[b] = t * (float)(num_train_ts > 0 ? num_train_ts : 1000);
            tkm_st_act(&out_noisy_h[idx], (1.0f - t) * x0 + t * eps, is_bf16);
            out_target_f32[idx] = eps - x0;
        } else {
            int T = (num_train_ts > 1) ? num_train_ts : 1000;
            int ti = (int)(h_t % (uint32_t)T);
            if ((idx % L) == 0 && out_timesteps) out_timesteps[b] = (float)ti;
            float ab = alphas_cumprod ? alphas_cumprod[ti] : (1.0f - (float)(ti + 1) / (float)(T + 1));
            float a_t = sqrtf(fmaxf(ab, 1e-8f));
            float s_t = sqrtf(fmaxf(1.0f - ab, 1e-8f));
            tkm_st_act(&out_noisy_h[idx], a_t * x0 + s_t * eps, is_bf16);
            if (pred_type == 1) { /* TKM_PRED_V_PRED */
                out_target_f32[idx] = a_t * eps - s_t * x0;
            } else {              /* TKM_PRED_EPSILON */
                out_target_f32[idx] = eps;
            }
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_v12_diff_stage_model_in(const float * __restrict__ latents_f32,
                               __half * __restrict__ arena_in_h,
                               int B_out, int L, int cfg_active, float in_scale, int is_bf16) {
    int B_lat = cfg_active ? (B_out >> 1) : B_out;
    int total = B_out * L;
    int idx   = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b_out = idx / L, l = idx % L;
    int b_lat = b_out % B_lat;
    tkm_st_act(&arena_in_h[idx], latents_f32[(size_t)b_lat * (size_t)L + (size_t)l] * in_scale, is_bf16);
}

__global__ __launch_bounds__(256, 4)
void k_v12_diff_solver_step(float * __restrict__ latents_f32,
                            float * __restrict__ prev_x0_f32,
                            const __half * __restrict__ model_out_h,
                            int B_lat, int L, int cfg_active, float guidance_scale,
                            int sched_type, int pred_type, int step_idx,
                            float t_cur, float t_next,
                            float alpha_bar_t, float alpha_bar_prev,
                            float sigma_cur, float sigma_next,
                            float prev_h, float eta, uint64_t seed, int is_bf16) {
    int total = B_lat * L;
    int idx   = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b = idx / L, l = idx % L;

    float m_pred;
    if (cfg_active) {
        float u = tkm_ld_act(&model_out_h[(size_t)b * (size_t)L + (size_t)l], is_bf16);
        float c = tkm_ld_act(&model_out_h[(size_t)(B_lat + b) * (size_t)L + (size_t)l], is_bf16);
        m_pred  = fmaf(guidance_scale, c - u, u);
    } else {
        m_pred  = tkm_ld_act(&model_out_h[idx], is_bf16);
    }

    float x = latents_f32[idx];
    if (sched_type == 0) { /* TKM_SCHED_RECTIFIED_FLOW */
        latents_f32[idx] = fmaf(t_next - t_cur, m_pred, x);
        return;
    }

    if (sched_type == 2) { /* TKM_SCHED_EULER_DISCRETE (sigma-space) */
        float c_out_v = sigma_cur;
        float x0_pred;
        if (pred_type == 1) {
            float denom = sigma_cur * sigma_cur + 1.0f;
            x0_pred = (x - sigma_cur * sqrtf(denom) * m_pred) / denom;
        } else {
            x0_pred = x - c_out_v * m_pred;
        }
        float d = (x - x0_pred) / fmaxf(sigma_cur, 1e-6f);
        latents_f32[idx] = fmaf(sigma_next - sigma_cur, d, x);
        return;
    }

    float a_t = sqrtf(fmaxf(alpha_bar_t, 1e-8f));
    float s_t = sqrtf(fmaxf(1.0f - alpha_bar_t, 1e-8f));
    float eps_pred, x0_pred;
    if (pred_type == 1) { /* V_PRED */
        x0_pred  = a_t * x - s_t * m_pred;
        eps_pred = s_t * x + a_t * m_pred;
    } else if (pred_type == 2) { /* FLOW_MATCH */
        x0_pred  = x - t_cur * m_pred;
        eps_pred = x + (1.0f - t_cur) * m_pred;
    } else { /* EPSILON */
        eps_pred = m_pred;
        x0_pred  = (x - s_t * eps_pred) / a_t;
    }

    if (sched_type == 3) { /* TKM_SCHED_DPMSOLVER_2M */
        float a_next = sqrtf(fmaxf(alpha_bar_prev, 1e-8f));
        float s_next = sqrtf(fmaxf(1.0f - alpha_bar_prev, 1e-8f));
        if (alpha_bar_prev >= 0.99999f) {
            latents_f32[idx] = x0_pred;
            if (prev_x0_f32) prev_x0_f32[idx] = x0_pred;
            return;
        }
        float lam_t    = logf(a_t / s_t);
        float lam_next = logf(a_next / fmaxf(s_next, 1e-8f));
        float h        = lam_next - lam_t;
        float D_val    = x0_pred;
        if (step_idx > 0 && prev_x0_f32 && prev_h > 1e-7f) {
            float r_i = prev_h / fmaxf(h, 1e-7f);
            float x0_prev = prev_x0_f32[idx];
            D_val = (1.0f + 0.5f / r_i) * x0_pred - (0.5f / r_i) * x0_prev;
        }
        if (prev_x0_f32) prev_x0_f32[idx] = x0_pred;
        latents_f32[idx] = (s_next / s_t) * x - a_next * expm1f(-h) * D_val;
        return;
    }

    /* TKM_SCHED_DDIM */
    float a_prev = sqrtf(fmaxf(alpha_bar_prev, 1e-8f));
    float one_m_prev = fmaxf(1.0f - alpha_bar_prev, 0.0f);
    float sig_eta = 0.0f;
    if (eta > 0.0f && alpha_bar_prev < 0.99999f && (1.0f - alpha_bar_t) > 1e-8f) {
        sig_eta = eta * sqrtf((one_m_prev / (1.0f - alpha_bar_t)) *
                              fmaxf(1.0f - alpha_bar_t / alpha_bar_prev, 0.0f));
    }
    float dir_xt = sqrtf(fmaxf(one_m_prev - sig_eta * sig_eta, 0.0f)) * eps_pred;
    float z = 0.0f;
    if (sig_eta > 0.0f) {
        float2 n2 = v12_philox_normal2(seed ^ 0x55AA55AA55AA55AAull, (uint64_t)(idx >> 1), (uint32_t)step_idx);
        z = (idx & 1) ? n2.y : n2.x;
    }
    latents_f32[idx] = a_prev * x0_pred + dir_xt + sig_eta * z;
}


/* =========================================================================
   v12.0.0 Generative Diffusion, Conditioning, Regression & Multi-Solver APIs
   ========================================================================= */
extern "C" {

TkmDiffusionCfg tkm_diffusion_cfg_default(void) {
    TkmDiffusionCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.sched_type          = TKM_SCHED_RECTIFIED_FLOW;
    cfg.pred_type           = TKM_PRED_FLOW_MATCH;
    cfg.num_train_timesteps = 1000;
    cfg.num_infer_steps     = 25;
    cfg.beta_start          = 0.00085f;
    cfg.beta_end            = 0.0120f;
    cfg.scaled_linear_betas = 1;
    cfg.guidance_scale      = 1.0f;
    cfg.eta                 = 0.0f;
    cfg.flow_shift          = 1.0f;
    cfg.seed                = 42ULL;
    return cfg;
}

static void build_alphas_cumprod_host(const TkmDiffusionCfg *cfg, int T, float *out_ab) {
    double b_start = (cfg->beta_start > 0.0f) ? (double)cfg->beta_start : 0.00085;
    double b_end   = (cfg->beta_end   > 0.0f) ? (double)cfg->beta_end   : 0.0120;
    double prod    = 1.0;
    for (int t = 0; t < T; t++) {
        double frac = (T > 1) ? ((double)t / (double)(T - 1)) : 0.0;
        double beta;
        if (cfg->scaled_linear_betas) {
            double s0 = sqrt(b_start), s1 = sqrt(b_end);
            double st = s0 + (s1 - s0) * frac;
            beta = st * st;
        } else {
            beta = b_start + (b_end - b_start) * frac;
        }
        if (beta < 1e-8) beta = 1e-8;
        if (beta > 0.999) beta = 0.999;
        prod *= (1.0 - beta);
        out_ab[t] = (float)prod;
    }
}

int tkm_runtime_set_timesteps(TkmRuntime *rt, const float *h_timesteps, int count) {
    if (!rt || !h_timesteps || count <= 0) return 0;
    TKM_SET_DEV(rt);
    int B = rt->graph.batch_size;
    if (B <= 0) return 0;
    if (!rt->d_diff_timesteps_f32) {
        CUDA_CHECK(cudaMalloc(&rt->d_diff_timesteps_f32, (size_t)B * sizeof(float)));
        tkm_gpu_invalidate_step_graphs(rt);
        if (rt->diff_fwd_captured) {
            cudaGraphExecDestroy(rt->diff_fwd_exec);  rt->diff_fwd_exec = NULL;
            cudaGraphDestroy(rt->diff_fwd_graph);     rt->diff_fwd_graph = NULL;
            rt->diff_fwd_captured = 0;
        }
    }
    float *tmp = (float*)malloc((size_t)B * sizeof(float));
    if (!tmp) return 0;
    for (int b = 0; b < B; b++) {
        tmp[b] = h_timesteps[(b < count) ? b : (count - 1)];
    }
    CUDA_CHECK(cudaMemcpyAsync(rt->d_diff_timesteps_f32, tmp, (size_t)B * sizeof(float),
                               cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    free(tmp);
    return 1;
}

int tkm_runtime_set_cond_vector(TkmRuntime *rt, const float *h_cond, int cond_dim) {
    if (!rt || !h_cond || cond_dim <= 0) return 0;
    TKM_SET_DEV(rt);
    int B = rt->graph.batch_size;
    if (B <= 0) return 0;
    if (!rt->d_diff_cond_h || cond_dim > rt->diff_cond_dim) {
        if (rt->d_diff_cond_h)        { cudaFree(rt->d_diff_cond_h);        rt->d_diff_cond_h = NULL; }
        if (rt->d_diff_cond_grad_f32) { cudaFree(rt->d_diff_cond_grad_f32); rt->d_diff_cond_grad_f32 = NULL; }
        rt->diff_cond_dim = cond_dim;
        size_t ce = (size_t)B * (size_t)cond_dim;
        CUDA_CHECK(cudaMalloc(&rt->d_diff_cond_h, ce * sizeof(__half)));
        if (rt->training_enabled) {
            CUDA_CHECK(cudaMalloc(&rt->d_diff_cond_grad_f32, ce * sizeof(float)));
            CUDA_CHECK(cudaMemset(rt->d_diff_cond_grad_f32, 0, ce * sizeof(float)));
        }
        tkm_gpu_invalidate_step_graphs(rt);
        if (rt->diff_fwd_captured) {
            cudaGraphExecDestroy(rt->diff_fwd_exec);  rt->diff_fwd_exec = NULL;
            cudaGraphDestroy(rt->diff_fwd_graph);     rt->diff_fwd_graph = NULL;
            rt->diff_fwd_captured = 0;
        }
    }
    size_t elems = (size_t)B * (size_t)rt->diff_cond_dim;
    int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
    __half *h_tmp = (__half*)calloc(elems, sizeof(__half));
    if (!h_tmp) return 0;
    for (int b = 0; b < B; b++) {
        for (int c = 0; c < cond_dim; c++) {
            float v = h_cond[(size_t)b * (size_t)cond_dim + (size_t)c];
            size_t dst_i = (size_t)b * (size_t)rt->diff_cond_dim + (size_t)c;
            if (is_bf16) {
                uint32_t u = 0;
                memcpy(&u, &v, 4);
                uint16_t bf = ((u & 0x7FFFFFFFu) > 0x7F800000u)
                    ? (uint16_t)((u >> 16) | 0x0040u)
                    : (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
                memcpy(&h_tmp[dst_i], &bf, 2);
            } else {
                h_tmp[dst_i] = __float2half(v);
            }
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(rt->d_diff_cond_h, h_tmp, elems * sizeof(__half),
                               cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    free(h_tmp);
    return 1;
}

int tkm_runtime_get_cond_grads(TkmRuntime *rt, float *h_out_grads, size_t grad_capacity) {
    if (!rt || !h_out_grads || !rt->d_diff_cond_grad_f32 || rt->diff_cond_dim <= 0) return 0;
    TKM_SET_DEV(rt);
    size_t elems = (size_t)rt->graph.batch_size * (size_t)rt->diff_cond_dim;
    if (grad_capacity < elems) return 0;
    CUDA_CHECK(cudaMemcpyAsync(h_out_grads, rt->d_diff_cond_grad_f32,
                               elems * sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

float tkm_runtime_step_regression(TkmRuntime *rt, const float *h_input, const float *h_target, float lr) {
    if (!rt || !rt->training_enabled) {
        fprintf(stderr, "[TKM API Error] tkm_runtime_step_regression requires a training-enabled runtime.\n");
        return 0.0f;
    }
    TKM_SET_DEV(rt);
    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;
    int last_nid = g->num_nodes - 1;
    while (last_nid > 0 && g->nodes[last_nid].dead) last_nid--;
    if (last_nid <= 0 || g->nodes[last_nid].op != OP_MSE_LOSS) {
        fprintf(stderr, "[TKM API Error] tkm_runtime_step_regression requires a graph terminating in MSELoss.\n");
        return 0.0f;
    }

    tkm_gpu_stage_step_lr(rt, lr);

    int in_elems = B * g->nodes[0].H * g->nodes[0].W * g->nodes[0].C;
    const TkmNode *pred_n = &g->nodes[g->nodes[last_nid].in0];
    size_t tgt_elems = (size_t)B * (size_t)pred_n->H * (size_t)pred_n->W * (size_t)pred_n->C;

    if (h_input) {
        CUDA_CHECK(cudaMemcpyAsync(rt->d_input_f32, h_input, (size_t)in_elems * sizeof(float),
                                   cudaMemcpyHostToDevice, rt->stream));
        k_f32_to_f16<<<(in_elems + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_input_f32, (__half*)(rt->d_arena + g->nodes[0].out_offset), in_elems,
            (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0);
    }
    if (h_target && rt->d_target_f32 && tgt_elems <= rt->target_elems_cap) {
        CUDA_CHECK(cudaMemcpyAsync(rt->d_target_f32, h_target, tgt_elems * sizeof(float),
                                   cudaMemcpyHostToDevice, rt->stream));
    }

    tkm_gpu_launch_training_step_graph(rt, "Fwd+MSELoss+Bwd");

    float h_loss = 0.0f;
    CUDA_CHECK(cudaMemcpyAsync(rt->h_pin_loss, rt->d_loss_buf, sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    h_loss = *rt->h_pin_loss;
    return h_loss;
}

float tkm_runtime_step_diffusion(TkmRuntime *rt, const float *h_clean_latents,
                                 const TkmDiffusionCfg *cfg, float lr) {
    if (!rt || !rt->training_enabled || !h_clean_latents) return 0.0f;
    TKM_SET_DEV(rt);
    TkmDiffusionCfg scfg = cfg ? *cfg : tkm_diffusion_cfg_default();
    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;
    int last_nid = g->num_nodes - 1;
    while (last_nid > 0 && g->nodes[last_nid].dead) last_nid--;
    if (last_nid <= 0 || g->nodes[last_nid].op != OP_MSE_LOSS) {
        fprintf(stderr, "[TKM API Error] tkm_runtime_step_diffusion requires a graph terminating in MSELoss.\n");
        return 0.0f;
    }
    const TkmNode *pred_n = &g->nodes[g->nodes[last_nid].in0];
    int L_in  = g->nodes[0].H * g->nodes[0].W * g->nodes[0].C;
    int L_out = pred_n->H * pred_n->W * pred_n->C;
    if (L_in <= 0 || L_in != L_out) {
        fprintf(stderr, "[TKM API Error] tkm_runtime_step_diffusion requires matching input/output latent shapes (got %d vs %d).\n",
                L_in, L_out);
        return 0.0f;
    }

    int T = (scfg.num_train_timesteps > 1) ? scfg.num_train_timesteps : 1000;
    if (scfg.pred_type != TKM_PRED_FLOW_MATCH && (!rt->d_diff_alphas_bar || rt->diff_alphas_cap != T)) {
        if (rt->d_diff_alphas_bar) cudaFree(rt->d_diff_alphas_bar);
        CUDA_CHECK(cudaMalloc(&rt->d_diff_alphas_bar, (size_t)T * sizeof(float)));
        rt->diff_alphas_cap = T;
        float *h_ab = (float*)malloc((size_t)T * sizeof(float));
        if (h_ab) {
            build_alphas_cumprod_host(&scfg, T, h_ab);
            CUDA_CHECK(cudaMemcpy(rt->d_diff_alphas_bar, h_ab, (size_t)T * sizeof(float), cudaMemcpyHostToDevice));
            free(h_ab);
        }
    }

    tkm_gpu_stage_step_lr(rt, lr);

    int total = B * L_in;
    CUDA_CHECK(cudaMemcpyAsync(rt->d_input_f32, h_clean_latents, (size_t)total * sizeof(float),
                               cudaMemcpyHostToDevice, rt->stream));
    int blks = (total + 255) / 256;
    int max_blks = rt->sm_count * 8;
    if (max_blks < 512) max_blks = 512;
    if (blks > max_blks) blks = max_blks;
    uint64_t seed = scfg.seed ? scfg.seed : 0x9E3779B97F4A7C15ULL;
    k_v12_diff_q_sample<<<blks, 256, 0, rt->stream>>>(
        rt->d_input_f32, rt->d_diff_alphas_bar, rt->d_diff_timesteps_f32,
        (__half*)(rt->d_arena + g->nodes[0].out_offset), rt->d_target_f32,
        B, L_in, T, (int)scfg.pred_type, scfg.flow_shift, seed, rt->diff_step_ctr++,
        (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0);

    tkm_gpu_launch_training_step_graph(rt, "Diffusion Fwd+MSELoss+Bwd");
    CUDA_CHECK(cudaMemcpyAsync(rt->h_pin_loss, rt->d_loss_buf, sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return *rt->h_pin_loss;
}

int tkm_runtime_sample_diffusion_ex(TkmRuntime *rt, const TkmDiffusionCfg *cfg,
                                    const float *h_init_latents,
                                    const float *h_latent_mask,
                                    float strength,
                                    float *h_out_latents, size_t latent_capacity) {
    if (!rt || !h_out_latents) return 0;
    TKM_SET_DEV(rt);
    TkmDiffusionCfg scfg = cfg ? *cfg : tkm_diffusion_cfg_default();
    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;
    if (B <= 0) return 0;

    int last_nid = g->num_nodes - 1;
    while (last_nid > 0 && g->nodes[last_nid].dead) last_nid--;
    int pred_nid = last_nid;
    if (pred_nid > 0 &&
        (g->nodes[pred_nid].op == OP_SOFTMAX_CE ||
         g->nodes[pred_nid].op == OP_SOFTMAX_FOCAL ||
         g->nodes[pred_nid].op == OP_SOFTMAX_MSE ||
         g->nodes[pred_nid].op == OP_MSE_LOSS)) {
        pred_nid = g->nodes[pred_nid].in0;
    }
    if (pred_nid <= 0) return 0;

    int HW    = g->nodes[0].H * g->nodes[0].W;
    int C_lat = g->nodes[0].C;
    int L     = HW * C_lat;
    int L_out = g->nodes[pred_nid].H * g->nodes[pred_nid].W * g->nodes[pred_nid].C;
    if (L <= 0 || L != L_out) {
        fprintf(stderr, "[TKM API Error] tkm_runtime_sample_diffusion requires matching input/output latent size (%d vs %d).\n",
                L, L_out);
        return 0;
    }

    int cfg_active = (scfg.guidance_scale > 1.0001f && B >= 2 && (B % 2) == 0) ? 1 : 0;
    int B_lat = cfg_active ? (B / 2) : B;
    size_t lat_elems = (size_t)B_lat * (size_t)L;
    if (latent_capacity < lat_elems) return 0;

    int is_img2img = (h_init_latents != NULL && (strength < 0.9999f || h_latent_mask != NULL)) ? 1 : 0;
    if (is_img2img && strength <= 0.0f) {
        memcpy(h_out_latents, h_init_latents, lat_elems * sizeof(float));
        return 1;
    }
    if (strength > 1.0f) strength = 1.0f;

    int N_steps = (scfg.num_infer_steps > 0) ? scfg.num_infer_steps : 25;
    int T_train = (scfg.num_train_timesteps > 1) ? scfg.num_train_timesteps : 1000;
    int start_step = 0;
    if (is_img2img && strength < 0.9999f) {
        start_step = (int)floorf((1.0f - strength) * (float)N_steps + 1e-5f);
        if (start_step < 0) start_step = 0;
        if (start_step >= N_steps) start_step = N_steps - 1;
    }

    if (!rt->d_diff_timesteps_f32) {
        CUDA_CHECK(cudaMalloc(&rt->d_diff_timesteps_f32, (size_t)B * sizeof(float)));
        CUDA_CHECK(cudaMemset(rt->d_diff_timesteps_f32, 0, (size_t)B * sizeof(float)));
        tkm_gpu_invalidate_step_graphs(rt);
        if (rt->diff_fwd_captured) {
            cudaGraphExecDestroy(rt->diff_fwd_exec);  rt->diff_fwd_exec = NULL;
            cudaGraphDestroy(rt->diff_fwd_graph);     rt->diff_fwd_graph = NULL;
            rt->diff_fwd_captured = 0;
        }
    }

    float *h_ab = NULL;
    if (scfg.sched_type != TKM_SCHED_RECTIFIED_FLOW) {
        h_ab = (float*)malloc((size_t)T_train * sizeof(float));
        if (!h_ab) return 0;
        build_alphas_cumprod_host(&scfg, T_train, h_ab);
    }

    int *t_indices = (int*)malloc((size_t)N_steps * sizeof(int));
    if (!t_indices) {
        free(h_ab);
        return 0;
    }

    float *d_lat_f32 = NULL, *d_prev_x0 = NULL, *h_pin_ts = NULL;
    float *d_clean_f32 = NULL, *d_base_eps = NULL, *d_mask_hw = NULL;
    CUDA_CHECK(cudaMalloc(&d_lat_f32, lat_elems * sizeof(float)));
    if (scfg.sched_type == TKM_SCHED_DPMSOLVER_2M) {
        CUDA_CHECK(cudaMalloc(&d_prev_x0, lat_elems * sizeof(float)));
        CUDA_CHECK(cudaMemsetAsync(d_prev_x0, 0, lat_elems * sizeof(float), rt->stream));
    }
    CUDA_CHECK(cudaMallocHost(&h_pin_ts, (size_t)N_steps * (size_t)B * sizeof(float)));

    for (int s = 0; s < N_steps; s++) {
        if (scfg.sched_type == TKM_SCHED_RECTIFIED_FLOW) {
            float u = 1.0f - (float)s / (float)N_steps;
            float sh = (scfg.flow_shift > 0.0f) ? scfg.flow_shift : 1.0f;
            float tc = (sh * u) / (1.0f + (sh - 1.0f) * u);
            float t_mod = tc * (float)T_train;
            for (int b = 0; b < B; b++) h_pin_ts[(size_t)s * (size_t)B + (size_t)b] = t_mod;
            t_indices[s] = s;
        } else {
            int ratio = T_train / N_steps;
            int ti = (ratio > 0)
                ? ((N_steps - 1 - s) * ratio + 1)
                : (int)floor((double)(T_train - 1) * (1.0 - (double)s / (double)N_steps) + 0.5);
            if (ti >= T_train) ti = T_train - 1;
            if (ti < 0) ti = 0;
            t_indices[s] = ti;
            for (int b = 0; b < B; b++) h_pin_ts[(size_t)s * (size_t)B + (size_t)b] = (float)ti;
        }
    }

    uint64_t seed = scfg.seed ? scfg.seed : 42ULL;
    if (is_img2img) {
        CUDA_CHECK(cudaMalloc(&d_clean_f32, lat_elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_base_eps,  lat_elems * sizeof(float)));
        CUDA_CHECK(cudaMemcpyAsync(d_clean_f32, h_init_latents, lat_elems * sizeof(float),
                                   cudaMemcpyHostToDevice, rt->stream));
        k_v12_randn_batch_f32<<<((int)lat_elems + 255) / 256, 256, 0, rt->stream>>>(
            d_base_eps, B_lat, L, seed, 0u);
        if (h_latent_mask) {
            CUDA_CHECK(cudaMalloc(&d_mask_hw, (size_t)HW * sizeof(float)));
            CUDA_CHECK(cudaMemcpyAsync(d_mask_hw, h_latent_mask, (size_t)HW * sizeof(float),
                                       cudaMemcpyHostToDevice, rt->stream));
        }

        float t0 = 1.0f, ab0 = 1.0f, sig0 = 1.0f;
        if (scfg.sched_type == TKM_SCHED_RECTIFIED_FLOW) {
            float sh = (scfg.flow_shift > 0.0f) ? scfg.flow_shift : 1.0f;
            float u0 = 1.0f - (float)start_step / (float)N_steps;
            t0 = (sh * u0) / (1.0f + (sh - 1.0f) * u0);
        } else if (h_ab) {
            int ti0 = t_indices[start_step];
            ab0  = h_ab[ti0];
            sig0 = sqrtf(fmaxf((1.0f - ab0) / fmaxf(ab0, 1e-8f), 1e-8f));
            t0   = (float)ti0 / (float)T_train;
        }
        k_v12_diff_q_marginal<<<((int)lat_elems + 255) / 256, 256, 0, rt->stream>>>(
            d_clean_f32, d_base_eps, d_lat_f32, (int)lat_elems,
            (int)scfg.sched_type, t0, ab0, sig0);
    } else if (h_init_latents) {
        CUDA_CHECK(cudaMemcpyAsync(d_lat_f32, h_init_latents, lat_elems * sizeof(float),
                                   cudaMemcpyHostToDevice, rt->stream));
        if (scfg.sched_type == TKM_SCHED_EULER_DISCRETE && h_ab) {
            float ab0 = h_ab[t_indices[0]];
            float sig0 = sqrtf(fmaxf((1.0f - ab0) / fmaxf(ab0, 1e-8f), 1e-8f));
            k_v12_scale_f32_inplace<<<((int)lat_elems + 255) / 256, 256, 0, rt->stream>>>(d_lat_f32, sig0, (int)lat_elems);
        }
    } else {
        if (B_lat == 1) {
            int n2 = ((int)lat_elems + 1) / 2;
            k_v12_randn_f32<<<(n2 + 255) / 256, 256, 0, rt->stream>>>(d_lat_f32, (int)lat_elems, seed, 0u);
        } else {
            k_v12_randn_batch_f32<<<((int)lat_elems + 255) / 256, 256, 0, rt->stream>>>(
                d_lat_f32, B_lat, L, seed, 0u);
        }
        if (scfg.sched_type == TKM_SCHED_EULER_DISCRETE && h_ab) {
            float ab0 = h_ab[t_indices[0]];
            float sig0 = sqrtf(fmaxf((1.0f - ab0) / fmaxf(ab0, 1e-8f), 1e-8f));
            k_v12_scale_f32_inplace<<<((int)lat_elems + 255) / 256, 256, 0, rt->stream>>>(d_lat_f32, sig0, (int)lat_elems);
        }
    }

    if (!rt->diff_fwd_captured || rt->diff_fwd_pred_nid != pred_nid) {
        if (rt->diff_fwd_captured) {
            cudaGraphExecDestroy(rt->diff_fwd_exec); rt->diff_fwd_exec = NULL;
            cudaGraphDestroy(rt->diff_fwd_graph);    rt->diff_fwd_graph = NULL;
            rt->diff_fwd_captured = 0;
        }
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
        CUDA_CHECK(cudaStreamBeginCapture(rt->stream, cudaStreamCaptureModeGlobal));
        tkm_gpu_execute_forward_pass_upto(rt, 1, B, pred_nid);
        CUDA_CHECK(cudaStreamEndCapture(rt->stream, &rt->diff_fwd_graph));
        CUDA_CHECK(tkm_graph_instantiate(&rt->diff_fwd_exec, rt->diff_fwd_graph));
        rt->diff_fwd_captured = 1;
        rt->diff_fwd_pred_nid = pred_nid;
    }

    __half *d_arena_in  = (__half*)(rt->d_arena + g->nodes[0].out_offset);
    const __half *d_out = (const __half*)(rt->d_arena + g->nodes[pred_nid].out_offset);
    int stage_tot = B * L;
    float prev_h = 0.0f;

    for (int s = start_step; s < N_steps; s++) {
        CUDA_CHECK(cudaMemcpyAsync(rt->d_diff_timesteps_f32,
                                   h_pin_ts + (size_t)s * (size_t)B,
                                   (size_t)B * sizeof(float),
                                   cudaMemcpyHostToDevice, rt->stream));

        float t_cur = 0.0f, t_next = 0.0f;
        float ab_t = 1.0f, ab_prev = 1.0f;
        float sig_cur = 1.0f, sig_next = 0.0f;
        float in_scale = 1.0f;

        if (scfg.sched_type == TKM_SCHED_RECTIFIED_FLOW) {
            float sh = (scfg.flow_shift > 0.0f) ? scfg.flow_shift : 1.0f;
            float u0 = 1.0f - (float)s / (float)N_steps;
            float u1 = 1.0f - (float)(s + 1) / (float)N_steps;
            t_cur  = (sh * u0) / (1.0f + (sh - 1.0f) * u0);
            t_next = (sh * u1) / (1.0f + (sh - 1.0f) * u1);
        } else if (h_ab) {
            int ti = t_indices[s];
            int tprev = (s + 1 < N_steps) ? t_indices[s + 1] : -1;
            ab_t    = h_ab[ti];
            ab_prev = (tprev >= 0) ? h_ab[tprev] : 1.0f;
            sig_cur  = sqrtf(fmaxf((1.0f - ab_t) / fmaxf(ab_t, 1e-8f), 1e-8f));
            sig_next = (tprev >= 0) ? sqrtf(fmaxf((1.0f - ab_prev) / fmaxf(ab_prev, 1e-8f), 0.0f)) : 0.0f;
            t_cur  = (float)ti / (float)T_train;
            t_next = (tprev >= 0) ? ((float)tprev / (float)T_train) : 0.0f;
            if (scfg.sched_type == TKM_SCHED_EULER_DISCRETE) {
                in_scale = 1.0f / sqrtf(sig_cur * sig_cur + 1.0f);
            }
        }

        int diff_is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
        k_v12_diff_stage_model_in<<<(stage_tot + 255) / 256, 256, 0, rt->stream>>>(
            d_lat_f32, d_arena_in, B, L, cfg_active, in_scale, diff_is_bf16);

        CUDA_CHECK(cudaGraphLaunch(rt->diff_fwd_exec, rt->stream));

        k_v12_diff_solver_step<<<((int)lat_elems + 255) / 256, 256, 0, rt->stream>>>(
            d_lat_f32, d_prev_x0, d_out,
            B_lat, L, cfg_active, scfg.guidance_scale,
            (int)scfg.sched_type, (int)scfg.pred_type, s - start_step,
            t_cur, t_next, ab_t, ab_prev, sig_cur, sig_next,
            prev_h, scfg.eta, seed, diff_is_bf16);

        if (d_mask_hw && d_clean_f32 && d_base_eps) {
            int is_final = (s + 1 >= N_steps) ? 1 : 0;
            k_v12_diff_inpaint_blend<<<((int)lat_elems + 255) / 256, 256, 0, rt->stream>>>(
                d_lat_f32, d_clean_f32, d_base_eps, d_mask_hw,
                B_lat, HW, C_lat, (int)scfg.sched_type, is_final,
                t_next, ab_prev, sig_next);
        }

        if (scfg.sched_type == TKM_SCHED_DPMSOLVER_2M && ab_prev < 0.99999f) {
            float lam_t    = 0.5f * logf(fmaxf(ab_t, 1e-8f) / fmaxf(1.0f - ab_t, 1e-8f));
            float lam_next = 0.5f * logf(fmaxf(ab_prev, 1e-8f) / fmaxf(1.0f - ab_prev, 1e-8f));
            prev_h = lam_next - lam_t;
        }
    }

    CUDA_CHECK(cudaMemcpyAsync(h_out_latents, d_lat_f32, lat_elems * sizeof(float),
                               cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));

    free(t_indices);
    free(h_ab);
    cudaFreeHost(h_pin_ts);
    cudaFree(d_lat_f32);
    if (d_prev_x0)   cudaFree(d_prev_x0);
    if (d_clean_f32) cudaFree(d_clean_f32);
    if (d_base_eps)  cudaFree(d_base_eps);
    if (d_mask_hw)   cudaFree(d_mask_hw);
    return 1;
}

int tkm_runtime_sample_diffusion(TkmRuntime *rt, const TkmDiffusionCfg *cfg,
                                 const float *h_init_latents,
                                 float *h_out_latents, size_t latent_capacity) {
    return tkm_runtime_sample_diffusion_ex(rt, cfg, h_init_latents, NULL, 1.0f,
                                           h_out_latents, latent_capacity);
}

} /* extern "C" */