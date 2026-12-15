// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

#ifndef TKM_SAMPLING_HELPERS_CUH
#define TKM_SAMPLING_HELPERS_CUH

#include "tkm_gpu_internal.cuh"

__device__ __forceinline__ uint32_t sample_flt_to_ord(float x) {
    if (x == 0.0f) x = 0.0f;
    uint32_t b = __float_as_uint(x);
    return (b & 0x80000000u) ? (~b) : (b | 0x80000000u);
}

__device__ __forceinline__ float sample_ord_to_flt(uint32_t o) {
    uint32_t b = (o & 0x80000000u) ? (o & 0x7FFFFFFFu) : (~o);
    return __uint_as_float(b);
}

__device__ __forceinline__ float sample_cta_fsum_256(float v, float *s_red) {
    for (int m = 16; m >= 1; m >>= 1) v += __shfl_xor_sync(0xffffffff, v, m);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) s_red[wid] = v;
    __syncthreads();
    float tot = (threadIdx.x < 8) ? s_red[threadIdx.x] : 0.0f;
    if (wid == 0) {
        for (int m = 4; m >= 1; m >>= 1) tot += __shfl_xor_sync(0xffffffff, tot, m);
        if (lane == 0) s_red[0] = tot;
    }
    __syncthreads();
    float res = s_red[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ int sample_cta_isum_256(int v, int32_t *s_red) {
    for (int m = 16; m >= 1; m >>= 1) v += __shfl_xor_sync(0xffffffff, v, m);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) s_red[wid] = v;
    __syncthreads();
    int tot = (threadIdx.x < 8) ? s_red[threadIdx.x] : 0;
    if (wid == 0) {
        for (int m = 4; m >= 1; m >>= 1) tot += __shfl_xor_sync(0xffffffff, tot, m);
        if (lane == 0) s_red[0] = tot;
    }
    __syncthreads();
    int res = s_red[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ int sample_find_nth_eq_256(const float *ws_b, int V, uint32_t target_ord,
                                                      uint32_t filter_ord, int filter_max_v, int need_eq,
                                                      int32_t *s_idx, int32_t *s_red) {
    if (need_eq <= 0) return -1;
    int running = 0;
    int result = V - 1;
    int tid = threadIdx.x;
    for (int base = 0; base < V; base += 256) {
        int v = base + tid;
        int match = 0;
        if (v < V && ws_b[v] > -3.0e38f) {
            uint32_t o = sample_flt_to_ord(ws_b[v]);
            int in_f = (o > filter_ord) || (o == filter_ord && v <= filter_max_v);
            if (in_f && o == target_ord) match = 1;
        }
        int csum = sample_cta_isum_256(match, s_red);
        if (running + csum >= need_eq) {
            s_idx[tid] = match;
            __syncthreads();
            if (tid == 0) {
                int acc = running;
                int picked = V - 1;
                for (int k = 0; k < 256; k++) {
                    acc += s_idx[k];
                    if (acc >= need_eq) { picked = base + k; break; }
                }
                s_red[0] = picked;
            }
            __syncthreads();
            result = s_red[0];
            __syncthreads();
            break;
        }
        running += csum;
    }
    return result;
}

__device__ __forceinline__ void sample_prepare_logits_256(float *ws_b, const TkmSampleCfg &cfg,
                                                          const int32_t *hist_ptr, int hist_len,
                                                          int V, int max_seq_len,
                                                          const uint32_t *d_bitmask, int mask_active,
                                                          float *s_val, int32_t *s_idx, int32_t *s_recent,
                                                          int32_t *s_i8,
                                                          float *out_gmin, float *out_gmax,
                                                          int32_t *out_gargmax, int32_t *out_unmasked) {
    int tid = threadIdx.x;
    if (hist_ptr && hist_len > 0 && cfg.repeat_last_n > 0 &&
        cfg.repetition_penalty > 0.0f && fabsf(cfg.repetition_penalty - 1.0f) > 1e-6f) {
        int win = cfg.repeat_last_n;
        if (win > 256) win = 256;
        if (win > hist_len) win = hist_len;
        const int32_t *hist_b = hist_ptr + (hist_len - win);
        if (tid < win) s_recent[tid] = hist_b[tid];
        __syncthreads();
        if (tid < win) {
            int32_t tok = s_recent[tid];
            if (tok >= 0 && tok < V) {
                int dup = 0;
                for (int j = 0; j < tid; j++) {
                    if (s_recent[j] == tok) { dup = 1; break; }
                }
                if (!dup) {
                    float sc = ws_b[tok];
                    float pen = cfg.repetition_penalty;
                    ws_b[tok] = (sc < 0.0f) ? (sc * pen) : (sc / pen);
                }
            }
        }
        __syncthreads();
    }

    if (mask_active && d_bitmask) {
        for (int v = tid; v < V; v += 256) {
            uint32_t word = __ldg(&d_bitmask[v >> 5]);
            if (((word >> (v & 31)) & 1u) == 0u) ws_b[v] = -3.402823466e+38f;
        }
        __syncthreads();
    }

    float lmax = -3.402823466e+38f;
    float lmin =  3.402823466e+38f;
    int32_t lidx = 0;
    int lcnt = 0;
    for (int v = tid; v < V; v += 256) {
        float x = ws_b[v];
        if (x > lmax || (x == lmax && v < lidx)) { lmax = x; lidx = v; }
        if (x > -3.0e38f) {
            if (x < lmin) lmin = x;
            lcnt++;
        }
    }
    int unmasked_cnt = sample_cta_isum_256(lcnt, s_i8);
    s_val[tid] = lmax;
    s_idx[tid] = lidx;
    __syncthreads();
    for (int stride = 128; stride >= 1; stride >>= 1) {
        if (tid < stride) {
            float rv = s_val[tid + stride];
            int32_t ri = s_idx[tid + stride];
            if (rv > s_val[tid] || (rv == s_val[tid] && ri < s_idx[tid])) {
                s_val[tid] = rv;
                s_idx[tid] = ri;
            }
        }
        __syncthreads();
    }
    *out_gmax = s_val[0];
    *out_gargmax = s_idx[0];
    __syncthreads();

    s_val[tid] = lmin;
    __syncthreads();
    for (int stride = 128; stride >= 1; stride >>= 1) {
        if (tid < stride && s_val[tid + stride] < s_val[tid]) {
            s_val[tid] = s_val[tid + stride];
        }
        __syncthreads();
    }
    *out_gmin = s_val[0];
    *out_unmasked = unmasked_cnt;
    __syncthreads();
}

__device__ __forceinline__ float sample_compute_topk_topp_256(
    const float *ws_b, const TkmSampleCfg &cfg, int V, int unmasked_cnt,
    float gmin, float gmax, float inv_temp,
    int32_t *s_idx, float *s_f8, int32_t *s_i8,
    uint32_t *out_tau_k, int *out_tie_k, uint32_t *out_tau_p, int *out_tie_p) {
    int tid = threadIdx.x;
    uint32_t ord_min = sample_flt_to_ord(gmin);
    uint32_t ord_max = sample_flt_to_ord(gmax);

    uint32_t tau_k_ord = ord_min;
    int max_tie_k_v = V - 1;
    int K = (cfg.top_k > 0 && cfg.top_k < unmasked_cnt) ? cfg.top_k : unmasked_cnt;
    if (K < unmasked_cnt) {
        uint32_t lo = ord_min, hi = ord_max;
        while (lo < hi) {
            uint32_t mid = lo + ((hi - lo + 1u) >> 1);
            int lc = 0;
            for (int v = tid; v < V; v += 256) {
                float x = ws_b[v];
                if (x > -3.0e38f && sample_flt_to_ord(x) >= mid) lc++;
            }
            int tc = sample_cta_isum_256(lc, s_i8);
            if (tc >= K) lo = mid;
            else hi = mid - 1u;
        }
        tau_k_ord = lo;
        int l_strict = 0;
        for (int v = tid; v < V; v += 256) {
            float x = ws_b[v];
            if (x > -3.0e38f && sample_flt_to_ord(x) > tau_k_ord) l_strict++;
        }
        int strict_cnt = sample_cta_isum_256(l_strict, s_i8);
        int need_eq = K - strict_cnt;
        max_tie_k_v = sample_find_nth_eq_256(ws_b, V, tau_k_ord, ord_min, V - 1, need_eq, s_idx, s_i8);
    }

    uint32_t tau_p_ord = tau_k_ord;
    int max_tie_p_v = max_tie_k_v;
    if (cfg.top_p > 0.0f && cfg.top_p < 1.0f) {
        float l_ksum = 0.0f;
        for (int v = tid; v < V; v += 256) {
            float x = ws_b[v];
            if (x > -3.0e38f) {
                uint32_t o = sample_flt_to_ord(x);
                if ((o > tau_k_ord) || (o == tau_k_ord && v <= max_tie_k_v)) {
                    l_ksum += expf((x - gmax) * inv_temp);
                }
            }
        }
        float topk_sum = sample_cta_fsum_256(l_ksum, s_f8);
        float target_p = cfg.top_p * topk_sum;

        uint32_t lo = tau_k_ord, hi = ord_max;
        while (lo < hi) {
            uint32_t mid = lo + ((hi - lo + 1u) >> 1);
            float lm = 0.0f;
            for (int v = tid; v < V; v += 256) {
                float x = ws_b[v];
                if (x > -3.0e38f) {
                    uint32_t o = sample_flt_to_ord(x);
                    int in_k = (o > tau_k_ord) || (o == tau_k_ord && v <= max_tie_k_v);
                    if (in_k && o >= mid) lm += expf((x - gmax) * inv_temp);
                }
            }
            float mass = sample_cta_fsum_256(lm, s_f8);
            if (mass >= target_p) lo = mid;
            else hi = mid - 1u;
        }
        tau_p_ord = lo;

        float l_strict_m = 0.0f;
        for (int v = tid; v < V; v += 256) {
            float x = ws_b[v];
            if (x > -3.0e38f) {
                uint32_t o = sample_flt_to_ord(x);
                int in_k = (o > tau_k_ord) || (o == tau_k_ord && v <= max_tie_k_v);
                if (in_k && o > tau_p_ord) l_strict_m += expf((x - gmax) * inv_temp);
            }
        }
        float strict_mass = sample_cta_fsum_256(l_strict_m, s_f8);
        float p_tie = expf((sample_ord_to_flt(tau_p_ord) - gmax) * inv_temp);
        int need_p_eq = 1;
        if (target_p > strict_mass && p_tie > 0.0f) {
            need_p_eq = (int)ceilf((target_p - strict_mass) / p_tie - 1e-6f);
            if (need_p_eq < 1) need_p_eq = 1;
        } else if (strict_mass >= target_p) {
            need_p_eq = 0;
        }
        max_tie_p_v = sample_find_nth_eq_256(ws_b, V, tau_p_ord, tau_k_ord, max_tie_k_v, need_p_eq, s_idx, s_i8);
    }

    float l_fsum = 0.0f;
    for (int v = tid; v < V; v += 256) {
        float x = ws_b[v];
        if (x > -3.0e38f) {
            uint32_t o = sample_flt_to_ord(x);
            int in_k = (o > tau_k_ord) || (o == tau_k_ord && v <= max_tie_k_v);
            int in_p = (o > tau_p_ord) || (o == tau_p_ord && v <= max_tie_p_v);
            if (in_k && in_p) l_fsum += expf((x - gmax) * inv_temp);
        }
    }
    float final_sum = sample_cta_fsum_256(l_fsum, s_f8);
    *out_tau_k = tau_k_ord;
    *out_tie_k = max_tie_k_v;
    *out_tau_p = tau_p_ord;
    *out_tie_p = max_tie_p_v;
    return final_sum;
}

__device__ __forceinline__ int32_t sample_from_filtered_cdf_256(
    const float *ws_b, int V, float gmax, float inv_temp, float cdf_sum, float u,
    uint32_t tau_k_ord, int max_tie_k_v, uint32_t tau_p_ord, int max_tie_p_v,
    int exclude_tok, int32_t fallback_tok,
    float *s_val, int32_t *s_idx, float *s_f8, int32_t *s_i8) {
    int tid = threadIdx.x;
    if (cdf_sum <= 0.0f) return fallback_tok;
    float thresh = u * cdf_sum;
    float running_cdf = 0.0f;
    int32_t chosen = fallback_tok;
    int32_t last_active = fallback_tok;

    for (int base = 0; base < V; base += 256) {
        int v = base + tid;
        float p = 0.0f;
        int act = 0;
        if (v < V && v != exclude_tok) {
            float x = ws_b[v];
            if (x > -3.0e38f) {
                uint32_t o = sample_flt_to_ord(x);
                int in_k = (o > tau_k_ord) || (o == tau_k_ord && v <= max_tie_k_v);
                int in_p = (o > tau_p_ord) || (o == tau_p_ord && v <= max_tie_p_v);
                if (in_k && in_p) {
                    p = expf((x - gmax) * inv_temp);
                    act = (p > 0.0f) ? 1 : 0;
                }
            }
        }
        float csum = sample_cta_fsum_256(p, s_f8);
        if (csum > 0.0f && running_cdf + csum > thresh) {
            s_val[tid] = p;
            s_idx[tid] = act;
            __syncthreads();
            if (tid == 0) {
                float acc = running_cdf;
                int32_t picked = last_active;
                for (int k = 0; k < 256; k++) {
                    if (s_idx[k]) {
                        picked = base + k;
                        acc += s_val[k];
                        if (acc > thresh) break;
                    }
                }
                s_i8[0] = picked;
            }
            __syncthreads();
            chosen = s_i8[0];
            __syncthreads();
            break;
        }
        if (csum > 0.0f) {
            s_idx[tid] = act ? v : -1;
            __syncthreads();
            if (tid == 0) {
                for (int k = 255; k >= 0; k--) {
                    if (s_idx[k] >= 0) { s_i8[0] = s_idx[k]; break; }
                }
            }
            __syncthreads();
            last_active = s_i8[0];
            __syncthreads();
            chosen = last_active;
        }
        running_cdf += csum;
    }
    return chosen;
}

#endif /* TKM_SAMPLING_HELPERS_CUH */
