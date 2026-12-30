// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

#ifndef TKM_SAMPLING_HELPERS_CUH
#define TKM_SAMPLING_HELPERS_CUH

#include "tkm.h"
#include <cuda_runtime.h>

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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    v = __reduce_add_sync(0xffffffffu, v);
#else
    for (int m = 16; m >= 1; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
#endif
    if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = v;
    __syncthreads();
    // Give all eight warps a copy of the integer totals. Finish reading
    // before a later reduction can overwrite the shared buffer.
    int total = s_red[threadIdx.x & 7];
    __syncthreads();
    for (int m = 4; m >= 1; m >>= 1) total += __shfl_xor_sync(0xffffffffu, total, m);
    return total;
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

/* The 256-thread samplers reduce the range, argmax and count together.
   A smaller token id wins tied maxima. No float sums are reassociated. */
template<int STEP>
__device__ __forceinline__ void sample_range_warp(float &lo, float &hi, int &id, int &count) {
    #pragma unroll
    for (int step = STEP; step; step >>= 1) {
        const float other_hi = __shfl_xor_sync(0xffffffffu, hi, step);
        const int other_id = __shfl_xor_sync(0xffffffffu, id, step);
        if (other_hi > hi || (other_hi == hi && other_id < id)) {
            hi = other_hi;
            id = other_id;
        }
        lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, step));
        count += __shfl_xor_sync(0xffffffffu, count, step);
    }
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
    sample_range_warp<16>(lmin, lmax, lidx, lcnt);
    if ((tid & 31) == 0) {
        int w = tid >> 5;
        s_val[w] = lmax;
        s_val[8 + w] = lmin;
        s_idx[w] = lidx;
        s_i8[w] = lcnt;
    }
    __syncthreads();
    // Eight warp leaders published their results. Reduce copies in each
    // group of eight lanes so the full mask remains valid for every warp.
    int w = tid & 7;
    lmax = s_val[w];
    lmin = s_val[8 + w];
    lidx = s_idx[w];
    lcnt = s_i8[w];
    __syncthreads();
    sample_range_warp<4>(lmin, lmax, lidx, lcnt);
    *out_gmax = lmax;
    *out_gargmax = lidx;
    *out_gmin = lmin;
    *out_unmasked = lcnt;
}

/* Higher ordered logit wins. On ties prefer the smaller token index.
   A zero key represents a masked/padded lane, below every valid logit. */
__device__ __forceinline__ unsigned long long sample_rank_key(float x, int token) {
    return x > -3.0e38f ? ((unsigned long long)sample_flt_to_ord(x) << 32) | ~(unsigned)token : 0;
}

__device__ __forceinline__ unsigned long long sample_bitonic_pass(
    unsigned long long x, int step, int ascending) {
    unsigned long long y = __shfl_xor_sync(0xffffffffu, x, step);
    bool take_min = ((threadIdx.x & step) != 0) != (ascending != 0);
    return take_min ? (x < y ? x : y) : (x > y ? x : y);
}

/* Each warp retains a descending list in registers. Merge the eight
   sorted lists in warp zero, using the sampler's existing 256 indices. */
__device__ __forceinline__ void sample_warp_top32(const float *ws, int V, int K,
    int32_t *indices, uint32_t &threshold, int &tie) {
    int tid = threadIdx.x, lane = tid & 31;
    unsigned long long best = 0;
    for (int base = tid - lane; base < V; base += 256) {
        int v = base + lane;
        unsigned long long x = v < V ? sample_rank_key(ws[v], v) : 0;
        unsigned long long kth = __shfl_sync(0xffffffffu, best, K - 1);
        if (!__any_sync(0xffffffffu, x > kth)) continue;
        /* All lanes, including tail padding, execute the same shuffles.
           Sort the new batch ascending, then merge opposite halves. */
        #pragma unroll
        for (int width = 2; width <= 32; width <<= 1) {
            #pragma unroll
            for (int step = width >> 1; step; step >>= 1)
                x = sample_bitonic_pass(x, step, (lane & width) == 0);
        }
        best = best > x ? best : x;
        #pragma unroll
        for (int step = 16; step; step >>= 1) best = sample_bitonic_pass(best, step, 0);
    }
    indices[tid] = (int)~(unsigned)best;
    __syncthreads();
    if (tid < 32) {
        for (int w = 1; w < 8; ++w) {
            int v = indices[w * 32 + 31 - lane];
            unsigned long long x = v >= 0 ? sample_rank_key(ws[v],v) : 0;
            best = best > x ? best : x;
            #pragma unroll
            for (int step = 16; step; step >>= 1) best = sample_bitonic_pass(best, step, 0);
        }
        indices[lane] = (int)~(unsigned)best;
    }
    __syncthreads();
    tie = indices[K-1];
    threshold = sample_flt_to_ord(ws[tie]);
    __syncthreads();
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
/* Resolve five bits of the ordered threshold per pass. Each warp owns
   one shared histogram. Exactly one matching lane updates each bucket,
   and every lane synchronizes before the next batch reuses the row. */
__device__ __forceinline__ uint32_t sample_radix_threshold(
        const float *ws, int V, int &rank, uint32_t lo, uint32_t hi, int32_t *bins) {
    int lane = threadIdx.x & 31, base = threadIdx.x - lane;
    const unsigned all = 0xffffffffu;
    int shift = (31 - __clz(lo ^ hi)) / 5 * 5;
    uint32_t prefix = lo & (~31u << shift);
    for (; shift >= 0; shift -= 5) {
        bins[threadIdx.x] = 0;
        __syncwarp();
        for (int row = base; row < V; row += 256) {
            int i = row + lane;
            float x = i < V ? ws[i] : -3.402823466e+38f;
            uint32_t key = sample_flt_to_ord(x);
            unsigned digit = x > -3.0e38f && (key & (~31u << shift)) == prefix
                             ? (key >> shift) & 31u : 32u;
            unsigned peers = __match_any_sync(all, digit);
            if (digit < 32 && __ffs(peers) == lane + 1) bins[base + digit] += __popc(peers);
            __syncwarp();
        }
        __syncthreads();
        int count = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) count += bins[32 * w + lane];
        __syncthreads();
        int at_least = count;
        #pragma unroll
        for (int step = 1; step < 32; step <<= 1) {
            int other = __shfl_down_sync(all, at_least, step);
            if (lane + step < 32) at_least += other;
        }
        // The highest bucket still containing rank owns the next digit.
        int chosen = 31 - __clz(__ballot_sync(all, at_least >= rank));
        rank -= __shfl_sync(all, at_least - count, chosen);
        prefix |= (uint32_t)chosen << shift;
    }
    return prefix;
}
#endif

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
    /* Equal unmasked logits have unit mass in token order. Keep the
       existing scan when masks introduce holes in that order. */
    if (ord_min == ord_max && unmasked_cnt == V && K > 0 && K <= 32 && isfinite(gmax)) {
        int count = K;
        if (cfg.top_p > 0.0f && cfg.top_p < 1.0f)
            count = max(1, (int)ceilf(cfg.top_p * K - 1e-6f));
        *out_tau_k = *out_tau_p = ord_min;
        *out_tie_k = K - 1;
        *out_tie_p = count - 1;
        return (float)count;
    }
    const bool compact = K > 1 && K < unmasked_cnt && K <= 32 && V >= 1024 && ord_min != ord_max;
    if (compact) {
        sample_warp_top32(ws_b, V, K, s_idx, tau_k_ord, max_tie_k_v);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    } else if (K < unmasked_cnt && ord_min != ord_max && V >= 2048) {
        int need_eq = K;
        tau_k_ord = sample_radix_threshold(ws_b, V, need_eq, ord_min, ord_max, s_idx);
        max_tie_k_v = sample_find_nth_eq_256(ws_b, V, tau_k_ord, ord_min, V - 1, need_eq, s_idx, s_i8);
#endif
    } else if (K < unmasked_cnt) {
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

        /* Keep the original per-thread summation order, including when
           several winners belong to the same lane. Only the mass search
           reuses the shortlist. The tie search may overwrite s_idx. */
        unsigned owned = 0;
        if (compact) {
            if (tid < 32) {
                unsigned long long id = tid < K ? (unsigned)s_idx[tid] : 0xffffffffu;
                #pragma unroll
                for (int width = 2; width <= 32; width <<= 1) {
                    #pragma unroll
                    for (int step = width >> 1; step; step >>= 1)
                        id = sample_bitonic_pass(id, step, (tid & width) == 0);
                }
                s_idx[tid] = (int)id;
            }
            __syncthreads();
            for (int j = 0; j < K; ++j)
                if ((s_idx[j] & 255) == tid) owned |= 1u << j;
        }
        uint32_t lo = tau_k_ord, hi = ord_max;
        while (lo < hi) {
            uint32_t mid = lo + ((hi - lo + 1u) >> 1);
            float lm = 0.0f;
            if (compact) {
                for (unsigned mask = owned; mask; mask &= mask - 1) {
                    float x = ws_b[s_idx[__ffs(mask) - 1]];
                    if (sample_flt_to_ord(x) >= mid) lm += expf((x - gmax) * inv_temp);
                }
            } else {
                for (int v = tid; v < V; v += 256) {
                    float x = ws_b[v];
                    if (x > -3.0e38f) {
                        uint32_t o = sample_flt_to_ord(x);
                        int in_k = (o > tau_k_ord) || (o == tau_k_ord && v <= max_tie_k_v);
                        if (in_k && o >= mid) lm += expf((x - gmax) * inv_temp);
                    }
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
