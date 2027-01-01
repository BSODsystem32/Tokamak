// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// tests/tkm_audit.h -- Decoupled Layer-1 (Engine/Kernel/Graph) & Layer-2 (Math/Grad) Audit API

#ifndef TKM_AUDIT_H
#define TKM_AUDIT_H

#include "tkm.h"
#include "tkm_cpu_ref.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* A required setup or readback failure invalidates every subsequent check.
   Like CUDA_CHECK, stop before consuming partial or uninitialized results.
   Keep optional probes and expected negative calls outside this macro. */
#define TKM_AUDIT_REQUIRE(expr) do {                                        \
    if (!(expr)) {                                                          \
        fprintf(stderr, "[FAIL][setup] %s:%d: %s\n", __FILE__, __LINE__, #expr); \
        tkm_audit_problem("setup %s:%d: %s", __FILE__, __LINE__, #expr);    \
        exit(EXIT_FAILURE);                                                 \
    }                                                                       \
} while (0)

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    size_t samples;
    double max_abs_err;
    double max_rel_err;
    double cosine_sim;
    int    has_nan_or_inf;
    size_t worst_idx;
    double worst_got;
    double worst_ref;
} TkmDiffStats;

/* The serial runner owns diagnostics. Worker threads return their results first. */
typedef enum { STAGE_COMPILE, STAGE_GPU, STAGE_CPU_REF, STAGE_IO, STAGE_COUNT } AuditStage;
void tkm_audit_elapsed(AuditStage stage, double start);
void tkm_audit_problem(const char *fmt, ...);
int tkm_audit_primary_sm(void);
double tkm_audit_start_stage(void);
void tkm_audit_mismatch(const char *op, const char *tensor, const TkmDiffStats *stats);

/* Only for checks whose contract calls for a finite value. Poison tests
   and the infinite focal endpoint have their own explicit expectations. */
static inline int tkm_audit_close(double got, double ref, double atol) {
    return isfinite(got) && isfinite(ref) && isfinite(atol) && fabs(got - ref) <= atol;
}

static inline double tkm_audit_max_error(double previous, double error) {
    if (!isfinite(previous) || !isfinite(error)) return INFINITY;
    return error > previous ? error : previous;
}

void tkm_compute_diff_stats(const double *got, const double *ref, size_t n, TkmDiffStats *out);
int  tkm_stats_pass(const TkmDiffStats *s, double atol, double rtol, double min_cos);

/* Compiler & Runtime Audit Hooks (implemented in tkm_core.c / tkm_gpu.cu) */
const TkmGraph *tkm_runtime_get_graph(const TkmRuntime *rt);
void        tkm_optimize_and_bind_ex(TkmGraph *g, int enable_peephole, int enable_vertical_fusion);
TkmRuntime *tkm_runtime_ignite_ex(const TkmGraph *g, const char *cuda_src, int training_enabled, int strict_ieee);
TkmRuntime *tkm_audit_compile_dsl(const char *dsl_text, int batch_size,
                                  int enable_peephole, int enable_vertical_fusion,
                                  int training_enabled, int strict_ieee);

int   tkm_audit_node_resource_active(const TkmGraph *g, int nid);
int   tkm_audit_get_node_dims(const TkmRuntime *rt, int nid, int *in_dim, int *out_dim);
int   tkm_audit_get_node_bias_elems(const TkmRuntime *rt, int nid);
int   tkm_audit_read_node_weights(TkmRuntime *rt, int nid, float *h_W, float *h_bias,
                                  float *h_w_vec, float *h_beta, int from_fp16_w);
int   tkm_audit_write_node_weights(TkmRuntime *rt, int nid, const float *h_W, const float *h_bias,
                                   const float *h_w_vec, const float *h_beta);
int   tkm_audit_read_node_grads(TkmRuntime *rt, int nid, float *h_dW, float *h_dbias,
                                float *h_dw_vec, float *h_dbeta);
int   tkm_audit_read_node_mask(TkmRuntime *rt, int nid, uint16_t *h_mask, size_t count);
int   tkm_audit_read_arena_f32(TkmRuntime *rt, int nid, int is_grad, float *dst, size_t elems);

int   tkm_audit_exec_fwd_bwd_only(TkmRuntime *rt, const float *h_input, const uint8_t *h_labels,
                                  const float *h_ext_dout, int freeze_seed, uint32_t seed_val,
                                  float *out_loss);
int   tkm_audit_exec_fwd_bwd_i32(TkmRuntime *rt, const float *h_input, const int32_t *h_tokens,
                                 const int32_t *h_labels_i32, float *out_loss);
float tkm_audit_step_eager(TkmRuntime *rt, const float *h_input, const uint8_t *h_labels, float lr);
int   tkm_audit_compare_adamw_step(TkmRuntime *graph, TkmRuntime *eager, int step,
                                    const void **first_exec);
int   tkm_audit_inspect_step_graph(TkmRuntime *rt, int verbose);

int   tkm_audit_push_node_params(TkmRuntime *rt, int nid, const TkmCpuNodeParams *src);
int   tkm_audit_pull_save_istd(TkmRuntime *rt, int nid, float *dst, size_t max_elems, size_t *out_elems);
int   tkm_audit_fill_grad_arena(TkmRuntime *rt, float fill_val);
int   tkm_audit_snapshot_weights(TkmRuntime *rt, float **out_master, uint16_t **out_fp16,
                                 float **out_vel, size_t *out_total, uint32_t *out_seed);
int   tkm_audit_inject_inf_on_next_step(TkmRuntime *rt, int enable);
int   tkm_audit_inspect_kv_decode_graph(TkmRuntime *rt, int *out_num_nodes);
int   tkm_audit_inspect_kv_spec_graph(TkmRuntime *rt, int *out_num_nodes);
int   tkm_audit_has_gpu(void);
int   tkm_audit_benchmark(void);
void  tkm_audit_bench_row(const char *id, const char *shape, const char *input,
                          int warmup, int iters, double max_error,
                          const double *ms, int count);
int   tkm_audit_runtime_strict(const TkmRuntime *rt);
TkmRuntime *tkm_audit_ignite(const TkmGraph *graph, const char *src, int training, int strict_ieee);
int   tkm_audit_control_checks(void);
int   tkm_audit_cache_probe(int probe);
int   tkm_audit_inject(const char *fault);
int   tkm_audit_probe_devices(void);  /* negative on a runtime error */
int   tkm_audit_supports_bf16(void);  /* current device, negative on a query error */
enum { TKM_AUDIT_SKIP = -1, TKM_AUDIT_ERROR = -2 };
void  tkm_audit_skip_part(const char *part, const char *reason);
int   tkm_audit_nvrtc_verify_ptx(const char *cuda_src, int strict_ieee);
int   tkm_audit_nvrtc_verify_zero_spill(const char *cuda_src, int strict_ieee,
                                        int check_all_archs, char *err_buf, size_t err_cap);
int   tkm_audit_nvrtc_verify_zero_spill_ex(const char *cuda_src, int is_bf16,
                                           int strict_ieee, int check_all_archs,
                                           char *err_buf, size_t err_cap);
int   tkm_audit_verify_kv_subgraph_abi_parity(const TkmGraph *base_g, int logits_nid,
                                              int batch_sz, int seq_len,
                                              char *err_buf, size_t err_cap);
int   tkm_audit_get_runtime_sm_count(const TkmRuntime *rt);
void  tkm_audit_set_runtime_sm_count(TkmRuntime *rt, int simulated_sm_count);
void  tkm_core_set_quiet_diag(int quiet);

/* Audit Runner Options & Case Harness (implemented in tests/audit_main.c) */
typedef int (*TkmAuditCaseFn)(int strict_ieee, int verbose);
double tkm_audit_now_ms(void);
int    tkm_audit_jobs(void);
int    tkm_audit_compile_limit(void);
int    tkm_audit_compile_mb(void);
int    tkm_audit_scheduler_checks(void);
int    tkm_audit_all_archs(void);
int    tkm_audit_is_list_mode(void);

/* Time the shared audit calls at the test boundary. The implementation in
   src/ stays usable by other targets without a dependency on this runner. */
TkmRuntime *tkm_audit_timed_compile(const char *dsl, int batch, int peephole,
                                    int fusion, int training, int strict);
int tkm_audit_timed_exec(TkmRuntime *rt, const float *x, const uint8_t *labels,
                         const float *dy, int frozen, uint32_t seed, float *loss);
#define tkm_audit_compile_dsl(...) tkm_audit_timed_compile(__VA_ARGS__)
#define tkm_audit_exec_fwd_bwd_only(...) tkm_audit_timed_exec(__VA_ARGS__)

#define AUDIT_CASE(id, name, tags, flags, requirements, phase, cost, resources, modes, coverage, fn) \
    int fn(int strict_ieee, int verbose);
#include "audit_cases.def"
#undef AUDIT_CASE
typedef enum {
    PART_ROOT,
#define AUDIT_PART(key, id, owner, parent, name, mode) key,
#include "audit_parts.def"
#undef AUDIT_PART
} TkmAuditPart;
/* Shared by the L1.25 producer and the report. Reject excess jobs before
   writing either the source/label arrays or the retained result. */
enum { TKM_AUDIT_TARGET_LIMIT = 12, TKM_AUDIT_MODULE_LIMIT = 96 };
/* A serial producer owns source and labels until all workers have joined.
   Each worker writes only its job's result. */
typedef struct {
    const char *label;
    char *cuda_src;
    TkmAuditPart part;
    int channels, is_bf16, strict_ieee, all_archs;
    int ok, completed;
    int covered_sms[TKM_AUDIT_TARGET_LIMIT]; /* Zero-initialized per job. Only populated on spill success. */
    char err[320];
    char *compile_log;
} TkmCompileJob;

int tkm_audit_compile_jobs(TkmCompileJob *jobs, int n, int spill, int verbose);
typedef struct TkmAuditRound TkmAuditRound;
TkmAuditRound *tkm_audit_round_new(int independent);
TkmAuditRound *tkm_audit_current_round(void);
void tkm_audit_round_free(TkmAuditRound *round);
void tkm_audit_round_counts(TkmAuditRound *round, unsigned counts[3]);
void tkm_audit_record_compilations(unsigned requested, unsigned verified, unsigned reused);
int tkm_audit_round_checks(void);
int tkm_audit_nvrtc_ptx_log(TkmAuditRound *round, const char *src, int strict_ieee, char **compile_log);
int tkm_audit_nvrtc_spill_job(TkmAuditRound *round, const char *cuda_src, int is_bf16,
                              int strict_ieee, int check_all_archs, char *err_buf, size_t err_cap,
                              int *covered, size_t capacity);
void tkm_audit_record_targets(const TkmCompileJob *jobs, int count, int major, int minor);
void tkm_audit_replay_part(TkmAuditPart key);
void tkm_audit_spill(TkmAuditPart key, int channels, const char *dtype, const char *error);
int tkm_audit_part(TkmAuditPart key);
int tkm_audit_exact_part(TkmAuditPart key);

/* v7.0.0 W4A16 & LoRA Audit Hooks (implemented in src/tkm_gpu.cu) */
int   tkm_st_node_quant_info(const TkmRuntime *rt, int nid,
                             int *quant_type, int *group_size, int *in_dim, int *out_dim);
int   tkm_st_read_w4a16_node(TkmRuntime *rt, int nid,
                             uint32_t *h_q4, uint16_t *h_scales, uint8_t *h_zeros);
int   tkm_st_write_w4a16_node(TkmRuntime *rt, int nid,
                              const uint32_t *h_q4, const uint16_t *h_scales, const uint8_t *h_zeros);
int   tkm_st_read_w8a16_node(TkmRuntime *rt, int nid, int8_t *h_q8, uint16_t *h_scales);
int   tkm_st_write_w8a16_node(TkmRuntime *rt, int nid, const int8_t *h_q8, const uint16_t *h_scales);
int   tkm_st_node_lora_info(const TkmRuntime *rt, int nid,
                            int *lora_r, float *lora_alpha, int *num_slices, int *slice_n, int *in_dim);
int   tkm_st_read_lora_slice(TkmRuntime *rt, int nid, int slice_idx, float *h_A, float *h_B);
int   tkm_st_write_lora_slice(TkmRuntime *rt, int nid, int slice_idx, const float *h_A, const float *h_B);
int   tkm_audit_read_lora_grads(TkmRuntime *rt, int nid, int slice_idx, float *h_dA, float *h_dB);
int   tkm_audit_dequant_w4a16_to_f32(TkmRuntime *rt, int nid, float *h_W_kn);
int   tkm_audit_dequant_w8a16_to_f32(TkmRuntime *rt, int nid, float *h_W_kn);

/* v10.0.0 Sparse MoE (OP_MOE_FFN) Audit Hooks (implemented in src/tkm_gpu.cu) */
int   tkm_st_node_moe_info(const TkmRuntime *rt, int nid,
                           int *experts, int *top_k, int *interm, int *norm_topk,
                           int *in_dim, int *quant_type, int *group_size);
int   tkm_st_read_moe_fp32(TkmRuntime *rt, int nid,
                           float *h_router_ce, float *h_gu_ecd2, float *h_down_edc);
int   tkm_st_write_moe_router(TkmRuntime *rt, int nid, const float *h_router_ce);
int   tkm_st_write_moe_expert_fp32(TkmRuntime *rt, int nid, int expert_idx,
                                   const float *h_gu_cd2, const float *h_down_dc);
int   tkm_st_write_moe_expert_w4a16(TkmRuntime *rt, int nid, int expert_idx,
                                    const uint32_t *h_gu_q4, const uint16_t *h_gu_sc, const uint8_t *h_gu_zp,
                                    const uint32_t *h_dn_q4, const uint16_t *h_dn_sc, const uint8_t *h_dn_zp);
int   tkm_st_write_moe_expert_w8a16(TkmRuntime *rt, int nid, int expert_idx,
                                    const int8_t *h_gu_q8, const uint16_t *h_gu_sc,
                                    const int8_t *h_dn_q8, const uint16_t *h_dn_sc);
int   tkm_audit_dequant_moe_to_f32(TkmRuntime *rt, int nid,
                                   float *h_router_ce, float *h_gu_ecd2, float *h_down_edc);
int   tkm_st_node_moe_shared_info(const TkmRuntime *rt, int nid,
                                  int *shared_interm, int *shared_gate);
int   tkm_st_read_moe_shared_fp32(TkmRuntime *rt, int nid,
                                  float *h_sh_gu_cs2, float *h_sh_dn_sc, float *h_sh_gate_c);
int   tkm_st_write_moe_shared_fp32(TkmRuntime *rt, int nid,
                                   const float *h_sh_gu_cs2, const float *h_sh_dn_sc, const float *h_sh_gate_c);
int   tkm_st_write_moe_shared_w4a16(TkmRuntime *rt, int nid,
                                    const uint32_t *h_gu_q4, const uint16_t *h_gu_sc, const uint8_t *h_gu_zp,
                                    const uint32_t *h_dn_q4, const uint16_t *h_dn_sc, const uint8_t *h_dn_zp,
                                    const float *h_sh_gate_c);
int   tkm_st_write_moe_shared_w8a16(TkmRuntime *rt, int nid,
                                    const int8_t *h_gu_q8, const uint16_t *h_gu_sc,
                                    const int8_t *h_dn_q8, const uint16_t *h_dn_sc,
                                    const float *h_sh_gate_c);
int   tkm_audit_dequant_moe_shared_to_f32(TkmRuntime *rt, int nid,
                                          float *h_sh_gu_cs2, float *h_sh_dn_sc, float *h_sh_gate_c);
int   tkm_audit_dequant_gdn_to_f32(TkmRuntime *rt, int nid, float *h_W_full);

/* Layer 2: Multi-Tier Mathematical, Analytical Ground-Truth & Boundary Stress Suite */
int tkm_run_layer2_math_audit(int strict_ieee, int verbose);
int tkm_run_headless_math_audit(int strict_ieee, int verbose);

/* Standalone Pure-C ByteLevel BPE Tokenizer & Grammar Audits (Run in both Headless & GPU modes) */
struct TkmGrammar;
int tkm_run_tokenizer_audit(int verbose);
int tkm_run_grammar_audit(int verbose);
int tkm_audit_grammar_bruteforce_bitmask(struct TkmGrammar *g, uint32_t *out_bitmask, int vocab_size);
int tkm_run_image_audit(int verbose);
int tkm_run_audio_audit(int verbose);
int tkm_run_security_audit(int verbose);

#ifdef __cplusplus
}
#endif

#endif /* TKM_AUDIT_H */
