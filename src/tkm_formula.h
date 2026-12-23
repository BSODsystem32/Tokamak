// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/* src/tkm_formula.h -- Internal Formula AST, Symbolic Auto-Diff & DAG CSE Engine */
#ifndef TKM_FORMULA_H
#define TKM_FORMULA_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TKM_FORMULA_MAX_VARS  8
#define TKM_FORMULA_MAX_STMTS 8

/* Evaluate a math expression string in FP64 using the AST evaluator.
 * Supports: x, w, fval, pi, +, -, *, /, unary +/-/!, (),
 * comparisons (<, <=, >, >=, ==, !=, &&, ||),
 * exp, log/ln, log1p, softplus, sqrt, rsqrt, sin, cos, tanh, erf, atan, abs,
 * floor, trunc, mod, step, sigmoid, silu, relu, gelu, max, min, pow, clamp, where(cond, a, b).
 * Returns 1 on success, 0 on parse/domain error. */
int tkm_formula_eval_f64(const char *expr, double x, double w, double fval, double *out_val);

/* Multi-variable FP64 evaluator (up to TKM_FORMULA_MAX_VARS named variables; fval optional). */
int tkm_formula_eval_vars_f64(const char *expr,
                              const char *const *var_names,
                              const double *var_vals,
                              int num_vars,
                              double fval,
                              double *out_val);

/* Symbolically differentiate `fwd_expr` with respect to `var_name` ("x" or "w"),
 * apply algebraic simplification & strength reduction, and return a newly
 * heap-allocated formula string (caller frees with free()), or NULL on error.
 * If err_buf != NULL, writes a diagnostic message on failure. */
char *tkm_formula_diff_string(const char *fwd_expr, const char *var_name,
                              char *err_buf, size_t err_cap);

/* Multi-variable symbolic differentiation with respect to `wrt_var`. */
char *tkm_formula_diff_vars_string(const char *fwd_expr,
                                   const char *const *var_names,
                                   int num_vars,
                                   const char *wrt_var,
                                   char *err_buf, size_t err_cap);

/* Validate `fwd_expr` syntax; returns 1 if valid, 0 if invalid (writing err_buf). */
int tkm_formula_validate(const char *expr, char *err_buf, size_t err_cap);

/* Validate `expr` syntax against an explicit variable allowlist. */
int tkm_formula_validate_vars(const char *expr,
                              const char *const *var_names,
                              int num_vars,
                              char *err_buf, size_t err_cap);

/* Emit CSE-optimized CUDA C statements for a single expression:
 *   { const float _t0 = ...; <dst> <assign> ...; }
 * Returns a heap-allocated string (caller frees), or NULL on error. */
char *tkm_formula_emit_cuda_cse(const char *expr,
                                const char *dst, const char *assign,
                                const char *x_name, const char *w_name,
                                const char *indent);

/* Emit jointly CSE-optimized CUDA C statements for two expressions sharing
 * common subexpressions (e.g. bwd_expr and bwd_w_expr):
 *   { const float _t0 = ...; <dstA> <assignA> ...; <dstB> <assignB> ...; }
 * Automatically schedules output statements by read/write dependency (WAR-safe),
 * snapshotting `_orig_0` if both statements mutually read each other's destination.
 * Either expr1 or expr2 may be NULL. Returns a heap-allocated string, or NULL on error. */
char *tkm_formula_emit_cuda_joint_cse(const char *expr1, const char *dst1, const char *assign1,
                                      const char *expr2, const char *dst2, const char *assign2,
                                      const char *x_name, const char *w_name,
                                      const char *indent);

/* Emit jointly CSE-optimized CUDA C statements for up to TKM_FORMULA_MAX_STMTS
 * multi-variable expressions with automatic WAR-safe topological scheduling. */
char *tkm_formula_emit_cuda_vars_cse(const char *const *exprs,
                                     const char *const *dsts,
                                     const char *const *assigns,
                                     int num_exprs,
                                     const char *const *var_names,
                                     const char *const *cuda_names,
                                     int num_vars,
                                     const char *indent);

/* Internal helpers for TkmGraph custom_ops deep-copy & cleanup (defined in tkm_registry.c) */
struct TkmGraph;
void tkm_graph_free_custom_ops(struct TkmGraph *g);
int  tkm_graph_clone_custom_ops(struct TkmGraph *dst, const struct TkmGraph *src);

#ifdef __cplusplus
}
#endif

#endif /* TKM_FORMULA_H */
