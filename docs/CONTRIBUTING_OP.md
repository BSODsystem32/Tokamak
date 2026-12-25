# Contributor Guide: Adding Custom Operators to Tokamak

> **Research / Prototyping Tip (`v14.0.0+`):** For ad-hoc experiments, you do not need to edit C source files or recompile—define custom operators inline in any `.tkm` file with `defop` (or interactively in `tkm studio`). Use this guide when contributing a permanent built-in operator to `src/tkm_registry.c`.

Tokamak uses a central operator registry (`src/tkm_registry.c`). Both stateless
and **learnable per-channel (`RES_PARAM_WEIGHT`)** pointwise `CAT_FLUID`
operators can be registered using **pure scalar math formulas** (`fwd_expr`,
`bwd_expr`, and optional `bwd_w_expr`); the engine automatically generates the
vectorized `half2` NVRTC CUDA C++ code, single-precision float literals,
parameter allocation, multi-tensor `SGD`/`AdamW` registration, vertical
`PlasmaGroup` fusion, Twin-GLU fusion, and Register Micro-Replay support.

Structural operators, cross-channel reductions, normalizations, and terminal
losses require dedicated enum values and codegen/runtime kernels (such as `GQA`,
`Conv`, `Softmax`, and `Softmax*` losses).

---

## Step 1: Add an enum only for runtime-specialized operators
Math-defined pointwise `CAT_FLUID` operators—including those with a learnable
per-channel weight vector `w` (`RES_PARAM_WEIGHT`)—share `OP_USER_FLUID` and
**skip this step completely**. Only add a `TkmOpType` enum in `include/tkm.h`
when writing a cross-channel reduction or runtime-specialized operator:
```c
typedef enum {
    ...
    OP_MY_CUSTOM_OP,    // Only needed for non-formula / stateful ops
    OP_COUNT
} TkmOpType;
```

---

## Step 2: Register the Operator in `src/tkm_registry.c`
Add an entry to `TKM_OP_REGISTRY[]`. For a math-defined pointwise operator, this
is the **only file** you need to edit.

### Case A: Pure Pointwise Activation / Modulation (Math Formulas Only)
Example: Adding overflow-safe **Softplus** using scalar forward and derivative
expressions (zero CUDA syntax):
```c
{
    OP_USER_FLUID, "Softplus", CAT_FLUID, RES_NONE, 0.0f,
    NULL, NULL,
    "max(x, 0.0) + log(1.0 + exp(-abs(x)))",
    "exp(min(x, 0.0)) / (1.0 + exp(-abs(x)))"
}
```

* `x` represents one scalar channel element; `fval` is the optional DSL scalar
  argument (defaulting to `default_fval`), and `pi` is $\pi$.
* Supported functions (25): `exp`, `log` / `ln`, `log1p`, `sqrt`, `rsqrt`, `sin`, `cos`, `tanh`,
  `erf`, `atan`, `abs`, `floor`, `trunc`, `step`, `softplus`, `sigmoid`, `silu`, `relu`, `gelu`,
  `max`, `min`, `pow`, `mod`, `where`, and `clamp`, plus standard arithmetic and parentheses.
* Numeric literals in expressions (such as `1.0` or `0.5`) are automatically
  emitted as IEEE-754 single-precision (`f`-suffixed) CUDA literals so generated
  NVRTC kernels never incur accidental FP64 promotion.
* Write the scalar derivative $\frac{\partial f(x)}{\partial x}$; the code
  generator multiplies it by the incoming upstream gradient automatically.
* Prefer numerically stable formulations on large inputs (`|x| > 80`), such as
  rewriting $\ln(1 + e^x)$ via `max(x, 0.0) + log(1.0 + exp(-abs(x)))`.
* For research-derived operators, fill the `citation` field on the `TkmOpSpec`
  entry (displayed by `tkm.exe list-ops --cited`) and cite the source paper in
  `docs/OPERATORS.md` and `docs/SPEC_DSL.md`—for example, `Snake` from BigVGAN (Sang-gil
  Lee et al., “[BigVGAN: A Universal Neural Vocoder with Large-Scale Training](https://arxiv.org/abs/2206.04658),” ICLR 2023):
  $f_\alpha(x) = x + \sin^2(\alpha x)/\alpha$, $f'_\alpha(x) = 1 + \sin(2\alpha x)$
  with $\alpha > 0$.

### Case B: Learnable Per-Channel Vector Parameters (Formula-Only `w` or CUDA Snippets)
In Tokamak `v6.0.0+`, per-channel learnable `RES_PARAM_WEIGHT` activations can
also be written **purely with scalar math formulas** (`x`, `w`, `fval`) by
supplying `bwd_w_expr` ($\frac{\partial f(x, w)}{\partial w}$), initialized per
channel to `fval` (defaulting to `default_fval` when non-zero, or `1.0f`):
```c
{
    OP_USER_FLUID, "SwishW", CAT_FLUID, RES_PARAM_WEIGHT, 1.0f,
    NULL, NULL,
    "x * exp(min(w * x, 0.0)) / (1.0 + exp(-abs(w * x)))",
    "(exp(min(w * x, 0.0)) / (1.0 + exp(-abs(w * x)))) + (w * x * exp(-abs(w * x))) / pow(1.0 + exp(-abs(w * x)), 2.0)",
    "(x * x * exp(-abs(w * x))) / pow(1.0 + exp(-abs(w * x)), 2.0)"
}
```

For operators needing piecewise branches or `RES_PARAM_BIAS` / `RES_PARAM_BETA`,
concise `half2`/`float2` CUDA snippets remain supported as well:
```c
{
    OP_PRELU,
    "PReLU",
    CAT_FLUID,
    RES_PARAM_WEIGHT,   // Allocates & binds w_vec and acc_dw automatically
    0.25f,              // Default fval
    /* Forward CUDA (w_vec[tid] is in scope) */
    "float2 w = w_vec[tid];\n"
    "v.x = (v.x > 0.0f) ? v.x : (v.x * w.x * fval);\n"
    "v.y = (v.y > 0.0f) ? v.y : (v.y * w.y * fval);",
    /* Backward CUDA (accumulates into register acc_dw) */
    "float2 w = w_vec[tid];\n"
    "if (pre.x <= 0.0f) acc_dw.x += dy.x * pre.x * fval;\n"
    "if (pre.y <= 0.0f) acc_dw.y += dy.y * pre.y * fval;\n"
    "dy.x *= (pre.x > 0.0f) ? 1.0f : (w.x * fval);\n"
    "dy.y *= (pre.y > 0.0f) ? 1.0f : (w.y * fval);"
}
```

---

## Step 3: Build and Run Multi-Tier Verification
Rebuild Tokamak (`build.bat core` on Windows or `make -j` on Linux) and run the
verification gates (or run `build.bat gate` / `make gate` as a single command):

```cmd
tkm.exe verify-registry
tkm.exe list-ops --cited
tkm.exe numcheck
tkm_audit.exe --verbose
tkm_audit.exe --layer1 --strict-ieee
```

1. `verify-registry` checks registry completeness, flags, and formula syntax.
2. `numcheck` checks directional finite-difference secant slopes on exact FP16
   grid steps.
3. `tkm_audit` automatically includes every registered `OP_USER_FLUID` operator
   in **Stage-A 4th-order Richardson FP64 self-verification** ($< 10^{-9}$
   relative error), **Stage-B GPU NVRTC vs. CPU FP64 ground-truth comparison**,
   and **Multi-SM NVRTC SASS zero-spill verification** (`tkm_audit -f spill`).
   When iterating on a single operator, use `tkm_audit -f math` or
   `tkm_audit -f spill` for sub-second feedback, then run `build.bat gate` /
   `make gate` before opening a PR.
