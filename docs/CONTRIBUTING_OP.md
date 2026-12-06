# Contributor Guide: Adding Custom Operators to Tokamak

Tokamak uses a central operator registry (`src/tkm_registry.c`). A new stateless
pointwise `CAT_FLUID` operator can be registered using **two scalar math
formulas** (forward value and scalar derivative); the engine automatically
generates the vectorized `half2` NVRTC CUDA C++ code, single-precision float
literals, vertical `PlasmaGroup` fusion, Twin-GLU fusion, and Register
Micro-Replay support.

Structural operators, cross-channel reductions, normalizations, and terminal
losses require dedicated enum values and codegen/runtime kernels (such as `GQA`,
`Conv`, `Softmax`, and `Softmax*` losses).

---

## Step 1: Add an enum only for runtime-specialized operators
Math-defined pointwise `CAT_FLUID` operators share `OP_USER_FLUID` and **skip
this step completely**. Only add a `TkmOpType` enum in `include/tkm.h` when
writing a stateful/parameterized or runtime-specialized operator:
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
* Supported functions: `exp`, `log` / `ln`, `sqrt`, `sin`, `cos`, `tanh`, `abs`,
  `max`, `min`, and `pow`, plus standard arithmetic and parentheses.
* Numeric literals in expressions (such as `1.0` or `0.5`) are automatically
  emitted as IEEE-754 single-precision (`f`-suffixed) CUDA literals so generated
  NVRTC kernels never incur accidental FP64 promotion.
* Write the scalar derivative $\frac{\partial f(x)}{\partial x}$; the code
  generator multiplies it by the incoming upstream gradient automatically.
* Prefer numerically stable formulations on large inputs (`|x| > 80`), such as
  rewriting $\ln(1 + e^x)$ via `max(x, 0.0) + log(1.0 + exp(-abs(x)))`.
* For research-derived operators, cite the source paper beside the registry
  entry and in `docs/SPEC_DSL.md`—for example, `Snake` from BigVGAN (Sang-gil
  Lee et al., “[BigVGAN: A Universal Neural Vocoder with Large-Scale Training](https://arxiv.org/abs/2206.04658),” ICLR 2023):
  $f_\alpha(x) = x + \sin^2(\alpha x)/\alpha$, $f'_\alpha(x) = 1 + \sin(2\alpha x)$
  with $\alpha > 0$.

### Case B: Learnable Per-Channel Vector Parameters (CUDA Snippets)
Operators with learnable per-channel weights (`RES_PARAM_WEIGHT`,
`RES_PARAM_BIAS`, `RES_PARAM_BETA`) use concise `half2`/`float2` CUDA snippets.
The compiler automatically allocates parameters, registers them with Nesterov
SGD, and reduces thread-local `acc_dw` / `acc_db` accumulators:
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
Rebuild Tokamak (`build.bat` on Windows or `make -j` on Linux) and run all three
verification gates:

```cmd
tkm.exe verify-registry
tkm.exe numcheck
tkm_audit.exe --verbose
```

1. `verify-registry` checks registry completeness, flags, and formula syntax.
2. `numcheck` checks directional finite-difference secant slopes on exact FP16
   grid steps.
3. `tkm_audit` automatically includes every registered `OP_USER_FLUID` operator
   in **Stage-A 4th-order Richardson FP64 self-verification** ($< 10^{-9}$
   relative error) and **Stage-B GPU NVRTC vs. CPU FP64 ground-truth
   comparison**.
