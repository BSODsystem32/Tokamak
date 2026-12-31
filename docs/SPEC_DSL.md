# Tokamak (`.tkm`) Language Specification

This document defines the complete syntax, typing, branching semantics, and built-in operator library for the `.tkm` neural network description language.

---

## 1. Top-Level Statements

A valid `.tkm` file consists of top-level key-value headers followed by an optional `flow:` block.

### 1.1 Input Declaration (`input:`)
Specifies the input tensor shape in `HxWxC` format, `1xSeqxDim` for continuous sequences, or `tokens 1xSeq` (or `tokens Seq`) for discrete `int32_t` token-ID sequences fed into `Embedding(vocab, c)`.
```yaml
input: 28x28x1       # 2D Image: Height=28, Width=28, Channels=1
input: 1x256x512     # Continuous Sequence: H=1, Seq=256, HiddenDim=512
input: tokens 1x256  # Token-ID Sequence: H=1, Seq=256, C=1 (paired with Embedding)
```

### 1.2 PRNG Engine Selection (`prng:` / `rng:`)
Sets the default Pseudorandom Number Generator for all probabilistic operators (`Drop`, `Rand*`).
* `wang_xorshift32` (Default): Thomas Wang 32-bit Hash + Xorshift32. Zero multiplication, high avalanche.
* `pcg32`: PCG-XSH-RR 64-bit state LCG. Gold-standard statistical uniformity.
* `philox`: Counter-based 7-round bijective cipher. Stateless and deterministic across CUDA threads.
* `xorshift32`: Raw 3-op shift register. Fastest execution.

```yaml
prng: pcg32
```

### 1.3 Optimizer & Loss-Scaling Configuration (`optimizer:` / `opt:`)
Selects the in-graph multi-tensor optimizer, global L2 gradient clipping, and FP16 loss scaling (defaults to `sgd(momentum=0.9, wd=1e-4)` when omitted):
```yaml
# Default Nesterov SGD (backward-compatible)
optimizer: sgd(momentum=0.9, wd=1e-4, grad_clip=0.0)

# Decoupled AdamW with Global L2 Grad Clipping, Dynamic Loss Scaler, Grad Accumulation & Cosine LR (v12.1.0+)
optimizer: adamw(beta1=0.9, beta2=0.95, eps=1e-8, wd=0.01, grad_clip=1.0, loss_scale=dynamic, accum_steps=4, sched=cosine, warmup=100, total_steps=2000, min_lr_ratio=0.1)
```
`loss_scale` accepts either `dynamic` (starts at `1024.0`, halves on Inf/NaN while skipping the weight update inside the CUDA Graph, doubles every 2000 clean steps up to `65536.0`) or a fixed positive float (e.g., `loss_scale=128.0`). `accum_steps` (default `1`) accumulates gradients across $K$ micro-batches using captured CUDA Graphs before applying $1/K$ mean scaling, global L2 norm clipping, and weight updates; `sched` (`none` | `cosine` | `linear` | `warmup`) computes warmup and decay directly on the GPU per optimizer step without host synchronization. Decoupled weight decay (`wd`) is automatically applied only to 2D/4D weight matrices (`Embedding`, `FC`, `Conv`), never to 1D biases or normalization scales.

### 1.4 Weight & KV-Cache Quantization and LoRA / QLoRA Directives (`quant:`, `kv_quant:`, `lora:`) (`v7.0.0` / `v7.1.0` / `v13.0.0`)
Enables group-wise 4-bit (`W4A16`: 8 packed INT4 nibbles per `uint32_t`, per-group FP16 scales and zero-points), 8-bit (`W8A16`: symmetric `int8_t` weights with per-group FP16 scales), or FP8 (`fp8` / `fp8_e4m3` / `fp8_e5m2`: 1-byte FP8 weights with tensor + per-row FP32 scales, dispatched via native `sm_89+` `cublasLtMatmul` or `sm_80+` tiled dequantization fallback) weight quantization, quantized autoregressive KV-caches (`kv_quant:`), and low-rank LoRA fine-tuning across transformer trunk `FC` layers:
```yaml
quant: w4a16(group=128)     # Weight modes: w4a16/int4/q4, w8a16/int8/q8, fp8/fp8_e4m3, fp8_e5m2, fp16/bf16/none
kv_quant: int8              # Autoregressive KV-Cache precision: fp16 (default), int8 (q8), int4 (q4)
lora: r=16, alpha=32        # Or lora: (r=16, alpha=32)
```
* **Trunk & Embedding Quantization**: Top-level `quant:` propagates automatically to non-tied, non-terminal trunk `FC`, `MoE`, and `GatedDeltaNet` layers (skipping `FC(..., tie=...)` and terminal output/loss heads). `Embedding(vocab, dim, quant=w8a16|w4a16|fp16, group=128)` enables quantized lookup tables that automatically share vocab-tiled dequantized weights with any tied `FC(vocab, tie=emb)`. Individual `FC`, `MoE`, and `GatedDeltaNet` nodes can also override `quant=w4a16|w8a16|fp8_e4m3|fp8_e5m2|fp16`, `group=<G>`, `lora_r=<R>`, or `lora_alpha=<A>` inline. Unrecognized `quant:` strings emit a parser warning to `stderr` and fall back to `NONE`.
* **Automatic `freeze_base` Mode**: Whenever any layer in the graph has `lora_r > 0`, the runtime sets `freeze_base = 1`, freezing all base `FC` weights/biases, norms, and `Embedding` tables (allocating zero gradients and zero optimizer states for frozen base parameters) while training only the FP32-mastered LoRA adapters ($A \in \mathbb{R}^{r \times d_{\text{in}}}$, $B \in \mathbb{R}^{d_{\text{out}} \times r}$ scaled by $\alpha / r$).
* **Alignment Constraints**: Both `W4A16` and `W8A16` require `group % 8 == 0`, `in_dim % group == 0`, and `in_dim % 8 == 0` (`kv_quant:` also accepts alias `kvquant:`). Native `sm_89+` `cublasLt` FP8 requires `rows % 16 == 0`, `in_dim % 16 == 0`, and `out_dim % 16 == 0`, otherwise falling back transparently to tiled dequantization. Weight-tied `FC(..., tie=...)` shares quantization from its target `Embedding` and cannot attach LoRA adapters directly.

### 1.5 Compute Precision (`dtype:` / `precision:`) (`v13.0.0`)
Selects the runtime activation and Tensor Core compute precision across NVRTC Plasma kernels, `cublasGemmEx`, WMMA FlashAttention, and training/inference buffers:
```yaml
dtype: bf16       # Options: fp16 (default) | bf16 (requires sm_80+ GPU)
```
* Unrecognized `dtype:` values emit a parser warning to `stderr` and default to `fp16`.
* `dtype: bf16` requires an `sm_80+` GPU and supports dense `BF16` & `FP8` layers, WMMA & spatial `GQA`/`CrossGQA`, Diffusion/`MSELoss`, LoRA, Safetensors/GGUF weight I/O, and Multi-GPU Pipeline/TP. Combining `bf16` with `W4A16`/`W8A16`, `MoE_FFN`, dense KV-cache, or Paged KV-cache is explicitly rejected at runtime.

### 1.6 Activation Checkpointing (`checkpoint:` / `grad_checkpoint:`) (`v12.2.0`)
Enables CUDA-Graph-safe gradient checkpointing (rematerialization during backward) globally or per repeated block:
```yaml
checkpoint: true
flow:
  layer x 6 checkpoint: { ... }   # Per-block checkpointing
```

---

## 2. Structural Syntax & Flow Semantics

### 2.1 Sequential Pipeline (`->`)
Chains operators where the output of operator $A$ directly feeds into operator $B$.
```yaml
conv1: Conv(c=32, k=3, s=1, p=1) -> BN -> SiLU -> MixPool(2, ratio=0.85)
```

### 2.2 Parallel Branching & Merge (`{ ... } -> MergeOp`)
Encloses parallel sub-chains that share the identical input tensor before the opening `{`.
* If a branch specifies `Identity`, the input tensor passes through without memory copies.
* The closing `} -> MergeOp` combines the branch outputs using `Add` (elementwise summation or spatial broadcast), `Mul` (elementwise gating or spatial broadcast), `Concat` (2-branch channel concatenation), `GQA` (3-branch attention), or `CrossGQA` (2-branch cross-attention).

```yaml
# Residual Block
res3: {
  branch: Conv(c=64, k=3, s=1, p=1) -> BN(0.35) -> SiLU
  skip  : Identity
} -> Add

# Multi-Branch Gated FFN
ffn: {
  gate: FC(1024) -> SiLU
  up  : FC(1024)
} -> Mul -> FC(512)
```

### 2.3 Loop Macro Expansion (`block_name x N: { ... }`)
Automatically unrolls repeated sub-networks $N$ times. Each iteration generates independent SSA node IDs, independent trainable weight tensors, and isolated memory slots.
```yaml
layer x 12: {
  attn: {
    branch: RMSNorm -> { q: FC(512), k: FC(128), v: FC(128) } -> GQA(q=8, kv=2, d=64) -> FC(512)
    skip  : Identity
  } -> Add
  ffn: {
    branch: RMSNorm -> { gate: FC(1024) -> SiLU, up: FC(1024) } -> Mul -> FC(512)
    skip  : Identity
  } -> Add
}
```

### 2.4 Long-Range Named DAG References (`@<scope>`) (`v12.0.0`)
Any previously emitted scoped node can be referenced anywhere downstream as `@<scope>` (exact hierarchical scope or suffix tag), enabling U-Net encoder-to-decoder skip connections and shared timestep conditioning streams with automatic liveness extension and multi-consumer `+=` gradient accumulation:
```yaml
temb: TimeEmbed(128) -> FC(128) -> SiLU -> FC(128)
enc1: Conv(64, 3, 1, 1) -> GroupNorm(groups=16) -> SiLU
mid : AvgPool(2) -> Conv(128, 3, 1, 1) -> Upsample2D(2, mode=bilinear) -> Conv(64, 3, 1, 1)
dec1: { up: Identity, skip: @enc1 } -> Concat -> Conv(64, 3, 1, 1)
```

---

## 3. Built-In Operator Reference

Plasma operators, `MixPool`, and `AvgPool` use CUDA `half2` kernels and require an even channel count (standalone `Bias` outside Plasma fusion also supports odd channels such as `C=3` RGB outputs). Coordinate and pixel augmentation operators (`Rand*`, `BorderReflect`) must appear at the input stem directly following `Input`. Convolution kernels require `k > 0`, `s > 0`, and positive output spatial dimensions. Graphs that violate any of these constraints fail fast during `tkm_optimize_and_bind` with a `[TKM Shape Error]` diagnostic.

| Category | Operator | Arguments & Defaults | Description |
| :--- | :--- | :--- | :--- |
| **Compute Anchors** | `Embedding` | `vocab, c, quant=fp16\|w8a16\|w4a16, group=128` | Token-ID Lookup Table `[vocab, c]` (`c` even; consumes `input: tokens ...`; supports quantized storage & vocab-tiled sharing with `FC(..., tie=emb)`) |
| | `PosEmbed2D` | `grid` (or positional `G`), `mode=bilinear\|bucket` | Learnable `G x G x C` 2D visual positional embedding table added to `[B, H, W, C]` via direct lookup (`H=W=G`), bilinear interpolation, or floor-bucketed sampling |
| | `PosEmbed1D` | `len` (or `max_len=` / positional `L`) | Learnable `L x C` 1D sequence positional embedding table (alias `PosEmbed`) added to `[B, 1, Seq, C]` (`Seq <= L`), respecting stateful `KV-Cache` and Paged-KV per-token `pos_offset` |
| | `Conv` | `c` (out channels), `k=1`, `s=1`, `p=0`, `bias=true/false`, `pad_r`/`pr`, `pad_b`/`pb`, `pad_rb` | 2D Spatial Convolution with unified `[K, C_out]` layout and full `din`/`dW`/`dbias` support across arbitrary `(k, s, p)` and asymmetric right/bottom padding |
| | `Conv1D` | `c`, `k=1`, `s=1`, `p=0`, `groups=1`, `causal=false`, `bias=true/false` | 1D Temporal Convolution (`OP_CONV1D`) over `[B, 1, Seq, C_in] -> [B, 1, Seq_out, C]`: supports dense `im2col` Tensor Core GEMM (`groups=1`), grouped (`groups=<N>` integer), and depthwise causal (`groups=<C>`, `causal=true`, left-padded `(k-1)` with stateful `decode_exec`/`spec_exec`/Paged-KV ring state) |
| | `FC` | `c`, `bias=true/false`, `tie=<scope>`, `quant=w4a16\|w8a16\|fp8\|fp8_e4m3\|fp8_e5m2\|fp16`, `group=128`, `lora_r=0`, `lora_alpha=0` | Fully Connected Linear Layer (`FP16`/`BF16` Tensor Core GEMM, group-wise `W4A16`/`W8A16`, or `FP8` with optional parallel LoRA adapter). `W4A16`/`W8A16` require `group % 8 == 0`, `c_in % group == 0`, `c_in % 8 == 0`; `tie=emb` aliases `Embedding` `[vocab, dim]` in zero extra VRAM (and tiles dequantization when quantized) |
| | `MoE` | `experts`, `top_k`, `interm` (required), `shared_interm=0`, `shared_gate=false`, `norm_topk=true/false`, `offload=none\|host`, `quant=w4a16\|w8a16\|fp8\|fp8_e4m3\|fp8_e5m2\|fp16`, `group=128`, `lora_r=0`, `lora_alpha=0` | Sparse Mixture-of-Experts SwiGLU FFN (`OP_MOE_FFN`, alias `SparseMoE`): top-$k$ softmax router, Token-Grouped Tensor Core GEMM (`rows >= 8`), optional always-active Shared Expert (`shared_interm` with un-gated DeepSeek-MoE or sigmoid-gated `shared_gate=true` Qwen2-MoE mode), per-expert LoRA/QLoRA, and 2-stream double-buffered Pinned Host RAM expert offloading (`offload=host`) |
| | `GQA` | `q`, `kv`, `d` (required), `causal=false`, `softcap=0.0`, `window=0`, `window_2d=0` | Positive `softcap=c` maps each scaled score s to c tanh(s/c) before softmax in both standard and spatial attention. Zero disables the cap. 2-Pass Tensor Core Grouped-Query FlashAttention-2 (`mma.sync` 64×64 for `d=64, 128` on `sm_80+` + WMMA fallback for `d=80, 96` & `sm_75`, optional `Gemma-2` logit soft-capping, 1D `sliding_window`, & Qwen2.5-VL 2D spatial `window_2d` block mask; non-causal spatial `GQA` with `window=0, window_2d=0` also supports arbitrary even `d` in `[8, 512]`; supports horizontally fused QKV, unfused 3-branch `{ q, k, v } -> GQA`, `FP16`/`INT8`/`INT4` KV-Cache, and Block-Table Paged KV-Cache) |
| | `CrossGQA` | `q`, `d` (required), `kv=q`, `ctx_dim=C`, `bias=true/false` | Encoder-Decoder & Spatial Cross-Attention (`OP_CROSS_ATTN`, aliases `CrossAttn`, `CrossAttention`, even `d` in `[8, 512]`): projects queries from `[B, H, W, C]` and keys/values from either a second DAG branch or external encoder context `tkm_runtime_set_cross_context` (`[B, T_kv, ctx_dim]`, cached across decode/denoise steps), with full analytical `dQ`/`dK`/`dV`/`dCtx` backward |
| | `GatedDeltaNet` | `heads`, `d` (required), `quant=w4a16\|w8a16\|fp8\|fp8_e4m3\|fp8_e5m2\|fp16`, `group=128`, `lora_r=0`, `lora_alpha=0` | Hybrid Linear-Attention / State-Space recurrence (`OP_GATED_DELTANET`, aliases `DeltaNet`, `SSM`, even $d \in [4, 128]$): L2-normalized key/query gated delta-rule update $S_t = \gamma_t S_{t-1} + \beta_t (v_t - \gamma_t S_{t-1} k_t) k_t^\top$ with SiLU output gate, Chunk-wise WY parallel Tensor Core training (`T >= 32, d <= 128`), $O(1)$ recurrent state in `decode_exec`/`spec_exec`/Paged-KV, and 16-step checkpointed analytical adjoint backward |
| | `TimeEmbed` | `c`, `max_period=10000`, `flip_sin_to_cos=true`, `mode=ext` | Sinusoidal timestep embedding (`OP_TIME_EMBED`, aliases `SinusoidalEmbed`, `TimestepEmbed`, `CondInput`): maps per-batch scalar $t_b$ in `d_timesteps_f32` to $[B, 1, 1, C]$ (`max_period` defaults to `10000.0`), or injects external conditioning vector $[B, 1, 1, C]$ (`CondInput(C)` / `mode=ext`) with analytical backward into `d_cond_grad_f32` |
| **Spatial Transform** | `MixPool` | `k=1` (typically `2`), `ratio=0.85` | Mixed Anti-Aliased Pooling: `ratio*Max + (1-ratio)*Avg` |
| | `AvgPool` | `k=1` (typically `2`) | Standard Average Pooling |
| | `Flatten` | None | Flattens $[H, W, C]$ to $[1, 1, H \cdot W \cdot C]$ |
| | `PixelShuffle` | `r` (or `scale=`, `scale_factor=`) | Spatial-to-channel packing (aliases `PatchMerge`, `PatchMerger`): $[B, H, W, C] \to [B, H/r, W/r, C \cdot r^2]$ (`H, W` divisible by `r`) |
| | `Unpatchify` | `r` (or `scale=`, `scale_factor=`) | Channel-to-spatial unpacking (`OP_PIXEL_UNSHUFFLE`, aliases `PixelUnshuffle`, `DepthToSpace`, `ChannelToSpace`): $[B, H, W, C \cdot r^2] \to [B, H \cdot r, W \cdot r, C]$ (supports odd RGB `C=3`) |
| | `Upsample2D` | `r=1` (typically `2`), `mode=nearest\|bilinear` | Spatial $r\times$ upsampling (`OP_UPSAMPLE2D`, alias `Upsample`): $[B, H, W, C] \to [B, H \cdot r, W \cdot r, C]$ with deterministic gather adjoint (`align_corners=False` half-pixel centers in `bilinear` mode) |
| | `Concat` | None | 2-branch channel concatenation (`OP_CONCAT`): `{ a, b } -> Concat` producing $[B, H, W, C_a + C_b]$ |
| **2D Augmentation** | `RandShift` | `fval=2` (max shift pixels) | Random spatial translation $(dx, dy)$ |
| *(Fused, 0 SMEM)* | `RandRotate` | `fval=10.0` (max angle deg) | Random rotation around image center $(cx, cy)$ |
| | `BorderReflect` | None | Reflective bilinear sampling for natural-image borders |
| | `RandScale` | `fval=0.10` (delta scale) | Random zoom-in/out scaling |
| | `RandFlipX` | `fval=0.5` (probability) | Random horizontal reflection |
| | `RandFlipY` | `fval=0.5` (probability) | Random vertical reflection |
| | `RandElastic` | `fval=1.6` (alpha), `r=4` (sigma) | Continuous 2-octave harmonic elastic displacement field |
| | `RandNoise` | `fval=0.03` (std dev) | In-register Gaussian noise injection |
| | `RandCutout` | `fval=4.0` (box size) | Random zero-masking rectangular patch |
| | `RandBrightness` | `fval=0.15` (delta) | Random additive brightness shift |
| | `RandContrast` | `fval=0.20` (delta) | Random multiplicative contrast adjustment |
| | `RandSaturation` | `fval=0.30` (delta) | RGB saturation jitter; requires `C=3` |
| | `RandHue` | `fval=0.08` (turns) | RGB hue rotation; requires `C=3` |
| | `RandGrayscale` | `fval=0.10` (probability) | Random RGB-to-luma conversion; requires `C=3` |
| | `RandChannelScale` | `fval=0.15` (delta) | Independent RGB channel gain jitter; requires `C=3` |
| | `RandSolarize` | `fval=0.50` (threshold) | Random image solarization |
| | `RandErasing` | `fval=8.0` (box size) | Random rectangular erasing filled with uniform noise |
| **Normalization** | `RMSNorm` | `eps=1e-5` | In-Register / CTA / Chunked RMSNorm: $\frac{x}{\text{RMS}(x)} \cdot \gamma$ (supports arbitrary even $C$, including $C > 512$) |
| | `LN` | `eps=1e-5` | Two-Pass Centered LayerNorm: $\frac{x - \mu}{\sqrt{\mathbb{E}[(x-\mu)^2] + \epsilon}} \cdot \gamma + \beta$ |
| | `BN` | `eps=1e-2` | Fast Two-Pass Centered Channel-wise Group Normalization |
| | `L2Norm` | `eps=1e-5` | Parameter-free unit hypersphere projection: $x / \sqrt{\frac{1}{C}\|x\|_2^2 + \epsilon}$ |
| | `QKNorm` | `eps=1e-5`, `d=64` | Per-head RMSNorm. Standalone QKNorm preserves the input channel count C. Explicit `c`, `out` or `dim` must equal C. Epsilon must be finite and positive. An explicit `d` must be a finite positive even integer within int range that divides C. Zero does not mean omission. Widths 4, 8, 16, 32, 64 and 128 use specialized reductions. All other valid widths use a full warp per head. Omitting the width allows GQA to infer it, otherwise the default is 64. A preceding pointwise operation ends its group before standalone QKNorm. Fused QKV normalization supports widths 64 and 128. |
| | `GroupNorm` | `groups=32`, `eps=1e-5` | True 2D spatial Group Normalization (`OP_GROUPNORM`, alias `GN`): normalizes each $(b, g)$ slice across $H \cdot W \cdot (C/G)$ elements in FP32 with affine `<scope>.weight` and `<scope>.beta` |
| | `AdaLN` | `eps=1e-6`, `mode=ln\|rms` | Adaptive LayerNorm / RMSNorm (`OP_ADALN`, alias `AdaRMSNorm`): `{ x, mod } -> AdaLN` where `mod` ($[B, 1, 1, 2C]$) modulates parameter-free LN/RMSNorm as $\hat{x} \odot (1 + \gamma) + \beta$ |
| **Probability & Loss** | `Softmax` | None | Stable row-wise softmax activation; differentiable and usable as an intermediate operator |
| | `SoftmaxCE` | `chunk=0` (auto/rows) | Softmax cross-entropy loss sink for integer class labels (transparently chunks `FC -> SoftmaxCE` into `chunk`-row slices to cap logits VRAM) |
| | `SoftmaxFocal` | `gamma=2.0`, `chunk=0` | Softmax focal loss for class-imbalanced classification (supports `chunk`-row fusion) |
| | `SoftmaxMSE` | `chunk=0` | Brier score: mean squared error between softmax probabilities and one-hot class labels (supports `chunk`-row fusion) |
| | `MSELoss` | None | Continuous elementwise Mean Squared Error sink (`OP_MSE_LOSS`, aliases `L2Loss`, `FlowLoss`): $\frac{1}{B H W C}\|x - y\|_2^2$ against FP32 target tensor (`tkm_runtime_step_regression` / `tkm_runtime_step_diffusion`) |
| **Custom Inline Ops & v14 Hooks** | `defop Name(p0[, p1, ...][, w[=1.0]][, default=1.0]) = <expr>` | Top-level graph-scoped static formula declaration (`v13.2.0`, upgraded to multi-variable programmable hooks in `v14.0.0`). Automatically derives all symbolic partial derivatives, optimizes via DAG CSE + WAR-safe Kahn scheduling, and supports comparisons (`<, <=, >, >=, ==, !=, &&, ||, !`), constants (`pi`, `fval`), and 25 functions: `softplus`, `silu`, `relu`, `gelu`, `clamp`, `floor`, `trunc`, `mod`, `exp`, `log`/`ln`, `log1p`, `sqrt`, `rsqrt`, `sin`, `cos`, `tanh`, `erf`, `atan`, `abs`, `step`, `sigmoid`, `max`, `min`, `pow`, and `where(cond, a, b)`. Usable as: (1) 1-input pointwise fluid ops with the declared input name (for example, `defop Half(t) = t * 0.5`), (2) 2–3 input FFN/GEMM merge epilogues (`{ gate: FC(...); up: FC(...) } -> SwiGLUMod`, participating in `OP_FC_TWIN_FUSED`), (3) Attention hooks `GQA(..., score=..., mask=..., attn_norm=...)` where `score=`/`attn_norm=` accept `(s, q, k, h, nh, seq[, w])` and `mask=` accepts `(q, k, h, nh, seq)` via standalone PTX `mma.sync` Tensor Core + Warp JIT, and (4) SSM hooks `GatedDeltaNet(..., decay=..., beta=..., state_update=...)` over `(a|x[, w])`, `(b|x[, w])`, and `(s, k, v, u, g, b)` compiled into 16-step Checkpointed Adjoint JIT. |
| | `Softplus` | None | Smooth pointwise activation, registered as a math expression without CUDA snippets |
| **Pointwise Fluid** | `SiLU` | None | Sigmoid Linear Unit: $x \cdot \sigma(x)$ |
| | `ReLU` | None | Rectified Linear Unit: $\max(0, x)$ |
| | `ReLU2` | None | Squared ReLU: $\max(0, x)^2$ (Primer / Nemotron) |
| | `Snake` | `alpha=1.0` (must be positive) | Periodic activation: $x + \sin^2(\alpha x)/\alpha$; formula-only fused operator used in BigVGAN ([Lee et al., 2023](https://arxiv.org/abs/2206.04658)) |
| | `SwishW` | `init_w=1.0` | Learnable per-channel Beta-Swish: $x \cdot \sigma(w_c x)$ ([Ramachandran et al., 2017](https://arxiv.org/abs/1710.05941)); registered purely via math formulas (`fwd_expr`, `bwd_expr`, `bwd_w_expr`) with zero handwritten CUDA |
| | `CELU` | `alpha=1.0` | Continuously Differentiable ELU: $\max(x,0) + \alpha(e^{\min(x,0)/\alpha}-1)$ ([Barron, 2017](https://arxiv.org/abs/1704.07483)); formula-only fused op |
| | `SELU` | None | Self-Normalizing Scaled ELU: $\lambda(\max(x,0) + \alpha(e^{\min(x,0)}-1))$ ([Klambauer et al., NeurIPS 2017](https://arxiv.org/abs/1706.02515)); formula-only fused op |
| | `QuickGELU` | `beta=1.702` | Fast Sigmoid-approximated GELU: $x \cdot \sigma(\beta x)$ (OpenAI CLIP, [Radford et al., ICML 2021](https://arxiv.org/abs/2103.00020)); formula-only fused op |
| | `GELUExact` | None | Exact `erf`-based GELU: $\frac{1}{2}x(1 + \text{erf}(x/\sqrt{2}))$ ([Hendrycks & Gimpel, 2016](https://arxiv.org/abs/1606.08415)); formula-only fused op |
| | `StarReLU` | None | Variance-preserving squared ReLU: $\frac{2}{\sqrt{5}}\max(x,0)^2 - \frac{1}{\sqrt{5}}$ (MetaFormer, [Yu et al., TPAMI 2023](https://arxiv.org/abs/2210.13452)); formula-only fused op |
| | `TeLU` | None | Hyperbolic Tangent Exponential Linear Unit: $x \cdot \tanh(e^x)$ ([Fernandez & Mali, 2024](https://arxiv.org/abs/2412.20269)); formula-only fused op |
| | `Smish` | None | Smooth non-monotonic activation: $x \cdot \tanh(\ln(1 + \sigma(x)))$ (Wang et al., Electronics 2022); formula-only fused op |
| | `Serf` | None | Log-Softplus Error activation: $x \cdot \text{erf}(\text{softplus}(x))$ ([Nag et al., WACV 2023](https://arxiv.org/abs/2108.09598)); formula-only fused op |
| | `Logish` | None | Non-monotonic log-sigmoid product: $x \cdot \ln(1 + \sigma(x))$ ([Zhu et al., 2021](https://arxiv.org/abs/2102.07850)); formula-only fused op |
| | `ISRU` | `alpha=1.0` | Inverse Square Root Unit: $x / \sqrt{1 + \alpha x^2}$ ([Carlile et al., 2017](https://arxiv.org/abs/1710.09967)); formula-only fused op |
| | `ISRLU` | `alpha=1.0` | Inverse Square Root Linear Unit: $x$ ($x \ge 0$), $x/\sqrt{1+\alpha x^2}$ ($x < 0$) ([Carlile et al., 2017](https://arxiv.org/abs/1710.09967)); formula-only fused op |
| | `Softsign` | None | Smooth polynomial squashing: $x / (1 + \|x\|)$ (Bergstra et al., 2009; Glorot & Bengio, 2010); formula-only fused op |
| | `ArcTan` | None | Smooth bounded inverse tangent: $\arctan(x)$; formula-only fused op |
| | `LogSigmoid` | None | Overflow-safe $\ln(\sigma(x))$; formula-only fused op |
| | `SirenW` | `init_w=1.0` | Learnable per-channel frequency SIREN: $\sin(w_c x)$ ([Sitzmann et al., NeurIPS 2020](https://arxiv.org/abs/2006.09661)); formula-only learnable op |
| | `SnakeW` | `init_w=1.0` | Learnable log-frequency Snake: $x + e^{-w_c}\sin^2(e^{w_c}x)$ ([Ziyin et al., 2020](https://arxiv.org/abs/2006.08195); [Lee et al., BigVGAN 2023](https://arxiv.org/abs/2206.04658)); formula-only learnable op |
| | `MishW` | `init_w=1.0` | Learnable per-channel $\beta$-Mish: $x \cdot \tanh(\text{softplus}(w_c x))$ ([Misra, BMVC 2020](https://arxiv.org/abs/1908.08681)); formula-only learnable op |
| | `ErfAct` | `init_w=1.0` | Trainable non-monotonic activation: $x \cdot \text{erf}(e^{w_c x})$ ([Biswas et al., 2021](https://arxiv.org/abs/2109.04386)); formula-only learnable op |
| | `PSerf` | `init_w=1.0` | Parametric Serf with learnable per-channel slope: $x \cdot \text{erf}(\text{softplus}(w_c x))$ ([Biswas et al., 2021](https://arxiv.org/abs/2109.04386)); formula-only learnable op |
| | `LeakyReLU` | `alpha=0.01` | Leaky ReLU with custom slope on negative axis |
| | `ELU` | `alpha=1.0` | Exponential Linear Unit: $\alpha(e^x - 1)$ for $x < 0$ |
| | `GELU` | None | Fast Tanh Gaussian Error Linear Unit |
| | `Mish` | None | Mish Self-Regularized Activation: $x \cdot \tanh(\ln(1 + e^x))$ |
| | `HardSwish` | None | Piecewise Linear Hard Swish: $x \cdot \text{clip}(x + 3, 0, 6) / 6$ |
| | `HardSigmoid` | None | Piecewise Linear Hard Sigmoid: $\text{clip}(x + 3, 0, 6) / 6$ |
| | `Tanh` | None | Standard Hyperbolic Tangent |
| | `Sigmoid` | None | Standard Logistic Sigmoid |
| | `SwishBeta` | `beta=1.5` | Parametric Swish: $x \cdot \sigma(\beta x)$ |
| | `Sin` | `freq=1.0` | Periodic Sine Activation for SIREN / PINN |
| | `CosGate` | None | Cosine Modulation: $x \cdot \cos(x)$ |
| | `SoftCap` | `cap=30.0` | Logit/Activation Soft-Capping: $\text{cap} \cdot \tanh(x / \text{cap})$ |
| | `Clamp` | `limit=6.0` | Symmetric value bounding: $\text{clip}(x, -L, L)$ |
| | `Scale` | `fval` (multiplier) | Constant scalar multiply |
| | `LayerScale`| `fval=1e-4` (init scale) | Learnable per-channel diagonal scaling vector initialized to `fval` |
| | `DyT` | `alpha=0.5` | Dynamic Tanh Modulation: $\tanh(\alpha x) \cdot \gamma$ |
| | `PReLU` | `init=0.25` | Learnable per-channel parametric negative slope |
| | `xATLU` | `init=0.5` | Learnable gated interpolation between Linear and SiLU initialized to `fval` |
| | `Drop` | `p=0.1` | In-Register Dropout with bitmask storage |
| | `RoPE` | `theta=10000`, `scale=1`, `low_freq_factor=1.0`, `high_freq_factor=4.0`, `original_context_length=8192`, `mode=1d\|2d`, `mrope_t/h/w` | Rotary Position Embedding ($\omega_i = \theta^{-2i/d}$); `scale>1` enables LLaMA 3 wavelength interpolation (`low_freq_factor`, `high_freq_factor`, `original_context_length`); `mode=2d` (or `spatial_2d=true` / `rope_2d=true`) rotates $(y, x)$ spatial patch coordinates across half-head sub-bands for ViT encoders; optional 3D `M-RoPE` (`mrope_t + mrope_h + mrope_w == d/2`) reads runtime `[t, h, w]` coordinates |
| | `Add` / `Mul` | None | Branch merge operators (`{ a, b } -> Add` or `Mul`); supports exact shape match inside fused Twin-GLU / Plasma groups and spatial broadcast $[B, H, W, C] \circ [B, 1, 1, C]$ (e.g. `AdaLN-Zero` gates & UNet `temb` bias) |

`SoftmaxCE`, `SoftmaxFocal`, and `SoftmaxMSE` are terminal training-loss operators
that consume logits and integer class labels (`uint8_t` via `tkm_runtime_step`, or arbitrary-vocabulary `int32_t` with `ignore_index < 0` padding masks via `tkm_runtime_step_i32` / `tkm_runtime_step_tokens`). Each computes its own warp-cooperative stable
softmax over arbitrary class counts (including $> 256$ LLM vocabularies); do not put a separate `Softmax` immediately before one of these sinks.
`SoftmaxMSE` uses the one-hot Brier-score objective and averages over classes and
batch rows. `SoftmaxFocal(gamma)` defaults to `gamma=2.0`.
`Softmax` is now the standalone activation; models that used the former
`Softmax` alias for cross-entropy should use `SoftmaxCE`.
`MSELoss` (aliases `L2Loss`, `FlowLoss`) is the terminal continuous regression sink used by `tkm_runtime_step_regression` and `tkm_runtime_step_diffusion`.
