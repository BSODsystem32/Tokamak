# Case Study: From Custom Architecture Research to Production Without the Triton Quagmire

> **Core Thesis**: Modern ML researchers should spend their time designing and validating new architectures—not fighting block-level tiling, shared-memory bank conflicts, and hand-derived backward passes in Triton ("fake Python, real block-level CUDA") only to rewrite the model a second time in C++ for serving.

---

## 1. The Research-to-Production Gap

When a researcher invents a non-standard architecture—such as a custom attention score bias + soft-cap, a sliding-window mask, a modified SwiGLU epilogue, or a hybrid **GatedDeltaNet (SSM) + GQA + Sparse MoE** block—standard stacks force a painful three-stage tax:

| Stage | Conventional Stack (PyTorch + Triton + Serving Engine) | Tokamak (`tkm`) |
| :--- | :--- | :--- |
| **1. Prototype** | PyTorch eager mode: easy to write, but suffers severe kernel-launch overhead and explodes VRAM on un-fused intermediates. | Declare the architecture and custom `defop` math directly in a `.tkm` file (or visually in `tkm studio`). |
| **2. Accelerate** | Drop into **Triton** (or raw CUDA): manually manage `BLOCK_M`/`BLOCK_N`/`BLOCK_K`, pointer strides, masks, SRAM staging, **and hand-derive + debug the entire backward pass** inside `torch.autograd.Function`. | **Automatic**: Tokamak derives exact symbolic partial derivatives, verifies them via 4th-order Richardson FD ($< 10^{-11}$), runs horizontal GEMM merge + vertical `PlasmaGroup` fusion, plans a zero-fragmentation **Static Arena**, compiles via in-memory **NVRTC**, and captures the entire Fwd + Bwd + AdamW step into a single **`cudaGraphExec_t`**. |
| **3. Ship to Production** | Rewrite the model again in C++/CUDA for vLLM, TensorRT-LLM, or a custom serving stack. | **Zero rewrite**: the exact same single C binary (`tkm` / `libtkm` / `tkm_serve`) compiles, trains, exports standalone `.cu` + `arena.json`, and serves over OpenAI-compatible HTTP/SSE with Paged KV-Cache. |

Running smoothly on a 6 GB consumer laptop GPU is **not** the primary goal—it is the natural side-effect of eliminating framework bloat, intermediate VRAM traffic, and host-side launch overhead.

---

## 2. Walkthrough A: Custom Attention Hook + Causal Window + SwiGLU Epilogue

Suppose you want to test **three simultaneous architectural modifications** in one block:
1. An ALiBi + Gemma-2 SoftCap attention score hook (`AlibiSoftCap`)
2. A local causal sliding window mask (`CausalWin`)
3. A custom Twin-FC gating epilogue (`SwiGLUMod`)

### What it takes in Tokamak (11 lines of `.tkm`)
```yaml
defop AlibiSoftCap(s, q, k, h, nh) = 30.0 * tanh((s - pow(2.0, -8.0 * (h + 1.0) / nh) * (q - k)) / 30.0)
defop CausalWin(q, k)              = where(q >= k && (q - k) < 16, 1.0, 0.0)
defop SwiGLUMod(g, u)              = silu(g) * (u + 0.1 * tanh(u))

input: 1x16x64
flow:
  attn: { q: FC(64); k: FC(64); v: FC(64) } -> GQA(q=2, kv=2, d=32, score=AlibiSoftCap, mask=CausalWin) -> FC(64)
  ffn:  { gate: FC(128); up: FC(128) } -> SwiGLUMod -> FC(64) -> FC(10) -> SoftmaxCE
```

> **Scope of both walkthroughs.** The examples below preserve the original
> observations. The 0.212 ms custom-attention run has no complete receipt.
> The hybrid rate of 6,151 samples/s at 0.650 ms implies about four samples
> per step, but the original batch is unconfirmed. Keep each separate from
> the [versioned B16 measurements](BENCHMARKS.md#paired-comparisons) and
> the saved Studio examples.

### What Tokamak's Compiler Does Automatically
- **Symbolic Differentiation & Gradcheck**: Automatically differentiates `AlibiSoftCap` with respect to `s` and `SwiGLUMod` with respect to `(g, u)`, applying DAG Common Subexpression Elimination (CSE). Verified against 4th-order Richardson numerical differentiation (`1.53e-12` max abs error on `AlibiSoftCap`).
- **Horizontal & Vertical Fusion**: Merges `q/k/v` into a single `FC_QKV3x` GEMM and `gate/up` into a single `FC_Twin2x` GEMM, fusing `AlibiSoftCap` + `CausalWin` directly inside the FlashAttention-2 PTX `mma.sync` JIT kernel and `SwiGLUMod` directly into a Twin-FC epilogue `PlasmaGroup`.
- **Historical arena and timing.** This example packed all activations into a deterministic **1.02 MB** Static Arena (0 runtime `cudaMalloc`, 0 allocator fragmentation) and ran forward, backward and the optimizer in **0.212 ms/step** on an RTX 3060 Laptop GPU (`sm_86`).

---

## 3. Walkthrough B: Hybrid State-Space + Attention + Sparse MoE (`models/tiny_hybrid_ssm.tkm`)

Combining **depthwise Causal Conv1D + GatedDeltaNet (Linear-time SSM) + Grouped-Query Attention + Sparse MoE (with Shared Expert Gate)** is notoriously painful to fuse in Python/Triton because it mixes recurrent state updates, attention tiles, and sparse expert routing.

In Tokamak, [`models/tiny_hybrid_ssm.tkm`](../models/tiny_hybrid_ssm.tkm) declares the entire hybrid architecture in **36 lines**:
- **Compiler output**: 22 live nodes collapsed into **10 `PlasmaGroups`** and **5 unique deduplicated kernels** (`-5` deduped).
- **Static Arena**: **768.3 KB** deterministic activation arena.
- **Historical training throughput (RTX 3060 Laptop `sm_86`, CUDA 13.3)**: **0.650 ms/step** (**6,151 samples/sec**) inside a single CUDA Graph—with **0 errors** across all 4 `compute-sanitizer` tools (`memcheck`, `initcheck`, `synccheck`, `racecheck`) and **0 register spills** across `sm_75` through `sm_120`.

---

## 4. Try It Yourself (Zero GPU Required)

1. **In your browser (no install, no GPU)**: Open the **[Tokamak Studio Interactive Static Demo](https://bsodsystem32.github.io/Tokamak/)** to inspect `v14 Custom Attention`, `Research: Hybrid GDN+GQA+MoE`, `Research: Exotic Llama`, the 2D Static Arena Memory Map, generated NVRTC CUDA C++, and Formula Lab Richardson gradchecks.
2. **Locally on any CUDA GPU (1 command)**:
   ```bash
   # Inspect environment and run the Studio locally
   tkm doctor
   tkm studio --open

   # Verify analytical CUDA gradients against finite-difference calculus
   tkm numcheck

   # Run the built-in training suite with its own synthetic inputs
   tkm bench
   ```
3. **Ship the same binary to production**:
   - **Pure-C SDK**: `#include <tkm.h>` via `pkg-config tokamak` or CMake `find_package(Tokamak REQUIRED)` (see [`examples/sdk_minimal.c`](../examples/sdk_minimal.c)).
   - **HTTP/SSE Serving**: `tkm_serve --model-dir <dir> --paged-kv` with `/livez`, `/readyz`, Docker ([`deploy/Dockerfile`](../deploy/Dockerfile)), and systemd ([`deploy/tokamak-serve.service`](../deploy/tokamak-serve.service)).
