# Tokamak Architecture & Internal Design

This document details the compiler passes, memory management, GPU execution pipeline, and two-tier verification architecture of the Tokamak engine.

---

## 1. Compiler Pipeline Overview

```text
[.tkm Source]
     │
     ▼  Pass 1: Parser & Loop Macro Expander
[Linear SSA IR Tape (TkmNode[])]
     │
     ▼  Pass 2: Shape Inference & Compile-Time Guard Pass
[Validated Dimensions (N, H, W, C)]
     │
     ▼  Pass 3: Rule-Table Peephole Optimizer (tkm_registry.c)
  ├── 3.1 Horizontal Merges (Sibling FCs -> 1x GEMM)
  └── 3.2 Vertical Plasma Confinement (Pre-Norm + Norm + Post-Norm)
     │
     ▼  Pass 4: 256-Byte Aligned Static Arena & Register Confinement Planner
[Disjoint Materialized Slots + 0-Byte Register-Only Internals]
     │
     ▼  Pass 5: Bi-Directional NVRTC CUDA C++ Codegen
[In-Memory PTX String with Multi-Tier Sub-Warp / CTA / Chunked Kernels]
     │
     ▼  Pass 6: GPU Ignite & CUDA Graph Capture
[cudaGraphExec_t Engine Locked in VRAM]
```

---

## 2. Two-Pass Peephole Optimizer

### 2.1 Horizontal Fusion (Sibling Merge)
When the fuser detects that multiple parallel branches sharing identical inputs contain linear projections of matching shapes, it merges them into a single matrix multiplication:
* **2-Way SwiGLU Merge**:
  `{ gate: FC(1024) -> SiLU, up: FC(1024) } -> Mul`  
  $\implies$ Single `FC_Twin2x(2048)` GEMM. The NVRTC kernel loads the left and right halves from the single buffer into registers (`vl`, `vr`), applies asymmetric branch activations in-register, and executes `vl * vr` without intermediate VRAM traffic.
* **3-Way GQA QKV Merge**:
  `{ q: FC(512) -> QKNorm -> RoPE, k: FC(128) -> QKNorm -> RoPE, v: FC(128) } -> GQA`  
  $\implies$ Single `FC_QKV3x(768)` GEMM. The subsequent `QKV-Prep` NVRTC kernel performs in-place Bias addition, per-head sub-warp QK-RMSNorm (storing independent per-head `save_istd[row * num_qk_heads + head]`), and 2D RoPE rotation ($\theta^{-2i/d}$ with optional LLaMA-3 wavelength scaling) in a single pass. Unfused 3-input `GQA`, standalone `Mul`, `RoPE`, and `QKNorm` are also supported directly when horizontal fusion is disabled or bypassed.

### 2.2 Vertical Plasma Confinement & Topological Launch
Fluid pointwise and normalization operators following an anchor are grouped into a `PlasmaGroup`. A group can contain:
$$\text{Input} \to [\text{Pointwise Pre-Norm}] \to [\le 1\text{ Normalization Barrier}] \to [\text{Pointwise Post-Norm}] \to \text{Output}$$
Intermediate values are kept strictly inside GPU 32-bit registers (`float2 v`), completely bypassing Global Memory. To preserve SSA dataflow dependencies across multi-branch residual merges (`Add` / `Mul`), each `PlasmaGroup` is scheduled at its terminal `out_node_id`, guaranteeing all sibling input branches have materialized before the fused kernel executes.

---

## 3. Zero-Memory Register Micro-Replay

Standard autograd engines save intermediate activations to VRAM during the Forward pass to evaluate derivatives during Backward. For long chains (e.g., `RMSNorm -> SiLU -> Add -> LayerScale -> Drop -> GELU`), this wastes significant memory bandwidth.

Tokamak employs **In-Register Symbolic Micro-Replay**:
1. During Forward, Tokamak saves only minimal sufficient state: normalized `xhat` (plus `save_istd`) at normalization barriers and 1-bit per-channel dropout masks (`save_mask`).
2. During Backward, the NVRTC kernel reconstructs forward pre-activations in registers across arbitrary pointwise ops, residual branch merges (`branch_in`), and saved dropout masks:
   ```cuda
   float2 pre_act = fmaf(xhat, gamma, beta);
   float2 act_val = silu_fwd(pre_act);
   ```
3. Derivatives are evaluated directly using these replayed register values, eliminating intermediate activation VRAM reads and writes.

---

## 4. Static Arena Planner & Per-Runtime Isolation

Tokamak plans activation and gradient memory statically at compile time:
* **Zero-Byte Register Confinement**: Every node internal to a `PlasmaGroup` (`i != out_node_id`) is marked `Register-Only` (`out_buf_id = -1`, `out_bytes = 0`), consuming **0 bytes** of VRAM.
* **256-Byte Aligned Disjoint Materialized Slots**: Anchor outputs and `PlasmaGroup` terminal outputs receive disjoint 256-byte-aligned slices in `d_arena` and `d_grad_arena`, preserving forward activations needed by backward Tensor Core GEMMs and FlashAttention without runtime `cudaMalloc` / `cudaFree` calls.
* **Per-Runtime Device State**: Optimizer tensor descriptors (`d_sgd`), cuBLAS workspaces, streams, and captured `cudaGraphExec_t` instances are owned exclusively by each `TkmRuntime`, allowing multiple independent runtimes to coexist without constant-memory collisions.

---

## 5. Multi-Tier Reductions & 2-Pass Tensor Core FlashAttention-2

### 5.1 Arbitrary-Width Deadlock-Free Normalization Hierarchy
* **Sub-Warp Multi-Row Packing ($C_2 \le 32$, i.e., $C \le 64$)**: A 256-thread block packs $256 / C_2$ rows simultaneously using `subwarp_reduce_sum` (`__shfl_xor_sync`).
* **Single-Row CTA Shared-Memory Reduction ($32 < C_2 \le 256$, i.e., $64 < C \le 512$)**: One 256-thread CTA reduces a row across warps via `block_reduce_sum_256`.
* **Register-Chunked Wide-Channel CTA ($C_2 > 256$, i.e., $C > 512$)**: Each thread holds $K_{\text{vec}} = \lceil C_2 / 256 \rceil$ `float2` pairs in registers, accumulating local sums before a single CTA-wide reduction.
* **Two-Pass Centered Variance**: `LN` and `BN` evaluate $\mu = \mathbb{E}[x]$ first and then $\sigma^2 = \mathbb{E}[(x - \mu)^2]$, preventing catastrophic cancellation on large-offset activations.

### 5.2 2-Pass WMMA `16x16x16` GQA FlashAttention-2
* **Forward**: Computes exact online-softmax attention in Tensor Core `16x16x16` tiles with `SMEM_PAD_16 = 24` bank-conflict-free shared-memory padding, saving per-head log-sum-exp $L = m + \ln \ell$.
* **Backward Pass 1 (`k_gqa_flash_attn_tc_bwd_dq`)**: Query-centric Tensor Core pass computing row-wise $D_i = \sum_d dO_{i,d} O_{i,d}$ and exact $dQ$ with zero atomic operations.
* **Backward Pass 2 (`k_gqa_flash_attn_tc_bwd_dkv`)**: KV-centric Tensor Core pass iterating over all query heads in each GQA group ($g = Q_H / KV_H$) and reducing exact $dK$ and $dV$ in registers before writing once to global memory.

---

## 6. Decoupled Two-Tier Verification Suite (`tkm_audit`)

To prevent kernel indexing, shared-memory, fusion, or CUDA Graph bugs from corrupting or masking mathematical gradient checks, Tokamak separates verification into two independent tiers (`tests/`):

1. **Layer 1 — Zero-Calculus Engine, Memory, Fusion & CUDA Graph Audit (`tkm_audit_engine.cu`)**:
   * Static arena alignment/disjointness, `Register-Only` confinement, kernel ABI binding checks, and in-memory NVRTC PTX compilation checks.
   * Staircase reduction boundary probes ($C = 32 \dots 514$), causal/batch `0-ULP` cross-talk probes, per-head `QKNorm` `save_istd` isolation, fused-vs-unfused compiler equivalence, `+=` multi-branch gradient accumulation, CUDA Graph Driver API node inspection (`cuGraphKernelNodeGetParams`), and multi-runtime SGD isolation.
2. **Layer 2 — Multi-Tier Mathematical & Boundary Stress Verification (`tkm_cpu_ref.c`, `tkm_audit_math.c`)**:
   * **Stage-A Self-Verified FP64 Reference**: Pure-C `double` reference for all 64 operators and composite graphs, self-verified against 4th-order Richardson extrapolated central differences to $< 10^{-9}$ relative error.
   * **Stage-B GPU vs. FP64 Ground Truth**: Full forward, input-gradient (`dX`), and parameter-gradient (`dW`, `dbias`, `dw_vec`, `dbeta`) verification, plus closed-form adjoint/null-space/Euler invariants, frozen-seed directional derivatives, and extreme numerical stress regimes (`0`, subnormals, `2048 ± 2` cancellation, `±120` saturation).
