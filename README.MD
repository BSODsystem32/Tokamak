<div align="center">
  <img src="assets/logo.png" width="220" alt="Tokamak Logo" />
  <h1>⚡ Tokamak (tkm)</h1>
  <p><b>Bare-Metal Markup-to-CUDA Graph JIT Compiler & Deep Learning Engine</b></p>
  <p><i>Zero Python. Zero PyTorch. Zero LLVM. Pure C & NVRTC.</i></p>
  <p><b>Current release: v14.0.0</b></p>
</div>

---

## 💡 What is Tokamak?

**Tokamak (`tkm`)** is an ultra-lightweight, high-performance deep learning JIT compiler designed for researchers and hackers who want to build custom neural network architectures like puzzle blocks—**without being forced into the heavy Python / PyTorch / Triton ecosystem.**

You write your model architecture in a clean `.tkm` markup DSL. Tokamak parses the computational DAG, automatically infers all tensor shapes, applies a two-pass peephole fusion optimizer (horizontal GEMM merge + vertical register confinement), and compiles the entire forward, backward, and optimizer pipeline into **native CUDA C++ via in-memory NVRTC**—finally launching as a **single, zero-CPU-overhead `cudaGraphExec_t`**.

See [CHANGELOG.md](CHANGELOG.md) for release notes and version highlights (`v3.0.0` – `v14.0.0`).

---

## 🚀 Key Highlights

* **Pure Markup DSL (`.tkm`)**: Express complex multi-branch architectures (`{ branch, skip } -> Add`), loop macro expansion (`layer x 12: { ... }`), and custom exotic activations in seconds.
* **Auto Shape Inference**: Never manually compute `Flatten` offsets, Conv padding, or FC input dimensions again.
* **Two-Pass Peephole Fuser**:
  * **Horizontal Fusion**: Merges parallel sibling projections into single GEMMs (e.g., 2-way SwiGLU / GeGLU $\to$ single `2x GEMM`; 3-way GQA QKV $\to$ single `3x GEMM`).
  * **Vertical Plasma Confinement**: Fuses Pointwise + Normalization + Residual-Add into single-launch NVRTC kernels, eliminating up to **89% of intermediate VRAM traffic**.
  * **Algebraic Scale & Identity Folding**: Dead-code elimination for no-op scales and dropouts.
* **First-Principles Numerical Finite-Difference Calculus Verification (`tkm numcheck`)**:
  Validates analytical CUDA gradients directly against numerical secant limits $\lim_{\epsilon \to 0} \frac{\mathcal{L}(x+\epsilon) - \mathcal{L}(x-\epsilon)}{2\epsilon}$ in hardware registers.
* **Zero-Memory Register Micro-Replay**: Backpropagation reconstructs intermediate activations in hardware registers rather than saving multi-megabyte activation maps to VRAM.
* **100% Deadlock-Free Sub-Warp Reduction**: Guaranteed convergence across arbitrary channel counts without intra-warp divergence.
* **Hardware Tensor Core (WMMA 16x16x16) GQA FlashAttention-2**: Hardware `mma_sync` acceleration for both Forward and Backward attention matrices in native `FP16` and `BF16` (`sm_80+`) with bank-conflict-free shared memory.
* **Native `BF16`, `FP8` (`E4M3FN`/`E5M2`) & Multi-GPU Parallelism (`v13.0.0`)**: Full `BF16` NVRTC/cuBLAS/WMMA training & inference pipeline, `FP8` weight storage with `sm_89+` `cublasLtMatmul` Tensor Core GEMMs (and `sm_80+` tiled dequant fallback), plus single-node multi-GPU Pipeline Parallelism (`TkmPipelineEngine` over NVLink/PCIe P2P or pinned host fallback) and Column/Row Tensor Parallelism collectives.
* **Multi-Scheme PRNG Engine**: Built-in support for `pcg32`, `philox4x32_7`, `wang_xorshift32`, and `xorshift32`—selectable globally or per-operator.
* **Universal Programmable `defop` & Hook System (`v14.0.0`)**: Define multi-variable formulas with comparisons (`<, <=, >, >=, ==, !=, &&, ||`), `softplus`, `clamp`, and automatic symbolic partial derivatives directly in `.tkm` headers or C API (`tkm_graph_register_multivar_op`). Inject custom hooks into **Attention** (`GQA(..., score=..., mask=..., attn_norm=...)` via standalone zero-header PTX `mma.sync` Tensor Core + Warp fallback JIT for Gemma-2 SoftCap, ALiBi, custom masks, Sigmoid/ReLU Attention, and learnable per-head `w`), **GEMM/FFN Epilogues** (2–3 input `defop(g, u[, r][, w])` fused into `OP_FC_TWIN_FUSED` and `PlasmaGroup`), and **SSM / GatedDeltaNet** (`decay=`, `beta=`, `state_update=` compiled into 16-step Checkpointed Adjoint JIT for Mamba / GLA / RetNet / DeltaNet research).
* **Zero-Recompile Custom Operators (`defop` + Symbolic Auto-Diff + AST CSE, `v13.2.0`)**: Define custom pointwise or learnable-weight (`w`) research operators directly in `.tkm` headers (`defop MyAct(x, w) = x * tanh(log1p(exp(w * x)))`) or via the C API (`tkm_register_formula_op`). Tokamak automatically derives `df/dx` and `df/dw` via symbolic differentiation, eliminates duplicate transcendentals via DAG CSE + strength reduction (`pow(u,2)` $\to$ `u*u`, `1/sqrt(u)` $\to$ `rsqrtf(u)`), and fuses them into native `PlasmaGroup` kernels with zero performance penalty.
* **Structural Kernel Deduplication, Infer-Only JIT & 128-bit Vectorization (`v13.2.0`)**: Deduplicates structurally identical `PlasmaGroup` kernels across repeated layers (e.g. 28-layer Transformer: `225 -> 6` unique kernels, **97.3% deduplicated**, **11.0 KB** infer-only CUDA source), skips backward kernel compilation under inference mode (`TKM_INFER_ONLY`), and accelerates pure pointwise chains with **128-bit `uint4` (8× FP16/BF16)** vectorized loads/stores using true PTX `ld.global.nc` (`__ldg` / `__ldg_u4`).
* **Zero-Dependency Local Web Studio (`tkm studio`, `v13.3.0`)**: Pure-C WinSock2/POSIX local HTTP server embedded directly inside `tkm.exe` with a zero-CDN multilingual (**繁體中文 / English / 日本語**) HTML5/SVG/Canvas single-page UI (works offline and over SSH port-forwarding on headless GPU servers). Includes a **Bidirectional Visual Block Builder $\leftrightarrow$ `.tkm` Canvas** (drag-and-drop blocks, port-to-port residual/branch wiring, live GPU `PlasmaGroup` / `VEC4` / `DEDUP` fusion overlay, live GPU benchmarking), an interactive **Formula Lab** (live $f(x)$, $f'(x)$, $\partial f/\partial w$ curves, symbolic auto-diff, 4th-order Richardson gradcheck, DAG CSE CUDA preview, one-click addition into the Visual Block Palette), and a searchable **Operator Registry**.

---

## 🧩 The `.tkm` Markup Language

### Example 1: 4-Layer Transformer with GQA, QK-Norm, RoPE, and Asymmetric FFN
```yaml
input: 1x256x512
prng : pcg32

flow:
  layer x 4: {
    # 1. Pre-RMSNorm + GQA FlashAttention + Post-Attn Soft-Capping + Residual
    attn: {
      branch: RMSNorm -> {
        q: FC(512) -> QKNorm -> RoPE
        k: FC(128) -> QKNorm -> RoPE
        v: FC(128)
      } -> GQA(q=8, kv=2, d=64) -> FC(512) -> SoftCap(50.0) -> LayerScale -> Drop(0.1)
      skip: Identity
    } -> Add

    # 2. Pre-RMSNorm + Asymmetric Twin-Branch SwiGLU FFN + DyT Modulation + Residual
    ffn: {
      branch: RMSNorm -> {
        gate: FC(1024) -> SoftCap(30.0) -> CosGate -> SiLU
        up  : FC(1024) -> ReLU2
      } -> Mul -> FC(512) -> DyT(0.5) -> Drop(0.1)
      skip: Identity
    } -> Add
  }

  head: RMSNorm -> FC(10) -> SoftmaxCE
```

### Example 2: ResNet-CNN with Mixed Anti-Aliased Pooling & Live GPU Augmentation
```yaml
input: 28x28x1
prng : philox

flow:
  # Fused 2D Coordinate & Pixel Augmentation (0 Shared Memory, auto-bypassed during eval!)
  aug: RandShift(2) -> RandRotate(10.0) -> RandScale(0.10) -> RandElastic(1.6, r=4) -> RandBrightness(0.1) -> RandContrast(0.1) -> RandNoise(0.03)

  c1: Conv(c=32, k=3, p=1) -> BN -> Mish -> MixPool(2, ratio=0.85)
  c2: Conv(c=64, k=3, p=1) -> BN -> HardSwish -> MixPool(2, ratio=0.85)

  res: {
    branch: Conv(c=64, k=3, p=1) -> BN(0.35) -> SiLU
    skip  : Identity
  } -> Add

  head: Flatten -> {
    gate: FC(512) -> SiLU
    up  : FC(512)
  } -> Mul -> LN -> PReLU(0.2) -> Drop(0.2) -> FC(10) -> SoftmaxCE
```

---

## 🛠️ Project Structure

```text
tkm/
├── include/
│   ├── tkm.h               # Core IR, Unified ABI Signature table & Public C APIs
│   ├── tkm_tokenizer.h     # Optional Standalone Pure-C ByteLevel & SentencePiece BPE API
│   ├── tkm_grammar.h       # Optional Standalone Pure-C EBNF & JSON Schema Grammar API
│   ├── tkm_image.h         # Optional Standalone Pure-C PNG/JPEG/BMP/PPM Codec & VLM API
│   └── tkm_audio.h         # Optional Standalone Pure-C WAV/Resampler/RFFT/Slaney-Mel API
├── examples/
│   ├── hf_common.h         # Shared HF/GGUF LLM config, safetensors inspector & DSL synthesizer
│   ├── hf_vlm_common.h     # Shared HF & mmproj.gguf ViT config & multimodal encoder helpers
│   ├── hf_whisper_common.h # Shared OpenAI Whisper Conv1D Encoder + CrossGQA Decoder helpers
│   ├── hf_diffusion_common.h # Shared Pure-C Diffusers CLIP + UNet/DiT + AutoencoderKL VAE helpers
│   ├── mnist_idx.c         # External C ABI caller using raw MNIST IDX files
│   ├── cifar10_bin.c       # External C ABI caller for CIFAR-10 binary batches
│   ├── hf_llm_chat.c       # Generic zero-Python HF/GGUF runner (+ Speculative, Grammar, MoE)
│   ├── hf_vlm_chat.c       # Zero-Python Multimodal VLM runner (HF & mmproj.gguf + PNG/JPEG)
│   ├── hf_whisper_asr.c    # Zero-Python OpenAI Whisper Speech-to-Text runner (WAV -> Text)
│   ├── hf_diffusion.c      # Zero-Python Text-to-Image Diffusion / Flow runner (PNG output)
│   ├── tkm_serve.c         # Pure-C OpenAI Server (Paged KV, Vision, Whisper, /v1/images/generations)
│   ├── tiny_llm_train.c    # Pure-C Tiny-Llama AdamW pre-training, resume & generation
│   ├── tiny_diffusion_train.c # Pure-C DiT / UNet Rectified-Flow trainer & PNG grid sampler
│   ├── qlora_finetune.c    # Pure-C QLoRA fine-tuner (standalone + HF PEFT exporter)
│   └── align_finetune.c    # Zero-extra-VRAM Single-Base SFT / DPO / SimPO / Online GRPO aligner
├── docs/
│   ├── ARCHITECTURE.md     # Compiler passes, Paged KV, MoE, Whisper, SSM & Two-Tier Audit
│   ├── C_API.md            # Host-side C ABI, Paged KV, Alignment, Multimodal & Checkpoints
│   ├── CONTRIBUTING_OP.md  # Formula-only & learnable w operator authoring guide
│   ├── SPEC_DSL.md         # Complete .tkm language & 79-operator specification
│   └── TRADEMARK.md        # Branding and redistribution policy
├── src/
│   ├── tkm_registry.c      # [Contributor Hub] Operator Specs & Fusion Rules
│   ├── tkm_core.c          # DSL Parser, Hierarchical Scopes & Liveness Arena Planner
│   ├── tkm_codegen.c       # Table-Driven Bi-Directional NVRTC CUDA C++ Generator
│   ├── tkm_safetensors.c   # Zero-Dependency Pure-C mmap .safetensors Loader & Exporter
│   ├── tkm_gguf.c          # Zero-Dependency Pure-C mmap .gguf v2/v3 Inspector & Loader
│   ├── tkm_tokenizer.c     # Standalone Pure-C HuggingFace & GGUF BPE Engine
│   ├── tkm_grammar.c       # Standalone Pure-C EBNF Pushdown Automaton & JSON Schema Compiler
│   ├── tkm_image.c         # Standalone Pure-C PNG/JPEG/BMP/PPM Decoder & VLM Preprocessor
│   ├── tkm_audio.c         # Standalone Pure-C WAV Decoder, Sinc Resampler & Slaney Mel Frontend
│   ├── tkm_gpu_internal.cuh # Shared Zero-RDC GPU Runtime Structs & Cross-TU Kernel Prototypes
│   ├── tkm_sampling_helpers.cuh # Shared Device Top-K / Top-P CDF & Grammar Bitmask Helpers
│   ├── tkm_v11_kernels.cuh # Conv1D, CrossGQA, GatedDeltaNet SSM & Positional Kernels
│   ├── tkm_v12_kernels.cuh # TimeEmbed, GroupNorm, AdaLN, Spatial Attn & MSELoss Kernels
│   ├── tkm_nvrtc.cu        # NVRTC Compiler, Persistent SHA-256 CUBIN/PTX Disk Cache & PTX Audit
│   ├── tkm_quant_moe_kernels.cu # WMMA W4A16/W8A16 Quantized GEMMs & Token-Grouped Sparse MoE
│   ├── tkm_gpu.cu          # Core CUDA Graph Runtime, Dynamic Optimizer, GradAccum & LR Scheduler
│   ├── tkm_kv_infer.cu     # Stateful KV-Cache, Speculative Decoding, VLM & DPO/SimPO/GRPO
│   ├── tkm_paged_kv.cu     # Block-Table Paged KV-Cache, CoW Prefix Sharing & Continuous Batching
│   ├── tkm_diffusion.cu    # Generative Diffusion, Flow-Matching Training & 4-Solver CFG Sampling
│   ├── tkm_lora_moe_audit.cu # Safetensors Quant/LoRA/MoE Bridges, Host Offload & Audit Probes
│   ├── tkm_studio.c        # Pure-C Local Web Studio HTTP Server & JSON APIs (v13.3.0)
│   ├── tkm_studio_ui.h     # Embedded Zero-Dependency HTML5/JS/Canvas Studio UI
│   └── main.c              # Standalone CLI Entry (tkm.exe / tkm)
├── tests/
│   ├── tkm_audit.h         # Decoupled Layer-1 & Layer-2 verification interface
│   ├── tkm_audit_engine.cu # Layer 1: Zero-calculus NVRTC, Paged KV, MoE, SSM & Graph Audit
│   ├── tkm_cpu_ref.c       # Self-verified FP64 reference (4th-order Richardson FD < 1e-9)
│   ├── tkm_audit_math.c    # Layer 2: GPU-vs-FP64, Alignment, VLM, mmproj, CrossGQA, GDN & MoE
│   ├── tkm_audit_grammar.c # Standalone Constrained EBNF & JSON Schema PDA Audit
│   ├── tkm_audit_image.c   # Standalone PNG/JPEG/BMP/PPM/Base64/SmolVLM Codec Audit
│   ├── tkm_audit_audio.c   # Standalone WAV/Sinc-Resampler/RFFT-400/Slaney-Mel Audio Audit
│   └── audit_main.c        # Unified CLI runner (tkm_audit.exe / tkm_audit)
├── models/
│   ├── resnet_mnist.tkm    # ResNet-CNN markup for MNIST
│   ├── resnet_cifar10.tkm  # ResNet-CNN with 17-op RGB augmentation for CIFAR-10
│   ├── exotic_llama.tkm    # 4-Layer experimental GQA + SwiGLU transformer
│   ├── tiny_llama_lm.tkm   # 4-Layer Token-LM with AdamW, Tied Embeddings & SoftmaxCE
│   ├── tiny_qlora_lm.tkm   # 2-Layer W4A16+LoRA Token-LM for standalone QLoRA fine-tuning
│   ├── tiny_moe_lm.tkm     # Reference Sparse Mixture-of-Experts Token-LM
│   ├── tiny_hybrid_ssm.tkm # Reference Hybrid Causal Conv1D + GatedDeltaNet + Shared-MoE + GQA LM
│   ├── tiny_vlm_encoder.tkm # Reference SigLIP/SmolVLM ViT + PosEmbed2D + PixelShuffle encoder
│   ├── tiny_dit_flow.tkm   # Reference AdaLN-Zero + 2D-RoPE + Unpatchify Rectified-Flow DiT
│   ├── tiny_unet_diffusion.tkm # Reference GroupNorm + @skip Concat + Upsample2D Diffusion U-Net
│   └── llama3_style.tkm    # LLaMA 3 8B-shaped decoder graph
├── build.bat               # Windows MSVC Build Script (CLI, DLL, static lib, examples, audit)
├── Makefile                # Linux GCC/NVCC Build Script (tkm, libtkm.so, libtkm.a, tkm_audit)
├── CHANGELOG.md            # Release notes and version highlights (v3.0.0 - v12.2.0)
└── README.MD
```

---

## ⚡ Building & Running

### Windows (MSVC + CUDA 11.6 ~ 13.x)
Open `x64 Native Tools Command Prompt for VS` and run:
```cmd
build.bat
```
This builds **`tkm.exe`** (CLI executable with an optional embedded icon), **`tkm.dll` / `tkm.lib`** (shared library and import library), **`tkm_static.lib`** (static SDK library), C ABI examples (`mnist_idx`, `cifar10_bin`, `hf_llm_chat`, `hf_vlm_chat`, `hf_whisper_asr`, `hf_diffusion`, `tiny_diffusion_train`, `tkm_serve`, `tiny_llm_train`, `qlora_finetune`, `align_finetune`, dynamic and static), and **`tkm_audit.exe`** (the decoupled two-tier verification suite).

### Linux (GCC + CUDA 11.6 ~ 13.x)
```bash
make -j
```
This builds `tkm`, `libtkm.so`, `libtkm.a`, and `tkm_audit`. Build the dynamic and static C ABI callers with `make mnist_idx mnist_idx_static cifar10_bin cifar10_bin_static hf_llm_chat hf_llm_chat_static hf_vlm_chat hf_vlm_chat_static hf_whisper_asr hf_whisper_asr_static hf_diffusion hf_diffusion_static tiny_diffusion_train tiny_diffusion_train_static tkm_serve tkm_serve_static tiny_llm_train tiny_llm_train_static qlora_finetune qlora_finetune_static align_finetune align_finetune_static`.

---

## 🖥️ Command-Line Usage & Verification

### 1. Decoupled Two-Tier Engine & Mathematical Audit (`tkm_audit`)
Validates `.cu`/NVRTC kernel parallelization, shared-memory reductions, compiler fusion equivalence, and `cuGraphKernelNodeGetParams` bindings independently of calculus (Layer 1), followed by GPU-vs-FP64 ground-truth comparisons, algebraic invariants, and extreme boundary stress tests (Layer 2):
```bash
tkm_audit.exe --verbose
tkm_audit.exe --strict-ieee
```
On headless CI machines without a physical GPU, `tkm_audit` automatically runs static arena/ABI verification, real in-memory NVRTC PTX compilation, and 4th-order Richardson FP64 calculus self-verification (`< 1e-9` relative error).

### 2. Verify Operators via Fundamental Theorem of Calculus (`numcheck`)
Mathematically audits analytical CUDA gradients against coherent directional finite-difference secant limits on exact FP16 steps:
```bash
tkm.exe numcheck
```
```text
  [GPU-Check]  SiLU           | Analytical: +1.59076 | Numerical: +1.59503 | RelErr: 2.68e-03 | PASS
  [GPU-Check]  ReLU2          | Analytical: +4.24853 | Numerical: +4.27768 | RelErr: 6.81e-03 | PASS
  [GPU-Check]  GELU           | Analytical: +1.75267 | Numerical: +1.75326 | RelErr: 3.37e-04 | PASS
  [GPU-Check]  SoftCap        | Analytical: +1.89952 | Numerical: +1.88510 | RelErr: 7.59e-03 | PASS
  [GPU-Check]  DyT            | Analytical: +0.72650 | Numerical: +0.72682 | RelErr: 4.43e-04 | PASS
  [GPU-Check]  xATLU          | Analytical: +1.77174 | Numerical: +1.77378 | RelErr: 1.15e-03 | PASS
  >>> ALL OPERATORS MATHEMATICALLY VERIFIED AGAINST FINITE-DIFFERENCE CALCULUS! <<<
```

### 3. Multi-Architecture Hardware Benchmark Leaderboard (`bench`)
Measured on **NVIDIA GeForce RTX 3060 Laptop GPU** (`sm_86`, 6,144 MiB VRAM, CUDA 13.3, Windows 11).

#### Built-in Multi-Architecture Training Suite (`tkm.exe bench`)
Runs end-to-end Fwd + Bwd + SGD captured into a single `cudaGraphExec_t` across 4 architectures (ResNet, ConvNeXt, SIREN, LLaMA):
```bash
tkm.exe bench
```
```text
=========================================================================================
 Architecture                       | Batch | FusedK | Arena MB (Saved) | ms/step | Samples/s
------------------------------------+-------+--------+------------------+---------+----------
 ResNet-CNN + 7-Op Aug + SwiGLU     |   512 |     12 |  59.72 MB (67.5%) |   6.460 |   79257.6
 ConvNeXt-Vision + DyT + xATLU      |   256 |     12 |  69.29 MB (72.9%) |   8.672 |   29522.0
 SIREN-PINN Periodic Field Net      |  1024 |     14 |  12.31 MB (72.2%) |   1.099 |  931936.8
 Exotic-LLaMA (4L GQA+QKNorm+RoPE)  |    32 |     50 | 520.47 MB (30.8%) |  61.288 |     522.1
=========================================================================================
```

#### 1B-Scale LLaMA Autoregressive Inference (Zero-Host-Update CUDA Graph Decode)
16-Layer LLaMA architecture (`d=2048`, 32 Q-heads / 8 KV-heads, `head_dim=64`, SwiGLU `FFN=5632`, `Vocab=32,000`, `MaxSeq=2048`, 787M params, 4.16 MB Arena) ignited via `tkm_load_string_inference` / `tkm_runtime_ignite_inference` with in-graph GPU greedy sampling (`prompt=128`, `decode=128` tokens):

| Configuration | Allocated VRAM | Prefill (`tok/s`) | Decode (`ms/tok`) | Decode (`tok/s`) | Speedup vs FP16 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **FP16 + FP16 KV** | 1,610 MB | **4,918.9** | 8.268 ms | 120.9 tok/s | 1.00x |
| **W8A16 + FP16 KV** | 982 MB (-39%) | 2,472.6 | 4.374 ms | 228.6 tok/s | 1.89x |
| **W4A16 + FP16 KV** | 624 MB (-61%) | 2,472.1 | 3.808 ms | 262.6 tok/s | 2.17x |
| **W4A16 + INT8 KV** | 592 MB (-63%) | 2,849.8 | 3.754 ms | 266.4 tok/s | 2.20x |
| **W4A16 + INT4 KV** | **584 MB (-64%)** | 2,355.6 | **3.735 ms** | **267.7 tok/s** | **2.21x** |

#### v13.0 Precision & Quantization Matrix (8-Layer 1024d Transformer, 91.2M params)
Inference-only forward pass (`B=1, Seq=128`, 3.19 MB Arena) and full AdamW CUDA-Graph training (`B=8, Seq=128`, 294.06 MB Arena) on `sm_86`:

| Mode / Precision | Inference VRAM | Forward (`ms`) | Forward (`tok/s`) | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **FP16** (Native) | 220 MB | **3.057 ms** | **41,872 tok/s** | Train: `43.78 ms/step` (`23,392 tok/s`) |
| **BF16** (Native) | 220 MB | 3.129 ms | 40,911 tok/s | FP32 dynamic range; Train: `52.80 ms/step` (`19,394 tok/s`) |
| **W8A16** | 142 MB (-35%) | 4.091 ms | 31,286 tok/s | Frozen quantized weights + fused dequant GEMM |
| **W4A16** | **84 MB (-62%)** | 5.382 ms | 23,785 tok/s | Group-wise 4-bit weights (`gs=128`) |
| **FP8 (E4M3FN)** | 140 MB (-36%) | 6.578 ms | 19,459 tok/s | `sm_86` software dequant fallback (`sm_89+` uses native `cublasLt` FP8 Tensor Cores) |
| **FP8 (E5M2)** | 140 MB (-36%) | 6.625 ms | 19,320 tok/s | `sm_86` software dequant fallback (`sm_89+` uses native `cublasLt` FP8 Tensor Cores) |

#### v12.2 Activation Checkpointing & Diffusion Training (`AdamW` CUDA Graph)

| Workload | Arena VRAM | Savings | Latency (`ms/step`) | Throughput |
| :--- | ---: | ---: | ---: | ---: |
| **16L BF16 Transformer (`B=16, Seq=256`) — Standard** | 1,220.25 MB | baseline | 124.847 ms | 32,808 tok/s |
| **16L BF16 Transformer (`B=16, Seq=256`) — `checkpoint`** | **164.12 MB** | **-86.5%** | 161.924 ms (+29.7%) | 25,296 tok/s |
| **DiT Rectified-Flow (`4L + AdaLN-Zero + 2D-RoPE`, `B=32`)** | 193.82 MB | — | 18.414 ms | **1,737.8 samples/s** |
| **Multi-Scale UNet + Spatial Attn (`32x32x4`, `B=32`)** | 163.11 MB | — | 24.391 ms | **1,312.0 samples/s** |

#### Real-World HuggingFace Model Benchmarks (Zero-Python Pure-C)
End-to-end runs on official HuggingFace `.safetensors` checkpoints directly via `hf_llm_chat.exe`, `hf_whisper_asr.exe`, and `hf_diffusion.exe` (greedy `--temp 0`, `RTX 3060 Laptop 6 GB VRAM`, `CUDA 13.3`):

**1. LLM Inference (`Qwen2.5` & `Qwen3`, `--max-tokens 128 --max-seq 2048`)**

| Model | Configuration | Prefill (`tok/s`) | Decode (`tok/s`) | Decode (`ms/tok`) | Speedup vs FP16 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Qwen2.5-0.5B-Instruct** (494M, 24L) | `FP16 + FP16 KV` | 1,429.5 | 198.9 tok/s | 5.03 ms | 1.00x |
| **Qwen2.5-0.5B-Instruct** | `W8A16 + FP16 KV` | 1,281.4 | 252.5 tok/s | 3.96 ms | 1.27x |
| **Qwen2.5-0.5B-Instruct** | `W4A16 + FP16 KV` | **2,668.6** | 247.4 tok/s | 4.04 ms | 1.24x |
| **Qwen2.5-0.5B-Instruct** | `W4A16 + INT8 KV` | 2,573.4 | **262.4 tok/s** | **3.81 ms** | **1.32x** |
| **Qwen2.5-1.5B-Instruct** (1.54B, 28L) | `FP16 + FP16 KV` | **2,463.2** | 68.6 tok/s | 14.58 ms | 1.00x |
| **Qwen2.5-1.5B-Instruct** | `W8A16 + FP16 KV` | 536.1 | 112.6 tok/s | 8.88 ms | 1.64x |
| **Qwen2.5-1.5B-Instruct** | `W4A16 + FP16 KV` | 1,070.3 | 125.8 tok/s | 7.95 ms | 1.83x |
| **Qwen2.5-1.5B-Instruct** | `W4A16 + INT8 KV` | 1,048.1 | **127.4 tok/s** | **7.85 ms** | **1.86x** |
| **Qwen3-0.6B** (596M, 28L, QK-Norm, `--no-think`) | `FP16 + FP16 KV` | **3,598.7** | 137.9 tok/s | 7.25 ms | 1.00x |
| **Qwen3-0.6B** | `W4A16 + INT8 KV` | 2,128.1 | **199.5 tok/s** | **5.01 ms** | **1.45x** |
| **Qwen3-1.7B** (1.72B, 28L, QK-Norm, `--no-think`) | `FP16 + FP16 KV` | **1,964.2** | 60.2 tok/s | 16.62 ms | 1.00x |
| **Qwen3-1.7B** | `W4A16 + FP16 KV` | 1,018.8 | **106.9 tok/s** | **9.35 ms** | **1.78x** |
| **Qwen3-1.7B** | `W4A16 + INT8 KV` | 996.3 | 106.0 tok/s | 9.43 ms | 1.76x |

> Note: `W4A16 + INT8 KV` offers the best speed/quality trade-off across all tested checkpoints (output remains coherent and accurate). Aggressive `INT4 KV` (`--kv-quant int4`) achieves similar throughput (`126.5 tok/s` on 1.5B) but exhibits noticeable quality degradation on 1.5B models and is recommended only when long-context VRAM pressure requires it.

**2. Speculative Decoding (`Qwen3-1.7B`, `W4A16 + INT8 KV`, `--no-think`)**

| Mode | Workload | Decode (`tok/s`) | Speedup | Acceptance / Notes |
| :--- | :--- | ---: | ---: | :--- |
| **Baseline** | C code refactoring (64 tok) | 111.9 tok/s | 1.00x | 572.2 ms |
| **N-gram Prompt Lookup (`--spec-ngram 5`)** | C code refactoring (64 tok) | **165.4 tok/s** | **1.48x** | **0 extra VRAM**, `54.2%` accepted (`2.37 tok/step`), bit-exact output |
| **Draft-Target (`Qwen3-0.6B` -> `1.7B`, `k=5`)** | Open-ended QA | 63.4 tok/s | 0.60x | `35.1%` accepted (`2.67 tok/step`); both models are 28L deep (`199` vs `106 tok/s` = 1.88x ratio), so Draft-Target is best suited to larger target/draft ratios (e.g., 7B+ target with 0.5B draft) |

**3. Speech-to-Text ASR (`openai/whisper-tiny`, `jfk.wav` 11.00 s 16 kHz)**

| Precision | Mel | Encoder | Decoder (`tok/s`) | Total | RTF | Real-Time Speed |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **FP16** | 49.42 ms | 15.44 ms | 116.67 ms (`197.1 tok/s`) | 181.54 ms | `0.0165x` | **60.6x** |
| **W8A16** | 49.90 ms | 14.12 ms | 101.08 ms (`227.5 tok/s`) | 165.09 ms | `0.0150x` | **66.6x** |
| **W4A16** | 49.05 ms | 13.03 ms | 85.51 ms (`257.3 tok/s`) | **147.60 ms** | **`0.0134x`** | **74.5x** |

**4. Diffusion Text-to-Image (`stable-diffusion-v1-5`, 20-step DPM++, CFG 7.5, `--low-vram`)**

| Resolution & Mode | UNet Arena | VAE Arena | End-to-End Total* | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **512x512 FP16** | 95.07 MB | 428.09 MB | 82.02 s | Cold first-run NVRTC compile (602 UNet + 132 VAE kernels) + staged load + 20 steps + decode |
| **512x512 W4A16** | 95.07 MB | 428.09 MB | **54.57 s** | Warm NVRTC cache + W4A16 quantized UNet projections + staged load + 20 steps + decode |
| **768x768 FP16 (`--tiled-vae --vae-tile 512`)** | 213.90 MB | **428.09 MB** | 152.75 s | Feathered Tiled VAE holds VAE Arena constant at 512x512 budget — zero OOM on 6 GB VRAM |

*\*`hf_diffusion.exe --low-vram` timings include sequential CLIP (`123M`) -> UNet (`860M`) -> VAE (`49M`) staging and weight loading per invocation.*

### LLaMA 3 8B-Style Decoder
`models/llama3_style.tkm` describes the Llama 3 8B decoder dimensions:
32 layers, 4096 hidden width, 32 query heads / 8 KV heads with 128 dimensions
per head, a 14336-wide SwiGLU FFN, and a 128256-logit output head. The example
uses a 128-token input chunk for shape planning; it is not the model's maximum
context length.

This is an architecture graph using biasless `FC(..., bias=false)` or standard `FC` projections, 128-dimensional causal GQA, and LLaMA 3 RoPE frequency interpolation. For end-to-end token inputs, use `input: tokens 1xSeq` + `Embedding(vocab, dim)` + `FC(vocab, tie=emb, bias=false)`, load `.safetensors` weights via `tkm_load_safetensors` (with `TKM_ST_TRANSPOSE_2D` and `TKM_ST_PERMUTE_ROPE_SPLIT_HALF` when importing HuggingFace split-half RoPE checkpoints), and enable stateful autoregressive generation via `tkm_runtime_enable_kv_cache`, `tkm_runtime_prefill_tokens`, and `tkm_runtime_decode_step_token`.
Static graph capacities in `include/tkm.h` are sized to accommodate this
32-layer graph.

Inspect the graph and estimate its planned buffers with:

```bash
tkm.exe inspect models/llama3_style.tkm --batch 1
```

`run` selects training or inference automatically from the graph: a graph with a
loss sink uses the training runtime, while a tensor-output graph uses the
inference runtime. Override this explicitly when needed:

```bash
tkm.exe run models/llama3_style.tkm --batch 1 --steps 1 --inference
tkm.exe run models/resnet_mnist.tkm --batch 64 --steps 100 --train
```

`--infer` is an alias for `--inference`. Explicit mode selection takes precedence
over loss-sink detection.

### 4. End-to-End Training & Checkpointing Working Demo (`demo`)
Trains a custom hybrid CNN+Twin-Branch network on synthetic pattern data, converges loss, evaluates test accuracy, and verifies weight save/load:
```bash
tkm.exe demo
```

### 5. Inspect Custom Architecture & Export CUDA Source (`inspect`)
```bash
tkm.exe inspect models/exotic_llama.tkm --batch 32 --emit generated_llama.cu
```

### 5b. Launch Local Web Studio (`studio`, `v13.3.0`)
Start the embedded zero-dependency pure-C HTTP Web Studio (no Qt, no Electron, no Python/Node) to interactively plot custom `defop` formulas, run 4th-order Richardson gradchecks, inspect `PlasmaGroup` fusion / deduplication / generated CUDA, and benchmark models live on GPU:
```bash
tkm.exe studio --port 8080 --open
# On a headless remote GPU server (access via ssh -L 8080:127.0.0.1:8080 user@gpu-box):
./tkm studio --host 127.0.0.1 --port 8080
```

### 6. End-to-End Pure-C HuggingFace Chat & Tiny-Llama Pre-Training (`v6.1.0` / `v7.1.0`)
Run any downloaded single-shard or multi-shard (`model.safetensors.index.json`) HuggingFace Llama / Qwen2.5 / Qwen3 / SmolLM2 / Gemma-2 / Phi-3 directory (`config.json`, `tokenizer.json`, `.safetensors`) directly in pure C with zero Python:
```bash
# Single-shot benchmark or omit --prompt for interactive multi-turn REPL (/reset, /think, /nothink, /quit)
hf_llm_chat.exe --model-dir ./Qwen2.5-0.5B-Instruct --prompt "Explain CUDA Graphs briefly." --max-tokens 200
```
Or pre-train, checkpoint (`.safetensors`), and live-generate from a 4-layer Tiny-Llama in pure C:
```bash
tiny_llm_train.exe --steps 100 --batch 8 --save tiny_ckpt.safetensors --prompt "TOKAMAK "
tiny_llm_train.exe --resume tiny_ckpt.safetensors --eval-only --batch 1 --prompt "TOKAMAK "
```

### 7. Zero-Python `W4A16`, Speculative Decoding, Structured JSON & Pure-C OpenAI Server (`v7.0.0` ~ `v7.2.0`)
Run pre-quantized **AutoAWQ** / **AutoGPTQ** checkpoints automatically (`--quant auto`), quantize `FP16`/`BF16` models on the fly (`--quant w4a16|w8a16`, `--emb-quant fp16|w8a16|w4a16`, `--kv-quant fp16|int8|int4`), accelerate prefill via Tensor Core `W4A16` WMMA, enable speculative decoding (`--draft-model`, `--spec-ngram`), enforce `--json` / `--json-schema` / `--ebnf`, or serve an OpenAI-compatible HTTP/SSE endpoint via `tkm_serve.exe`:
```bash
# 1. Multi-shard W4A16 + INT8 KV-Cache inference + Draft-Target or N-gram speculative decoding
hf_llm_chat.exe --model-dir ./Qwen3-1.7B --quant w4a16 --kv-quant int8 --no-think --prompt "Explain CUDA Graphs."
hf_llm_chat.exe --model-dir ./Qwen3-1.7B --quant w4a16 --kv-quant int8 --draft-model ./Qwen3-0.6B --draft-quant w4a16 --spec-k 5 --no-think --prompt "Explain CUDA Graphs."
hf_llm_chat.exe --model-dir ./Qwen3-1.7B --quant w4a16 --kv-quant int8 --spec-ngram 5 --no-think --prompt "Rewrite struct Config..."

# 2. Standalone schema-constrained JSON output (--json, --json-schema, or --ebnf)
hf_llm_chat.exe --model-dir ./Qwen3-1.7B --quant w4a16 --kv-quant int8 --no-think --temp 0 --json-schema ./schema.json --prompt "Describe Tokamak."

# 3. Pure-C OpenAI Server (/health, /v1/models, /v1/chat/completions SSE, Prefix KV-Cache reuse, Hot LoRA swap)
tkm_serve.exe --model-dir ./Qwen3-0.6B --quant w4a16 --kv-quant int8 --no-think --lora-named custom=./qwen3_lora --port 8080

# 4. Fine-tune a HuggingFace model with W4A16+W8A16 Emb+LoRA (chunked SoftmaxCE), export PEFT adapter, then chat/serve with it
qlora_finetune.exe --model-dir ./Qwen3-0.6B --emb-quant w8a16 --seq 256 --steps 15 --out-dir ./qwen3_lora
hf_llm_chat.exe --model-dir ./Qwen3-0.6B --quant w4a16 --emb-quant w8a16 --kv-quant int8 --lora ./qwen3_lora --no-think --prompt "Explain CUDA Graphs."
```

### 8. Single-Base Alignment (`DPO` / `SimPO` / Online `GRPO`) & Pure-C Multimodal `VLM` (`v8.0.0`)
Align HuggingFace LLMs using a single frozen `W4A16` base in VRAM (`lora_scale=0` vs `1`) or live online group rollouts, or run multimodal Vision-Language models (PNG, Baseline JPEG, BMP, PPM/PGM) locally and over OpenAI Vision HTTP/SSE without Python:
```bash
# 1. Single-base DPO, reference-free SimPO, and live online GRPO alignment (+ PEFT export)
align_finetune.exe --model ./Qwen3-0.6B --algo dpo --steps 12 --lr 5e-4 --out ./dpo_out
align_finetune.exe --model ./Qwen3-0.6B --algo simpo --steps 12 --lr 5e-4 --beta 2.0 --gamma 0.5 --out ./simpo_out
align_finetune.exe --model ./Qwen3-0.6B --algo grpo --data ./prompts.jsonl --group 4 --max-new 24 --out ./grpo_out
hf_llm_chat.exe --model-dir ./Qwen3-0.6B --quant w4a16 --emb-quant w8a16 --lora ./dpo_out --no-think --prompt "What is 7 + 8?"

# 2. Pure-C Multimodal VLM inference (PNG/JPEG + optional W4A16 / --json-schema / --split tiling)
hf_vlm_chat.exe --model ./SmolVLM-256M-Instruct --image ./scene.png --quant fp16 --prompt "Describe the colors in this image."
hf_vlm_chat.exe --model ./SmolVLM-256M-Instruct --image ./scene.jpg --quant w4a16 --json --prompt "Return JSON colors."

# 3. Auto-enabled OpenAI Vision endpoint in tkm_serve (handles Base64 image_url + KV prefix reuse + image-hash invalidation)
tkm_serve.exe --model-dir ./SmolVLM-256M-Instruct --quant w4a16 --port 8080
```

### 9. Multi-Slot Serving, OpenAI Function Calling, Embeddings & Trie Structured Output (v9.0.0)

Serve multiple concurrent chat sessions (`--kv-slots`), OpenAI `tools`/`tool_choice`, `POST /v1/embeddings`, or Byte-Trie constrained generation in pure C:
```bash
# 1. Multi-slot OpenAI server (chat + tools/tool_choice + /v1/embeddings + /health slot stats)
tkm_serve.exe --model-dir ./Qwen3-0.6B --quant w4a16 --kv-quant int8 --no-think --kv-slots 4 --port 18089

# 2. Hidden-state pooled embeddings (float batch or base64 + truncated dimensions)
curl http://127.0.0.1:18089/v1/embeddings -H "Content-Type: application/json" ^
  -d "{\"model\":\"qwen3\",\"pooling\":\"mean\",\"dimensions\":256,\"encoding_format\":\"base64\",\"input\":\"Tokamak pure C embeddings\"}"

# 3. Byte-Trie JSON Schema & pre-warmed SpecGraph CLI inference
hf_llm_chat.exe --model-dir ./Qwen3-0.6B --quant w4a16 --kv-quant int8 --no-think --json-schema ./schema.json --prompt "Return JSON."
hf_llm_chat.exe --model-dir ./Qwen3-0.6B --quant w4a16 --kv-quant int8 --no-think --spec-ngram 5 --prompt "Repeat: ..."
```

### 10. Single-File `.gguf`, Sparse `MoE` & Multimodal `VLM` Fine-Tuning (v10.0.0)

Run single-file `.gguf` models directly with zero conversion, train/infer Sparse `MoE` graphs, or fine-tune Multimodal `VLM`s (`SFT` / `VLM-DPO`) in pure C:
```bash
# 1. Single-file .gguf inference, OpenAI serving, and single-base DPO alignment
hf_llm_chat.exe --model ./Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --quant w4a16 --kv-quant int8 --prompt "請介紹 C 語言的優點。"
hf_llm_chat.exe --model ./Qwen3-0.6B-Q8_0.gguf --quant w8a16 --group-size 32 --kv-quant int8 --no-think --prompt "Explain Sparse MoE."
tkm_serve.exe --model ./Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --quant w4a16 --kv-quant int8 --kv-slots 4 --port 8080
align_finetune.exe --model ./Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --algo dpo --steps 8 --seq 96 --out ./gguf_dpo_lora

# 2. DSL-native Sparse Mixture-of-Experts (Fwd + Bwd + AdamW in one CUDA Graph)
tkm.exe run models/tiny_moe_lm.tkm --batch 16 --steps 50

# 3. Multimodal VLM SFT & VLM-DPO fine-tuning + PEFT adapter reload
align_finetune.exe --model ./SmolVLM-256M-Instruct --image assets/logo.png --algo sft --steps 8 --seq 192 --out ./vlm_sft_lora
align_finetune.exe --model ./SmolVLM-256M-Instruct --image assets/logo.png --algo dpo --steps 8 --seq 192 --out ./vlm_dpo_lora
hf_vlm_chat.exe --model ./SmolVLM-256M-Instruct --image assets/logo.png --quant w4a16 --lora ./vlm_dpo_lora --prompt "Describe this image."
```

### 11. Continuous Batching (`Paged KV`), Host-Offloaded `MoE`, Pure-C Whisper ASR & Hybrid `SSM` (v11.0.0)

Serve concurrent multi-client batches over a CoW-shared Paged KV-Cache pool, offload Sparse `MoE` experts to Pinned Host RAM, transcribe WAV audio in pure C (`hf_whisper_asr` or OpenAI `/v1/audio/transcriptions`), load `mmproj-*.gguf` VLM projectors, or train Hybrid `GatedDeltaNet` + `MoE` + `GQA` architectures:
```bash
# 1. Block-Table Paged KV-Cache + Iteration-Level Continuous Batching + CoW Prefix Sharing
tkm_serve.exe --model ./SmolLM2-135M-Instruct-Q8_0.gguf --quant w8a16 --group-size 32 --kv-quant int8 --paged-kv --max-batch 8 --kv-blocks 256 --port 18091

# 2. Sparse MoE with 2-stream double-buffered Pinned Host RAM expert offloading & GGUF mmproj VLM
hf_llm_chat.exe --model ./Qwen2-MoE.gguf --quant w4a16 --moe-offload --prompt "Explain Expert Offloading."
hf_vlm_chat.exe --model ./llava-llama3.gguf --mmproj ./mmproj-model-f16.gguf --image assets/logo.png --prompt "Describe this logo."

# 3. Pure-C OpenAI Whisper Speech-to-Text CLI & /v1/audio/transcriptions Server (zero Python/ffmpeg)
hf_whisper_asr.exe --model ./whisper-tiny --audio ./jfk.wav --lang en --quant w8a16 --kv-quant int8
tkm_serve.exe --whisper ./whisper-tiny --port 18092
curl http://127.0.0.1:18092/v1/audio/transcriptions -F "file=@jfk.wav" -F "model=whisper-1" -F "response_format=verbose_json"

# 4. Hybrid Causal Depthwise Conv1D + GatedDeltaNet + Shared-MoE + GQA Training (single CUDA Graph)
tkm.exe run models/tiny_hybrid_ssm.tkm --batch 16 --steps 50
```

### 12. Generative Diffusion, Img2Img, Inpainting & Tiled VAE Engine (`DiT`, `UNet`, `VAE`, `/v1/images/{generations,edits}`) (v12.0.0 – v12.2.0)

Train `DiT` (`AdaLN-Zero` + `2D-RoPE` + `Unpatchify`) or multi-scale `UNet` (`@scope` skip `Concat` + `GroupNorm` + `Upsample2D` + `checkpoint: true` Activation Checkpointing) flow-matching models inside a single `cudaGraphExec_t`, run zero-Python Diffusers Text-to-Image, **Img2Img (`--strength`)**, **Inpainting (`--mask`)**, **Prompt Weighting `(word:1.2)` & `>77`-token chunked CLIP**, **GPU Batch Generation (`--batch`)**, and **64x64 Feathered Tiled VAE (`--tiled-vae`)** pipelines with an LRU Resolution Bucket Cache, or serve OpenAI `POST /v1/images/generations` and `POST /v1/images/edits`:
```bash
# 1. Zero-Dependency Class-Conditioned Rectified-Flow DiT / UNet Training + PNG Grid Sampling
tiny_diffusion_train.exe --arch dit --steps 600 --sample-steps 25 --cfg 2.5 --out dit_samples.png
tiny_diffusion_train.exe --arch unet --steps 600 --sample-steps 25 --cfg 2.5 --out unet_samples.png

# 2. Pure-C HuggingFace Diffusers Text2Img, Img2Img, Inpainting, Tiled High-Res VAE & Batch CLI
hf_diffusion.exe --model ./tiny-sd --prompt "a (glowing:1.3) tokamak plasma torus" --steps 20 --cfg 7.5 --scheduler dpm++ --size 1024x1024 --tiled-vae --low-vram --out out.png
hf_diffusion.exe --model ./tiny-sd --init-image input.png --mask mask.png --strength 0.75 --batch 2 --prompt "futuristic reactor core" --out edit.png

# 3. OpenAI /v1/images/generations & /v1/images/edits (Multipart or Base64 JSON)
tkm_serve.exe --diffusion ./tiny-sd --diffusion-tiled-vae --port 18093
curl http://127.0.0.1:18093/v1/images/generations -H "Content-Type: application/json" -d "{\"prompt\":\"a (glowing:1.2) tokamak torus\",\"size\":\"512x512\",\"n\":2,\"steps\":20}"
curl http://127.0.0.1:18093/v1/images/edits -F image=@input.png -F mask=@mask.png -F prompt="neon plasma rings" -F strength=0.8
```

Observed results on an **NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM, `sm_86`)**:

| Model / Mode | Configuration | Peak VRAM (`+Delta` over idle) | Prefill | Decode | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen2.5-0.5B-Instruct** | `FP16` (`24L, H=896`) | `3150 MiB` (`+1184 MiB`) | `1143.9 tok/s` | `169.1 tok/s` | Baseline `FP16` CUDA Graph |
| **Qwen2.5-0.5B-Instruct** | On-the-Fly `W4A16 (g=128)` | `2557 MiB` (`+591 MiB`) | `1071.3 tok/s` | **`223.8 tok/s`** | `-593 MiB` VRAM, `+32.3%` decode |
| **Qwen2.5-0.5B-Instruct** | Live `QLoRA (r=16, alpha=32)` | `2920 MiB` (`+954 MiB`) | — | `187.5 tok/s`* | `33.56 MB` trainable FP32 (`45.9 ms/step`); `*`PEFT reload |
| **Qwen2.5-1.5B-Instruct-AWQ** | Native `AWQ (g=128)` (`28L, H=1536`) | `4509 MiB` (`+2458 MiB`) | `817.1 tok/s` | `114.4 tok/s` | `22.61 MB` activation arena |
| **Qwen2.5-1.5B-Instruct-GPTQ-Int4** | Native `GPTQ (g=128)` (`28L, H=1536`) | `4174 MiB` (`+2178 MiB`) | `732.9 tok/s` | **`123.2 tok/s`** | `22.61 MB` activation arena |
| **Qwen3-0.6B** (`v7.1.0`) | `FP16` (`28L, H=1024, hd=128, V=152K`) | `3906 MiB` (`+1910 MiB`) | `2984.6 tok/s` | `135.8 tok/s` | `max-seq 2048`, `--no-think`, `19.92 MB` Arena |
| **Qwen3-0.6B** (`v7.1.0`) | `W4A16 + W8A16 Emb + INT8 KV` | `2681 MiB` (`+677 MiB`) | `1707.5 tok/s` | **`224.0 tok/s`** | `-1233 MiB` delta vs `FP16`, **`+64.9%`** decode |
| **Qwen3-0.6B** (`v7.1.0`) | `W4A16 + W4A16 Emb + INT4 KV` (`--no-think`) | `2519 MiB` (**`+570 MiB`**) | `1804.9 tok/s` | **`227.8 tok/s`** | `-1340 MiB` (`3.35x` delta savings), outlier-protected `INT4` KV |
| **Qwen3-0.6B** (`v7.1.0`) | `W4A16 + W4A16 Emb + INT4 KV` (`<think>`) | `2541 MiB` (`+697 MiB`) | `1608.6 tok/s` | **`234.3 tok/s`** | `<think>` chain-of-thought reasoning trace |
| **Qwen3-0.6B** (`v7.2.0`) | `W4A16 + INT8 KV` (WMMA Prefill + `tkm_serve`) | — | **`2382.6 tok/s`** | `188.1 tok/s` | 108-tok WMMA prefill; `tkm_serve` SSE (54 chunks), `cached_tokens=31`, Hot LoRA + `json_schema` |
| **Qwen3-1.7B** (`v7.2.0`) | Multi-Shard `W4A16 + INT8 KV` (WMMA Baseline) | — | **`1328.3 tok/s`** | **`112.5 tok/s`** | `19.30 MB` Arena; `250 tok` prefill at `1271.9 tok/s` (`196.6 ms`) |
| **Qwen3-1.7B** (`v7.2.0`) | `--spec-ngram 5` / `--draft-model Qwen3-0.6B` | — | `1258.9 tok/s` | `77.2` / `34.9 tok/s` | N-gram `1.29 tok/step` (exact match, `26.7%` acc); Draft-Target `2.27 tok/step` (`25.4%` acc) |
| **Qwen3-1.7B** (`v7.2.0`) | Constrained `--json-schema` (`V=151936`) | — | `1328.3 tok/s` | `25.5 tok/s` | `$defs/$ref`, `enum`, `minItems`/`maxItems`, `additionalProperties: false` validated |
| **Qwen3-0.6B** (`v8.0.0`) | Single-Base `DPO` (`W4A16 + W8A16 Emb`, `seq=96`) | `19.25 MB` LoRA | — | `313.9 ms/step` | `392` LoRA tensors (`5.05M` params); Loss `0.69315 -> 0.00654`, Margin `+5.03` |
| **Qwen3-0.6B** (`v8.0.0`) | Reference-Free `SimPO` (`W4A16 + W8A16 Emb`) | `19.25 MB` LoRA | — | `240.1 ms/step` | Loss `0.00140 -> 0.00000`, Margin `+20.26`; PEFT reload verified (`171.2 tok/s`) |
| **Qwen3-0.6B** (`v8.0.0`) | Online `GRPO` (`G=4`, `max_new=24`, `INT8` KV) | `19.25 MB` LoRA | — | `1819.8 ms/step` | Live GPU group rollouts + C reward (`0.75 -> peak 1.625`, `SurrObj +0.058`) |
| **SmolVLM-256M-Instruct** (`v8.0.0`) | Pure-C ViT+PixelShuffle + LLM (`FP16`, `PNG`) | `22.50 MB` ViT Arena | **`5914.5 tok/s`** | **`350.8 tok/s`** | **`51.0 ms`** ViT+Proj (`64` img tokens); zero-Python `tkm_image` PNG decode |
| **SmolVLM-256M-Instruct** (`v8.0.0`) | Pure-C `W4A16` VLM + `tkm_serve` OpenAI Vision | `22.50 MB` + `48.69 MB` | **`5577.4 tok/s`** | **`463.5 tok/s`** | **`49.7 ms`** ViT+Proj; `tkm_serve` Base64 `cached_tokens=70/83`, hash invalidation verified |
| **Qwen3-0.6B** (`v9.0.0`) | `W4A16 + INT8 KV` + `TkmVocabTrie` `--json-schema` | `19.92 MB` Arena | **`2054.7 tok/s`** | **`174.5 tok/s`** | `10.9x` over `16.0 tok/s` baseline; `103` JSON tokens (`>90`-char strings via TCO) |
| **Qwen3-0.6B** (`v9.0.0`) | `W4A16 + INT8 KV` + `spec_exec` (`--spec-ngram 5`) | `19.92 MB` Arena | `1467.8 tok/s` | **`253.3 tok/s`** | Static `spec_exec` CUDA Graph (`462.0 ms` capture); `23/30` (`76.7%`, `1.79 tok/step`) |
| **Qwen3-0.6B** (`v9.0.0`) | `tkm_serve` (`--kv-slots 4`, `tools`, `/v1/embeddings`) | — | — | — | `tools` non-stream/SSE `tool_calls`, `1024`-d/`256`-d L2=1.0, `cached_tokens=77/135` restore |
| **Qwen2.5-0.5B-Q4_K_M.gguf** (`v10.0.0`) | Single-File `.gguf` (`Q4_K`/`Q6_K -> W4A16 + INT8 KV`) | `20.81 MB` Arena | **`1785.1 tok/s`** | **`204.7 tok/s`** | `291` GGUF tensors via `mmap` + embedded GGUF BPE tokenizer |
| **Qwen2.5-0.5B-Q4_K_M.gguf** (`v10.0.0`) | Single-File `.gguf` `DPO` (`seq=96`, `16.78 MB` LoRA) | `139.07 MB` Arena | — | `249.0 ms/step` | Loss `0.69315 -> 0.00118`, Margin `+7.25`; exported `336` PEFT tensors |
| **Qwen3-0.6B-Q8_0.gguf** (`v10.0.0`) | Single-File `.gguf` (`0-ULP Q8_0 -> W8A16(32) + INT8 KV`) | `19.92 MB` Arena | — | — | `310` GGUF tensors; lossless `0-ULP` repack + split-half RoPE + `hd=128 QKNorm` |
| **SmolVLM-256M-Instruct** (`v10.0.0`) | Multimodal `VLM SFT` & `VLM-DPO` (`64` img tok, `seq=192`) | `9.32 MB` LoRA | `3136.0 tok/s`* | **`74.7`** / **`163.6 ms/step`** | Single `cudaGraphExec_t` SFT (`74.7 ms`) & VLM-DPO (`163.6 ms`, Margin `+2.09`); `*`PEFT reload `230.4 tok/s` |
| **tiny_moe_lm.tkm** (`v10.0.0`) | Sparse `MoE(E=4, k=2)` (`batch=16`, `Fwd+Bwd+AdamW`) | `3.38 MB` Arena | — | **`18.82 ms/step`** | `850.4 samples/s` in single captured `cudaGraphExec_t` |
| **SmolLM2-135M-Q8_0.gguf** (`v11.0.0`) | `W8A16(32) + INT8 Paged KV` (`--paged-kv --max-batch 8`) | `256` KV Pages (`16 tok/pg`) | — | **`297.2 -> 1671.1 tok/s`** | `B=1: 297.2`, `B=4: 989.1`, **`B=8: 1671.1 tok/s`** (`5.62x`); `1760` CoW prefix tok hits |
| **4L Sparse MoE (`108.6M`)** (`v11.0.0`) | `E=16, k=2, D=1024, Shared=512` (`FP16` vs Host Offload) | **`240.0 -> 72.0 MiB`** (`-70.0%`) | **`16015.5 tok/s`** | **`955.2`** / `239.5 tok/s` | Token-Grouped Tensor Core prefill; `-168.0 MiB` VRAM via 2-stream Pinned Offload |
| **4L Sparse MoE (`108.6M`)** (`v11.0.0`) | `E=16, k=2, D=1024, Shared=512` (`W4A16` vs Host Offload) | **`84.0 -> 40.0 MiB`** (`-52.4%`) | **`14772.8 tok/s`** | **`2192.6`** / **`454.0 tok/s`** | `6.0x` smaller than `FP16`; grouped WMMA prefill + double-buffered offload |
| **openai/whisper-tiny** (`v11.0.0`) | Pure-C WAV+Slaney-Mel + `Conv1D`/`CrossGQA` (`FP16` / `W8A16`) | `14.74 + 3.24 MB` Arena | `56.8 ms` Mel + `17.2 ms` Enc | **`195.4 tok/s`** (`117.7 ms`) | `11.0s` `jfk.wav` exact transcript in **`191.8 ms`** (**`RTF=0.0174x`**, `57.4x` real-time) + `/v1/audio/transcriptions` |
| **tiny_hybrid_ssm.tkm** (`v11.0.0`) | Hybrid `Conv1D + GatedDeltaNet + SharedMoE + GQA` (`B=16`) | `3.00 MB` Arena | — | **`17.435 ms/step`** | **`917.7 samples/s`** (`Fwd+Bwd+AdamW` with 16-step checkpointed SSM adjoint) |
| **tiny_dit_flow.tkm** (`v12.0.0`) | `AdaLN-Zero + 2D-RoPE + PixelShuffle` Flow DiT (`B=16`) | `2.06 MB` Arena | — | **`16.990 ms/step`** | **`941.7 samples/s`** (`Fwd+MSELoss+Bwd+AdamW` in single `cudaGraphExec_t`) |
| **tiny_unet_diffusion.tkm** (`v12.0.0`) | `GroupNorm + @skip Concat + Upsample2D` U-Net (`B=16`) | `2.58 MB` Arena | — | **`20.079 ms/step`** | **`796.9 samples/s`** (`Fwd+MSELoss+Bwd+AdamW` in single `cudaGraphExec_t`) |
| **tiny_diffusion_train** (`v12.0.0`) | Class-Conditioned Flow `DiT` / `UNet` + `CFG=2.5` (`25` steps) | `FP16` (`16x16x3` RGB) | `2.31` / `2.60 ms/step` | **`14.26`** / **`12.86 ms`** | Flow-MSE `5.13 -> 0.34` (`DiT`) & `1.98 -> 0.27` (`UNet`); zero-sync `diff_fwd_exec` PNG grid |
| **stable-diffusion-v1-5** (`v12.0.0`) | Pure-C `CLIP + UNet + VAE` (`1.03B` `FP16`, `DPM++ 2M`, `20` steps) | `1.54 + 190.5 + 390.5 MB` Arena | `1054` `.safetensors` | **`25.08 s`** (`512x512`) | Resident in `6 GB` VRAM (`low_vram=OFF`); `hf_diffusion` & `tkm_serve` `/v1/images/generations` |

---

## 🔌 Public C / C++ Library API

You can embed Tokamak into any host application using the exported API. The caller only includes `tkm.h` and passes ordinary host pointers; it does not need CUDA headers or CUDA types. `examples/mnist_idx.c` is a complete MNIST IDX caller that trains `models/resnet_mnist.tkm` and evaluates on the IDX test set.

Release downloads provide independent choices: the executable/runtime bundle (`tkm-windows-x64.zip` or `tkm-linux-x64.tar.gz`) for users who want the CLI and model files, and a static SDK bundle (`tkm-sdk-windows-x64.zip` or `tkm-sdk-linux-x64.tar.gz`) for embedding Tokamak into a host application. The SDK includes `include/tkm.h`, the platform static library, the minimal CUDA runtime/NVRTC/cuBLAS libraries, and the link libraries needed by the host compiler; it does not require the full CUDA Toolkit to build or run the host application. An NVIDIA driver is still required at runtime. See [docs/C_API.md](docs/C_API.md) for link commands and deployment details.

```c
#include "tkm.h"

int main() {
    TkmRuntime *rt = tkm_load_file("models/resnet_mnist.tkm", 64);
    if (!rt) return 1;
    float host_images[64 * 28 * 28] = {0};
    uint8_t host_labels[64] = {0};
    float loss = tkm_runtime_step(rt, host_images, host_labels, 1e-3f);
    (void)loss;
    tkm_save_weights(rt, "checkpoint.bin");
    tkm_runtime_free(rt);
}
```

Build the example caller with `build.bat` on Windows or `make mnist_idx` on Linux. Keep `tkm.dll`/`libtkm.so`, the model file, and CUDA runtime dependencies available when launching the caller. The IDX example accepts the standard uncompressed IDX image and label files; decompress the usual `.gz` downloads before running it:

```text
mnist_idx train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte [batch=64] [epochs=1]
```

With batch size 1024 and 30 epochs, one run reported train loss `0.1206` and test accuracy `9846/10000 (98.46%)`; this is an observed result, not a guarantee. Training uses complete fixed-size batches, so the example reports and skips any leftover training samples. See [docs/C_API.md](docs/C_API.md) for the full ABI walkthrough and command example.

`tkm_runtime_eval` accepts any positive sample count and excludes padded rows in a final partial batch. Plasma operators, `MixPool`, and `AvgPool` use CUDA `half2` kernels and therefore require even channel counts.

---

## 🤝 How to Contribute an Operator

Supported pointwise `CAT_FLUID` activations and gating functions can be added by editing `src/tkm_registry.c` with scalar math formulas; the engine generates the CUDA kernel and derivative application. No CUDA code or new enum is needed. This path does not apply to reductions, standalone Softmax, or loss sinks, which need dedicated GPU runtime handling; see [docs/CONTRIBUTING_OP.md](docs/CONTRIBUTING_OP.md).

Simply add one entry to `TKM_OP_REGISTRY[]`:

```c
/* Example: Adding overflow-safe Softplus from math formulas (no CUDA source) */
{
    OP_USER_FLUID,
    "Softplus",                                // Keyword used in .tkm markup
    CAT_FLUID,
    RES_NONE,
    0.0f,
    NULL, NULL,                                // No handwritten CUDA
    "max(x, 0.0) + log(1.0 + exp(-abs(x)))",   // Forward scalar formula
    "exp(min(x, 0.0)) / (1.0 + exp(-abs(x)))", // Derivative with respect to x
    NULL,                                      // Optional derivative w.r.t. w
    "Dugas et al. (NeurIPS 2000)"              // Optional paper credit (shown by `tkm list-ops`)
}
```
Expressions support `x`, `w` (when `RES_PARAM_WEIGHT` is set alongside `bwd_w_expr`), `fval`, `pi`, arithmetic, parentheses, and the functions `exp`, `log`/`ln`, `log1p`, `sqrt`, `sin`, `cos`, `tanh`, `erf`, `atan`, `abs`, `max`, `min`, and `pow`. The derivative expressions are multiplied by the incoming gradient automatically (`SwishW`, `SirenW`, `SnakeW`, `MishW`, `ErfAct`, and `PSerf` demonstrate formula-only learnable per-channel activations). Cross-channel reductions and spatial/attention kernels still use dedicated runtime support. Run `tkm list-ops --cited` to inspect every registered operator and its source citation, and see [docs/CONTRIBUTING_OP.md](docs/CONTRIBUTING_OP.md) for the full authoring contract.

---

## 📚 Research Operators & Paper Credits

Tokamak implements and credits foundational and frontier neural network operators—both runtime-specialized anchors and **22 zero-CUDA formula-defined (`OP_USER_FLUID`) fused operators** automatically verified via 4th-order Richardson FP64 differentiation ($< 10^{-9}$) and GPU NVRTC checks (`tkm list-ops --cited`):

### Formula-Defined Research Activations (`OP_USER_FLUID`, `src/tkm_registry.c`)
| Operator | Mode | Formula | Credit / Reference |
| :--- | :---: | :--- | :--- |
| **`Softplus`** | Fixed | $\ln(1 + e^x)$ (overflow-safe) | Dugas et al., NeurIPS 2000 |
| **`Snake`** | `alpha` | $x + \sin^2(\alpha x)/\alpha$ | Ziyin et al., NeurIPS 2020 ([arXiv:2006.08195](https://arxiv.org/abs/2006.08195)); Lee et al., ICLR 2023 BigVGAN ([arXiv:2206.04658](https://arxiv.org/abs/2206.04658)) |
| **`CELU`** | `alpha` | $\max(x, 0) + \alpha(e^{\min(x,0)/\alpha} - 1)$ | Barron, 2017 ([arXiv:1704.07483](https://arxiv.org/abs/1704.07483)) |
| **`SELU`** | Fixed | $\lambda(\max(x,0) + \alpha(e^{\min(x,0)} - 1))$ | Klambauer et al., NeurIPS 2017 ([arXiv:1706.02515](https://arxiv.org/abs/1706.02515)) |
| **`QuickGELU`** | `beta=1.702` | $x \cdot \sigma(\beta x)$ | Hendrycks & Gimpel, 2016 ([arXiv:1606.08415](https://arxiv.org/abs/1606.08415)); Radford et al., ICML 2021 CLIP ([arXiv:2103.00020](https://arxiv.org/abs/2103.00020)) |
| **`GELUExact`** | Fixed | $\frac{1}{2}x(1 + \text{erf}(x/\sqrt{2}))$ | Hendrycks & Gimpel, 2016 ([arXiv:1606.08415](https://arxiv.org/abs/1606.08415)) |
| **`StarReLU`** | Fixed | $\frac{2}{\sqrt{5}}\max(x,0)^2 - \frac{1}{\sqrt{5}}$ | Yu et al., IEEE TPAMI 2023 MetaFormer ([arXiv:2210.13452](https://arxiv.org/abs/2210.13452)) |
| **`TeLU`** | Fixed | $x \cdot \tanh(e^x)$ | Fernandez & Mali, 2024 ([arXiv:2412.20269](https://arxiv.org/abs/2412.20269)) |
| **`Smish`** | Fixed | $x \cdot \tanh(\ln(1 + \sigma(x)))$ | Wang et al., Electronics 2022 |
| **`Serf`** | Fixed | $x \cdot \text{erf}(\text{softplus}(x))$ | Nag et al., IEEE WACV 2023 ([arXiv:2108.09598](https://arxiv.org/abs/2108.09598)) |
| **`Logish`** | Fixed | $x \cdot \ln(1 + \sigma(x))$ | Zhu et al., 2021 ([arXiv:2102.07850](https://arxiv.org/abs/2102.07850)) |
| **`ISRU`** | `alpha` | $x / \sqrt{1 + \alpha x^2}$ | Carlile et al., 2017 ([arXiv:1710.09967](https://arxiv.org/abs/1710.09967)) |
| **`ISRLU`** | `alpha` | $x$ ($x \ge 0$), $x / \sqrt{1 + \alpha x^2}$ ($x < 0$) | Carlile et al., 2017 ([arXiv:1710.09967](https://arxiv.org/abs/1710.09967)) |
| **`Softsign`** | Fixed | $x / (1 + \|x\|)$ | Bergstra et al., 2009; Glorot & Bengio, AISTATS 2010 |
| **`ArcTan`** / **`LogSigmoid`** | Fixed | $\arctan(x)$ / $\ln(\sigma(x))$ | Standard smooth bounded & overflow-safe log-sigmoid activations |
| **`SwishW`** | **Learnable `w`** | $x \cdot \sigma(w_c x)$ | Ramachandran et al., 2017 ([arXiv:1710.05941](https://arxiv.org/abs/1710.05941)) |
| **`SirenW`** | **Learnable `w`** | $\sin(w_c x)$ | Sitzmann et al., NeurIPS 2020 SIREN ([arXiv:2006.09661](https://arxiv.org/abs/2006.09661)) |
| **`SnakeW`** | **Learnable `w`** | $x + e^{-w_c}\sin^2(e^{w_c} x)$ | Ziyin et al., NeurIPS 2020 ([arXiv:2006.08195](https://arxiv.org/abs/2006.08195)); Lee et al., ICLR 2023 BigVGAN ([arXiv:2206.04658](https://arxiv.org/abs/2206.04658)) |
| **`MishW`** | **Learnable `w`** | $x \cdot \tanh(\text{softplus}(w_c x))$ | Misra, BMVC 2020 ([arXiv:1908.08681](https://arxiv.org/abs/1908.08681), learnable $\beta$) |
| **`ErfAct`** | **Learnable `w`** | $x \cdot \text{erf}(e^{w_c x})$ | Biswas et al., 2021 ([arXiv:2109.04386](https://arxiv.org/abs/2109.04386)) |
| **`PSerf`** | **Learnable `w`** | $x \cdot \text{erf}(\text{softplus}(w_c x))$ | Biswas et al., 2021 ([arXiv:2109.04386](https://arxiv.org/abs/2109.04386)) |

### Runtime-Specialized Research Operators
| Operator | Category | Credit / Reference |
| :--- | :---: | :--- |
| **`GQA` / `CrossGQA`** | Anchor | Ainslie et al., EMNLP 2023 ([arXiv:2305.13245](https://arxiv.org/abs/2305.13245)); Dao et al., ICLR 2024 FlashAttention-2 ([arXiv:2307.08691](https://arxiv.org/abs/2307.08691)) |
| **`GatedDeltaNet`** | Anchor | Yang et al., ICLR 2025 ([arXiv:2412.06464](https://arxiv.org/abs/2412.06464)) |
| **`MoE`** | Anchor | Shazeer et al., ICLR 2017 ([arXiv:1701.06538](https://arxiv.org/abs/1701.06538)); Jiang et al., Mixtral ([arXiv:2401.04088](https://arxiv.org/abs/2401.04088)) |
| **`GroupNorm` / `AdaLN`** | Norm | Wu & He, ECCV 2018 ([arXiv:1803.08494](https://arxiv.org/abs/1803.08494)); Peebles & Xie, ICCV 2023 DiT ([arXiv:2212.09748](https://arxiv.org/abs/2212.09748)) |
| **`RoPE`** | Fluid | Su et al., Neurocomputing 2024 RoFormer ([arXiv:2104.09864](https://arxiv.org/abs/2104.09864)) |
| **`DyT` / `LayerScale` / `SoftCap`** | Fluid | Zhu et al., CVPR 2025 ([arXiv:2503.10622](https://arxiv.org/abs/2503.10622)); Touvron et al., ICCV 2021 CaiT ([arXiv:2103.17239](https://arxiv.org/abs/2103.17239)); Gemma Team, 2024 ([arXiv:2408.00118](https://arxiv.org/abs/2408.00118)) |
| **`PReLU` / `Sin` / `CosGate` / `xATLU`** | Fluid | He et al., ICCV 2015 ([arXiv:1502.01852](https://arxiv.org/abs/1502.01852)); Sitzmann et al., NeurIPS 2020 ([arXiv:2006.09661](https://arxiv.org/abs/2006.09661)); Noel et al., 2021 GCU ([arXiv:2108.12943](https://arxiv.org/abs/2108.12943)); Chabal et al., 2025 |
