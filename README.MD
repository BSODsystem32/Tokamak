<div align="center">
  <img src="assets/brand/banner.svg" width="100%" alt="Tokamak — Deep Learning Compiler. From research to production." />
  <h1>Tokamak (tkm)</h1>
  <p><b>Bare-Metal Markup-to-CUDA Graph JIT Compiler &amp; Deep Learning Engine</b></p>
  <p><i>Zero Python. Zero PyTorch. Zero LLVM. Pure C &amp; NVRTC.</i></p>
  <p>
    <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/release-v14.6.0-blue" alt="Release v14.6.0" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MPL--2.0-orange" alt="MPL-2.0 License" /></a>
    <img src="https://img.shields.io/badge/CUDA-12.6%20%2F%2013.x-76B900" alt="CUDA 12.6 and 13.x" />
    <img src="https://img.shields.io/badge/compute--sanitizer-0%20errors-brightgreen" alt="compute-sanitizer 0 errors" />
  </p>
  <p>
    <b>⚡ Interactive Studio Demo (No GPU):</b>
    <a href="https://bsodsystem32.github.io/Tokamak/"><b>Launch Live Web Demo</b></a> ·
    <a href="docs/CASE_STUDY_RESEARCH_TO_PROD.md"><b>Case Study: Research to Prod without Triton</b></a>
  </p>
  <p>
    <b>📖 Wiki &amp; Cookbook:</b>
    <a href="https://github.com/BSODsystem32/Tokamak/wiki"><b>English</b></a> ·
    <a href="https://github.com/BSODsystem32/Tokamak/wiki/Home-zh-TW"><b>繁體中文</b></a> ·
    <a href="https://github.com/BSODsystem32/Tokamak/wiki/Home-ja"><b>日本語</b></a>
  </p>
</div>

---

## 💡 Why Tokamak?

Modern deep learning research is trapped between two bad choices: stay in slow, memory-hungry Python eager mode, or sink weeks into **Triton**—a leaky "fake Python, real block-level CUDA" abstraction where researchers must manually manage tiling, SRAM staging, masks, and hand-derived backward passes—only to rewrite the model again in C++ to ship it to production.

**Tokamak (`tkm`)** is an open, self-contained **pure-C deep learning JIT compiler and runtime** licensed under **MPL-2.0**, built so **researchers can directly ship their architectural ideas from prototype to production in one binary**. You declare models and custom mathematical formulas in a clean `.tkm` markup language (or visually in the embedded **Tokamak Studio**). Tokamak automatically infers shapes, derives exact symbolic partial derivatives, fuses horizontal GEMMs and vertical pointwise/norm chains, plans a deterministic **Static Arena**, compiles native CUDA C++ in memory via **NVRTC**, and executes the entire forward, backward, and optimizer pipeline inside a **single zero-CPU-overhead `cudaGraphExec_t`**—with running smoothly on a 6 GB laptop GPU as a natural side-effect of zero framework overhead.

Read the full walkthrough in **[docs/CASE_STUDY_RESEARCH_TO_PROD.md](docs/CASE_STUDY_RESEARCH_TO_PROD.md)** or try the **[Zero-GPU Interactive Studio Demo](https://bsodsystem32.github.io/Tokamak/)**.

---

## 🧩 10-Second Taste: Programmable `defop` & Hooks (`v14.0.0`)

Inject custom **Attention score/mask/norm hooks**, **GEMM/FFN epilogues**, or **SSM decay/state-update rules** directly in `.tkm` headers—**zero recompilation, automatic symbolic differentiation, DAG CSE, and Tensor Core fusion**:

```yaml
# Custom Attention hook (ALiBi + Gemma-2 SoftCap) & Custom Twin-FC Epilogue
defop AlibiSoftCap(s, q, k, h, nh) = 30.0 * tanh((s - 0.125 * (h + 1) * abs(q - k)) / 30.0)
defop SwiGLUMod(g, u, w=1.0)       = (g * sigmoid(w * g)) * u

input: 1x256x512
flow:
  layer x 4: {
    attn: {
      branch: RMSNorm -> {
        q: FC(512) -> QKNorm -> RoPE
        k: FC(128) -> QKNorm -> RoPE
        v: FC(128)
      } -> GQA(q=8, kv=2, d=64, causal=true, score=AlibiSoftCap) -> FC(512)
      skip: Identity
    } -> Add

    ffn: {
      branch: RMSNorm -> {
        gate: FC(1024)
        up  : FC(1024)
      } -> SwiGLUMod -> FC(512)
      skip: Identity
    } -> Add
  }
  head: RMSNorm -> FC(10) -> SoftmaxCE
```

---

## 🖥️ Tokamak Studio (`tkm studio`)

A **zero-dependency pure-C HTTP Web Studio** embedded directly inside `tkm.exe` / `tkm` (no Qt, no Electron, no Node/Python, no CDN—works offline and over SSH port-forwarding in English / 繁體中文 / 日本語):

* **Visual Builder $\leftrightarrow$ `.tkm` & Arena Memory Map**: Drag-and-drop blocks, port-to-port wiring, live `PlasmaGroup` / `VEC4` / `DEDUP` fusion inspection, interactive **2D Static Arena Memory Map** (topological lifetime vs. byte offsets, `REG-FUSED (0B)` vs. physical slots, JSON export), instant NVRTC CUDA C++ preview, and one-click GPU benchmarking.
* **Formula Lab**: Write any `defop` formula, inspect live $f(x)$ & $f'(x)$ curves, verify gradients against **4th-order Richardson numerical differentiation ($< 10^{-11}$)**, inspect DAG-CSE CUDA C++, and add directly to the Visual Palette.

<p align="center">
  <img src="assets/studio_visual.png" width="49%" alt="Tokamak Studio Visual DAG Builder and GPU PlasmaGroups" />
  <img src="assets/studio_formula_lab.png" width="49%" alt="Tokamak Studio Formula Lab with Symbolic Auto-Diff and Richardson Gradcheck" />
</p>
<p align="center">
  <img src="assets/studio_arena.png" width="76%" alt="Tokamak Studio Static Arena Memory Map, Fusion Byte Offsets, and Generated NVRTC CUDA C++" />
</p>

---

## 🚀 Core Capabilities

* **Two-Pass Peephole Fusion & Kernel Deduplication**: Horizontal GEMM merge (SwiGLU `2x`, GQA QKV `3x`) + vertical register-confined `PlasmaGroup` fusion (eliminates up to **89%** intermediate VRAM traffic), **128-bit `uint4`** vectorized loads, and structural kernel deduplication (28-layer Transformer: `225 -> 6` unique kernels, **97.3% deduped**).
* **Universal Programmable Hooks (`defop`)**: Multi-variable formula AST with symbolic auto-diff & DAG CSE fused directly into standalone PTX `mma.sync` **Attention JIT** (`score=`, `mask=`, `attn_norm=`), **Twin-FC Epilogues** (`2–3` inputs), and 16-step Checkpointed Adjoint **SSM / GatedDeltaNet JIT** (`decay=`, `beta=`, `state_update=`).
* **Native Mixed Precision & Multi-GPU**: `FP16`, `BF16` (`sm_80+`), `FP8` (`E4M3FN`/`E5M2` with `sm_89+` `cublasLt` Tensor Cores), `W8A16`/`W4A16` (AutoAWQ/AutoGPTQ/GGUF), `INT8`/`INT4` KV-Cache, Activation Checkpointing (**-86.5% Arena VRAM**), plus single-node Pipeline & Tensor Parallelism.
* **First-Principles Mathematical Verification**: Decoupled two-tier audit suite (`tkm_audit`) comparing GPU kernels against a self-verified FP64 reference (**4th-order Richardson FD $< 10^{-9}$**), directional finite-difference `tkm numcheck`, and **0 errors** across `compute-sanitizer` (`memcheck`, `initcheck`, `synccheck`, `racecheck`).
* **Zero-Python End-to-End Inference, Alignment & Serving**: Standalone pure-C binaries for HuggingFace `.safetensors` & `.gguf` LLMs, Multimodal VLMs, Whisper ASR, Diffusion (`DiT`/`UNet`/`SD 1.5` + Feathered Tiled VAE), `QLoRA` / `DPO` / `SimPO` / Online `GRPO` alignment, and an OpenAI-compatible HTTP/SSE server (`tkm_serve`) with Block-Table Paged KV-Cache & Byte-Trie JSON Schema decoding.
* **Embeddable Pure-C SDK & Zero Runtime Lock-In**: Include a single header (`include/tkm.h`) with plain host pointers—no CUDA headers required in host code—or export standalone generated `.cu` kernels alongside a static Arena memory-map JSON (topological lifetimes & exact byte offsets) directly via the pure-C ABI.

---

## 📊 Selected Benchmarks

Measured on a single consumer **NVIDIA GeForce RTX 3060 Laptop GPU** (`sm_86`, 6 GB VRAM, CUDA 13.3, zero Python):

| Workload | Configuration | Key Metric | VRAM / Notes |
| :--- | :--- | :--- | :--- |
| **1B-Scale LLaMA Decode** (787M) | `W4A16 + INT4 KV` (CUDA Graph) | **267.7 tok/s** (`2.21x` vs FP16) | **584 MB** VRAM (`-64%`), 4.16 MB Arena |
| **Qwen2.5-0.5B-Instruct** (HF, `v14.3.1`) | `W4A16 + FP16 KV` / `W4A16 + INT8 KV` | **333.1** / **318.1 tok/s** decode | **`1.80x`** vs FP16 (`3.00 ms/tok`), **3,245 tok/s** Prefill (`+74%`) |
| **Qwen3-1.7B** (HF, QK-Norm) | `W4A16 + INT8 KV` + `--spec-ngram 5` | **165.4 tok/s** (`1.48x` lossless) | **0 extra VRAM**, bit-exact output |
| **SmolLM2-135M** (Paged KV) | `--paged-kv --max-batch 8` | **1,671.1 tok/s** (`5.62x` vs B=1) | CoW prefix sharing across 256 KV pages |
| **Whisper-Tiny ASR** (`11s` WAV, `v14.3.1`) | `W4A16` Fused GPU Mel + FA2 `mma64` | **104.26 ms total (`105.5x` RT)** | **0.81 ms** 30s 128-bin GPU Mel (**~59x** vs CPU, 6.33x kernel) |
| **FA2 `mma.sync` 64×64** (`v14.3.1`) | `HD64/128` FP16 & BF16 (`L1.23c`) | **2.91x–3.59x** Fwd+Bwd vs WMMA | **2.84x–3.16x** zero-`atomicAdd` Bwd (`<= 48.25 KB` SMEM) |
| **Online SoftmaxCE & GradNorm** (`v14.3.1`) | `V=32000` Chunked Head + `37.2M` AdamW | **12.52x** (`51.4 us`) / **2.34x** (`503 us`) | 128-bit `uint4`/`float4`, **66.9% / 88.8%** DRAM, 0 spills |
| **MoE / Plasma / DiT / UNet** (`v14.4.0`) | Grouped WMMA MoE + Warp Norm/AdaLN + `vec4` Conv | **13.0x** MoE / **2.9x–4.7x** Norm & DiT | CUDA-Graph-safe Tensor Core MoE (`473 -> 36.4 ms`), **92% DRAM** `col2im` |
| **Cross-SM Zero-Spill & MoE `K=32`** (`v14.4.1`) | `K_TILE=32` `uint4` MoE + 2D Conv1D `dW` + Barrett Im2Col | **1.80x** MoE e2e / **1.1x–79x** Conv1D `dW` | Strict `0-spill` across `sm_75`–`sm_120` (`legacy=0`), **1.26x–3.95x** Im2Col |
| **Programmable Hooks** | `GQA` (`SigmoidAttn`) / `Twin-FC` (`SwiGLUMod`) / `GDN` (`NT=32`) | **`+7.0%`** / **`-1.9%`** / **`+8.6%`** vs built-in | Full symbolic autograd + FlashAttention-2 / 1-warp JIT |
| **16L BF16 Transformer Train** | `checkpoint: true` (`B=16, S=256`) | **25,296 tok/s** (`AdamW` Graph) | **164.1 MB** Arena (**`-86.5%`** vs 1.22 GB) |
| **Stable Diffusion 1.5** (1.03B) | `512x512` FP16 Resident (`20` steps) | **25.08 s** end-to-end | Fits in **6 GB VRAM**; `768x768` via Tiled VAE |

See **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** for the full multi-architecture training leaderboard, precision matrix, VLM/MoE/Diffusion tables, and methodology.

> **Have an RTX 4090 / A100 / H100 / B200 or cluster node?** Generate a paste-ready hardware & CUDA Graph benchmark report in one command (`./scripts/bench_report.sh` on Linux or `.\scripts\bench_report.ps1` on Windows) and share it in GitHub Discussions!

---

## ⚡ 60-Second Quick Start

> **No compiler? Install in one line or grab prebuilt binaries:**
> - **Linux (`x86_64`)**: `curl -fsSL https://raw.githubusercontent.com/BSODsystem32/Tokamak/main/scripts/install.sh | bash`
> - **Windows (`x64`)**: `irm https://raw.githubusercontent.com/BSODsystem32/Tokamak/main/scripts/install.ps1 | iex`
> - Or download directly from **[GitHub Releases](https://github.com/BSODsystem32/Tokamak/releases/latest)** (`tkm-windows-x64.zip` bundles CUDA runtime DLLs; `tkm-linux-x64.tar.gz` is ~22 MB; SHA256-verified via `SHA256SUMS.txt`). Run `tkm doctor` and `tkm studio --open` immediately.

### 1. Build (Optional, from Source)

Use **CUDA Toolkit 12.6** (the CI baseline) or **CUDA 13.x**. Earlier toolkits are unverified. In particular, the build includes `cuda_fp8.h`, [introduced with CUDA 11.8](https://docs.nvidia.com/cuda/archive/11.8.0/cuda-toolkit-release-notes/index.html). These requirements apply to source builds. See the [CUDA checks](CONTRIBUTING.md#cuda-kernel--safety-requirements) for architecture coverage.

**Windows (MSVC x64 + CUDA 12.6 or 13.x — Parallel & Incremental):**
```cmd
build.bat          # Full incremental build (tkm.exe, tkm.dll, tkm_static.lib, examples, tkm_audit.exe)
build.bat core     # Fast dev loop (tkm_static.lib, tkm.exe, tkm_audit.exe only)
build.bat gate     # One-command pre-PR gate (core build + SMEM lint + audit + 4-tool compute-sanitizer)
build.bat rebuild  # Clean object cache and full rebuild
```
**Linux (GCC + CUDA 12.6 or 13.x):**
```bash
make -j
make gate          # One-command pre-PR gate (add MULTI_SM=1 for cross-arch .cu PTXAS zero-spill sweep)
```

### 2. Diagnose, Launch Studio, Verify & Benchmark
```bash
# Verify GPU, CUDA driver/runtime/NVRTC compatibility, and CUBIN cache
tkm doctor

# Open the local Web Studio (Visual Builder <-> .tkm, Formula Lab, Operator Registry)
tkm studio --port 8080 --open

# Run the decoupled two-tier engine & FP64 mathematical audit suite
tkm_audit --verbose

# Verify analytical CUDA gradients against finite-difference calculus
tkm numcheck

# Run the built-in multi-architecture CUDA Graph training benchmark
tkm bench
```

### 3. Embed via Pure-C ABI (`include/tkm.h`)
```c
#include "tkm.h"

int main(void) {
    TkmRuntime *rt = tkm_load_file("models/resnet_mnist.tkm", 64);
    if (!rt) return 1;
    float images[64 * 28 * 28] = {0};
    uint8_t labels[64] = {0};
    float loss = tkm_runtime_step(rt, images, labels, 1e-3f);
    (void)loss;
    tkm_save_weights(rt, "checkpoint.bin");
    tkm_runtime_free(rt);
    return 0;
}
```

---

## 📚 Documentation Hub

| Document | Contents |
| :--- | :--- |
| **📖 Wiki Cookbook** ([EN](https://github.com/BSODsystem32/Tokamak/wiki) / [繁體中文](https://github.com/BSODsystem32/Tokamak/wiki/Home-zh-TW) / [日本語](https://github.com/BSODsystem32/Tokamak/wiki/Home-ja)) | 5-minute quickstart, paper-formula-to-CUDA recipes, training/HF/GGUF guides, VRAM cheat sheet & FAQ |
| **[docs/SPEC_DSL.md](docs/SPEC_DSL.md)** | Complete `.tkm` markup language, `defop` hooks & operator specification |
| **[docs/CLI_GUIDE.md](docs/CLI_GUIDE.md)** | Full CLI & zero-Python guide (LLM, GGUF, QLoRA, DPO/SimPO/GRPO, VLM, Whisper, Diffusion, `tkm_serve`) |
| **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** | Complete RTX 3060 benchmark suite across training, quantization, serving & real HF models |
| **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** | Compiler pipeline, peephole fusion, liveness arena, GPU backends, audit design & project structure |
| **[docs/C_API.md](docs/C_API.md)** | Public C/C++ ABI, static/shared SDK linking & deployment guide |
| **[docs/OPERATORS.md](docs/OPERATORS.md)** | 98 registered operators & academic paper credits (`tkm list-ops --cited`) |
| **[CONTRIBUTING.md](CONTRIBUTING.md)** | Contributor workflow, automated CI vs. local GPU gate, zero-spill policy & PR checklist |
| **[docs/CONTRIBUTING_OP.md](docs/CONTRIBUTING_OP.md)** | Authoring & contributing formula-defined research operators |
| **[CHANGELOG.md](CHANGELOG.md)** | Release history (`v3.0.0` – `v14.6.0`) |

---

## 📄 License

Tokamak is licensed under the **Mozilla Public License 2.0 (MPL-2.0)** — see [LICENSE](LICENSE), [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt) (NVIDIA CUDA redistributables in prebuilt releases), [Trademark Policy](docs/TRADEMARK.md), and [Brand Guidelines](docs/BRAND.md).
