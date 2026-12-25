# Tokamak Hardware Benchmarks

All measurements below were collected on a single consumer **NVIDIA GeForce RTX 3060 Laptop GPU** (`sm_86`, 6,144 MiB VRAM, CUDA 13.3, Windows 11) with zero Python, zero PyTorch, and zero LLVM runtime dependencies.

---

## 1. Built-in Multi-Architecture Training Suite (`tkm bench`)

End-to-end `Forward + Backward + SGD` captured into a single `cudaGraphExec_t` across 4 architectures (ResNet, ConvNeXt, SIREN, Exotic-LLaMA):

```bash
tkm.exe bench
```

```text
=========================================================================================
 Architecture                       | Batch | FusedK | Arena MB (Saved) | ms/step | Samples/s
------------------------------------+-------+--------+------------------+---------+----------
 ResNet-CNN + 7-Op Aug + SwiGLU     |   512 |     10 |  59.72 MB (67.5%) |   6.720 |   76187.6
 ConvNeXt-Vision + DyT + xATLU      |   256 |     10 |  69.29 MB (72.9%) |   8.977 |   28515.9
 SIREN-PINN Periodic Field Net      |  1024 |     12 |  12.29 MB (72.3%) |   1.133 |  903649.8
 Exotic-LLaMA (4L GQA+QKNorm+RoPE)  |    32 |     48 | 520.31 MB (30.8%) |  41.211 |     776.5
=========================================================================================
```
*(Re-verified on **v14.3.0**, CUDA 13.3, RTX 3060 Laptop GPU `sm_86`; `Exotic-LLaMA` improved **`+34.8%`** over `v14.2.1` `55.543 ms/step` and **`+43.3%`** over `v14.1.2` `59.050 ms/step` via Ampere `mma.sync.m16n8k16` + `ldmatrix` `64×64` FlashAttention-2.)*

---

## 2. 1B-Scale LLaMA Autoregressive Inference (Zero-Host-Update CUDA Graph Decode)

16-Layer LLaMA architecture (`d=2048`, 32 Q-heads / 8 KV-heads, `head_dim=64`, SwiGLU `FFN=5632`, `Vocab=32,000`, `MaxSeq=2048`, 787M params, 4.16 MB Arena) ignited via `tkm_load_string_inference` / `tkm_runtime_ignite_inference` with in-graph GPU greedy sampling (`prompt=128`, `decode=128` tokens):

| Configuration | Allocated VRAM | Prefill (`tok/s`) | Decode (`ms/tok`) | Decode (`tok/s`) | Speedup vs FP16 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **FP16 + FP16 KV** | 1,610 MB | **4,918.9** | 8.268 ms | 120.9 tok/s | 1.00x |
| **W8A16 + FP16 KV** | 982 MB (-39%) | 2,472.6 | 4.374 ms | 228.6 tok/s | 1.89x |
| **W4A16 + FP16 KV** | 624 MB (-61%) | 2,472.1 | 3.808 ms | 262.6 tok/s | 2.17x |
| **W4A16 + INT8 KV** | 592 MB (-63%) | 2,849.8 | 3.754 ms | 266.4 tok/s | 2.20x |
| **W4A16 + INT4 KV** | **584 MB (-64%)** | 2,355.6 | **3.735 ms** | **267.7 tok/s** | **2.21x** |

---

## 3. Precision & Quantization Matrix (8-Layer 1024d Transformer, 91.2M params)

Inference-only forward pass (`B=1, Seq=128`, 3.19 MB Arena) and full AdamW CUDA-Graph training (`B=8, Seq=128`, 294.06 MB Arena) on `sm_86`:

| Mode / Precision | Inference VRAM | Forward (`ms`) | Forward (`tok/s`) | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **FP16** (Native) | 220 MB | **3.057 ms** | **41,872 tok/s** | Train: `43.78 ms/step` (`23,392 tok/s`) |
| **BF16** (Native) | 220 MB | 3.129 ms | 40,911 tok/s | FP32 dynamic range; Train: `52.80 ms/step` (`19,394 tok/s`) |
| **W8A16** | 142 MB (-35%) | 4.091 ms | 31,286 tok/s | Frozen quantized weights + fused dequant GEMM |
| **W4A16** | **84 MB (-62%)** | 5.382 ms | 23,785 tok/s | Group-wise 4-bit weights (`gs=128`) |
| **FP8 (E4M3FN)** | 140 MB (-36%) | 6.578 ms | 19,459 tok/s | `sm_86` software dequant fallback (`sm_89+` uses native `cublasLt` FP8 Tensor Cores) |
| **FP8 (E5M2)** | 140 MB (-36%) | 6.625 ms | 19,320 tok/s | `sm_86` software dequant fallback (`sm_89+` uses native `cublasLt` FP8 Tensor Cores) |

---

## 4. Activation Checkpointing & Diffusion Training (`AdamW` CUDA Graph)

| Workload | Arena VRAM | Savings | Latency (`ms/step`) | Throughput |
| :--- | ---: | ---: | ---: | ---: |
| **16L BF16 Transformer (`B=16, Seq=256`) — Standard** | 1,220.25 MB | baseline | 124.847 ms | 32,808 tok/s |
| **16L BF16 Transformer (`B=16, Seq=256`) — `checkpoint`** | **164.12 MB** | **-86.5%** | 161.924 ms (+29.7%) | 25,296 tok/s |
| **DiT Rectified-Flow (`4L + AdaLN-Zero + 2D-RoPE`, `B=32`)** | 193.82 MB | — | 18.414 ms | **1,737.8 samples/s** |
| **Multi-Scale UNet + Spatial Attn (`32x32x4`, `B=32`)** | 163.11 MB | — | 24.391 ms | **1,312.0 samples/s** |

---

## 5. Real-World HuggingFace Model Benchmarks (Zero-Python Pure-C)

End-to-end runs on official HuggingFace `.safetensors` checkpoints directly via `hf_llm_chat.exe`, `hf_whisper_asr.exe`, and `hf_diffusion.exe` (greedy `--temp 0`, `RTX 3060 Laptop 6 GB VRAM`, `CUDA 13.3`):

### 5.1 LLM Inference (`Qwen2.5` & `Qwen3`, `--max-tokens 128 --max-seq 2048`)

| Model | Configuration | Prefill (`tok/s`) | Decode (`tok/s`) | Decode (`ms/tok`) | Speedup vs FP16 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Qwen2.5-0.5B-Instruct** (494M, 24L, `v14.1.2`) | `FP16 + FP16 KV` | 1,786.6 | 185.5 tok/s | 5.39 ms | 1.00x |
| **Qwen2.5-0.5B-Instruct** (`v14.1.2`) | `W8A16 + FP16 KV` | 1,073.3 | 275.7 tok/s | 3.63 ms | 1.49x |
| **Qwen2.5-0.5B-Instruct** (`v14.3.1`) | `W4A16 + FP16 KV` | **3,245.3** | **333.1 tok/s** | **3.00 ms** | **1.80x** (`+73.8%` Prefill vs `v14.3.0`) |
| **Qwen2.5-0.5B-Instruct** (`v14.3.1`) | `W4A16 + INT8 KV` | **3,243.6** | **318.1 tok/s** | **3.14 ms** | **1.71x** (`+81.6%` Prefill vs `v14.3.0`) |
| **Qwen2.5-0.5B-Instruct** (`v14.3.0`) | `W4A16 + FP16 KV` | 1,867.6 | 326.9 tok/s | 3.06 ms | 1.76x |
| **Qwen2.5-0.5B-Instruct** (`v14.3.0`) | `W4A16 + INT8 KV` | 1,786.5 | 308.0 tok/s | 3.25 ms | 1.66x |
| **Qwen2.5-0.5B-Instruct** (`v14.1.2`) | `W4A16 + FP16 KV` | 1,785.4 | 249.1 tok/s | 4.01 ms | 1.34x |
| **Qwen2.5-0.5B-Instruct** (`v14.1.2`) | `W4A16 + INT8 KV` | 2,007.6 | 270.9 tok/s | 3.69 ms | 1.46x |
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

### 5.2 Speculative Decoding (`Qwen3-1.7B`, `W4A16 + INT8 KV`, `--no-think`)

| Mode | Workload | Decode (`tok/s`) | Speedup | Acceptance / Notes |
| :--- | :--- | ---: | ---: | :--- |
| **Baseline** | C code refactoring (64 tok) | 111.9 tok/s | 1.00x | 572.2 ms |
| **N-gram Prompt Lookup (`--spec-ngram 5`)** | C code refactoring (64 tok) | **165.4 tok/s** | **1.48x** | **0 extra VRAM**, `54.2%` accepted (`2.37 tok/step`), bit-exact output |
| **Draft-Target (`Qwen3-0.6B` -> `1.7B`, `k=5`)** | Open-ended QA | 63.4 tok/s | 0.60x (vs 106.0) | `35.1%` accepted (`2.67 tok/step`); both models are 28L deep (`199` vs `106 tok/s` = 1.88x ratio), so Draft-Target is best suited to larger target/draft ratios (e.g., 7B+ target with 0.5B draft) |

### 5.3 Speech-to-Text ASR (`openai/whisper-tiny`, `jfk.wav` 11.00 s 16 kHz)

| Precision | Mel | Encoder | Decoder (`tok/s`) | Total | RTF | Real-Time Speed |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **FP16** (`v14.3.0`, GPU Mel + FA2 `mma64`) | **2.07 ms** | **15.15 ms** | **107.74 ms (`213.5 tok/s`)** | **124.96 ms** | **`0.0114x`** | **88.0x** |
| **W8A16** (`v14.3.0`, GPU Mel + FA2 `mma64`) | **2.01 ms** | **9.87 ms** | 104.24 ms (`220.6 tok/s`) | **116.12 ms** | **`0.0106x`** | **94.7x** |
| **W4A16** (`v14.3.0`, GPU Mel + FA2 `mma64`) | **1.79 ms** | **9.24 ms** | **93.23 ms (`236.0 tok/s`)** | **104.26 ms** | **`0.0095x`** | **105.5x** |
| **FP16** (`v14.2.1`, CPU Mel + `12+12x cuBLASLt`) | 49.84 ms | 18.73 ms | 114.45 ms (`201.0 tok/s`) | 183.01 ms | `0.0166x` | 60.1x |
| **W8A16** (`v14.2.1`, CPU Mel) | 48.45 ms | 13.18 ms | 91.02 ms (`252.7 tok/s`) | 152.64 ms | `0.0139x` | 72.1x |

> Note (`v14.3.1`): Fused single-pass GPU Mel further cuts cold-start `jfk.wav` Mel latency to **`1.80 / 1.78 / 1.72 ms`** (`FP16 / W8A16 / W4A16`) and warm 30s 128-bin `L1.23a` Mel to **`0.810 ms`** (`6.33x` kernel speedup; see Section 7.8).

### 5.4 Diffusion Text-to-Image (`stable-diffusion-v1-5`, 20-step DPM++, CFG 7.5, `--low-vram`)

| Resolution & Mode | UNet Arena | VAE Arena | End-to-End Total* | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **512x512 FP16** | 95.07 MB | 428.09 MB | 82.02 s | Cold first-run NVRTC compile (602 UNet + 132 VAE kernels) + staged load + 20 steps + decode |
| **512x512 W4A16** | 95.07 MB | 428.09 MB | **54.57 s** | Warm NVRTC cache + W4A16 quantized UNet projections + staged load + 20 steps + decode |
| **768x768 FP16 (`--tiled-vae --vae-tile 512`)** | 213.90 MB | **428.09 MB** | 152.75 s | Feathered Tiled VAE holds VAE Arena constant at 512x512 budget — zero OOM on 6 GB VRAM |

*\*`hf_diffusion.exe --low-vram` timings include sequential CLIP (`123M`) -> UNet (`860M`) -> VAE (`49M`) staging and weight loading per invocation.*

---

## 6. Feature-Specific & Release-Era Observed Results (v7.0 – v12.0)

Observed on **NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM, `sm_86`)** across AWQ/GPTQ, QLoRA, DPO/SimPO/GRPO, VLM, Byte-Trie JSON, GGUF, Paged KV, Host-Offloaded MoE, Hybrid SSM, and Resident SD 1.5:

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

## 7. v13.2 – v14.4.0 Optimization & Programmability Benchmarks

Collected on **NVIDIA GeForce RTX 3060 Laptop GPU** (`sm_86`, 6 GB VRAM, CUDA 13.3, Windows 11, **v14.1.2**).

### 7.1 Reference `.tkm` Training Speedup (`v14.1.2` vs `v11–v12`, `B=16`, `AdamW` CUDA Graph)

| Model | Kernel Dedup (`vec4`) | `v11–v12` (`ms/step`) | `v14.1.2` (`ms/step`) | Throughput (`samples/s`) | Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `models/tiny_moe_lm.tkm` | `10 -> 4` (`60.0%`, `0 vec4`) | 18.820 ms | **15.029 ms** | **1,064.6** | **+25.2%** |
| `models/tiny_dit_flow.tkm` | `62 -> 9` (**`85.5%`**, `5 vec4`) | 16.990 ms | **13.967 ms** | **1,145.5** | **+21.6%** |
| `models/tiny_unet_diffusion.tkm` | `44 -> 17` (`61.4%`, `7 vec4`) | 20.079 ms | **16.589 ms** | **964.5** | **+21.0%** |
| `models/tiny_hybrid_ssm.tkm` | `10 -> 5` (`50.0%`, `1 vec4`) | 17.435 ms | **14.602 ms** | **1,095.8** | **+19.4%** |

### 7.2 Custom `defop` + DAG CSE + 128-bit `vec4` + Kernel Dedup (8-Layer `1024-d` MLP, `B=256`)

All 8 layers deduplicate to **2 unique NVRTC kernels (`77.8%` dedup)** with **2× 128-bit `vec4`** (`ld.global.nc.v4`) pointwise groups and identical `8.69 MB` Arena (`-31.5%` vs unfused):

| Activation Variant | Learnable Tensors | Arena VRAM | Latency (`ms/step`) | Throughput (`samples/s`) |
| :--- | ---: | ---: | ---: | ---: |
| **Built-in `SiLU`** | 18 (8.53M) | 8.69 MB | 4.267 ms | 59,990.6 |
| **Custom `defop CustomSiLU(x) = x * sigmoid(x)`** | 18 (8.53M) | 8.69 MB | **3.789 ms** | **67,565.4** |
| **Custom `defop GatedSin(x, w=1.0) = x * sin(w*x) * sigmoid(x)`** | 26 (8.54M) | 8.69 MB | **3.847 ms** | **66,536.8** |

### 7.3 v14.0 Programmable Compute Hooks & v14.1.1 GDN JIT Block-Size Specialization (`B=16`, 4-Layer `Fwd+Bwd+SGD`)

| Workload / Hook Configuration | Shape / Heads | Arena VRAM | Latency (`ms/step`) | Throughput (`samples/s`) | Overhead vs Built-in |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`GQA` Built-in FlashAttention-2** (`causal=true`) | `1x128x512` (`8Q/2KV, d=64`) | 58.75 MB | **10.060 ms** | 1,590.4 | baseline |
| **`GQA` + `attn_norm=SigmoidAttn(s, seq)`** | `1x128x512` (`8Q/2KV, d=64`) | 58.75 MB | **10.768 ms** | 1,485.9 | `+7.0%` |
| **`GQA` + `score=AlibiSoftCap` + `mask=CausalWin`** | `1x128x512` (`8Q/2KV, d=64`) | 58.75 MB | **11.830 ms** | 1,352.4 | `+17.6%` |
| **`Twin-FC` Built-in `SwiGLU`** | `1x128x512 -> 1024` | 74.75 MB | 9.657 ms | 1,656.9 | baseline |
| **`Twin-FC` + `SwiGLUMod(g, u)`** (2-input epilogue) | `1x128x512 -> 1024` | 74.75 MB | **9.476 ms** | **1,688.5** | **`-1.9%` (zero overhead)** |
| **`GatedDeltaNet` Built-in** (`H=8, D=32`) | `1x64x256` | 6.88 MB | **6.521 ms** | 2,453.5 | baseline |
| **`GatedDeltaNet` Hook (`MambaDecay + LinearGLA`, `NT=32` 1-warp)** | `1x64x256` (`H=8, D=32`) | 6.88 MB | **7.079 ms** | 2,260.1 | `+8.6%` (zero `__syncthreads`) |
| **`GatedDeltaNet` Hook (`MambaDecay + LinearGLA`, `NT=64`)** | `1x64x256` (`H=4, D=64`) | 6.88 MB | 11.838 ms | 1,351.6 | — |
| **`GatedDeltaNet` Hook (`MambaDecay + LinearGLA`, `NT=128`)** | `1x64x256` (`H=2, D=128`) | 6.88 MB | 19.135 ms | 836.2 | — |

### 7.4 v14.1.2 Parallel Incremental Build System (Windows MSVC x64 + CUDA 13.3, 12-Unit CUDA Split)

| Build Scenario | Command | Units Built / Cached | Wall Time |
| :--- | :--- | :--- | ---: |
| **No-op Incremental Check** | `build.bat` | `0 built / 80 up-to-date` | **0.26 s** |
| **Single C File Edit** (`src/tkm_codegen.c`) | `build.bat core` | `4 built / 31 up-to-date` | **1.60 s** |
| **Single CUDA Unit Edit** (`src/tkm_kv_kernels.cu`) | `build.bat core` | `4 built / 31 up-to-date` | **4.07 s** |
| **Full Clean Parallel Build** (DLL + Static + CLI + Audit + 10 Examples) | `build.bat clean && build.bat all` | `80 built / 0 up-to-date` | **36.68 s** |

### 7.5 v14.2.0 GatedDeltaNet Chunk-wise WY Parallel Tensor Core Training (`RTX 3060 Laptop sm_86`)

End-to-end 4-Layer `GatedDeltaNet` (`d_model=256`, `Fwd+Bwd+SGD` in a single `cudaGraphExec_t`) comparing `v14.1.2` warp-specialized recurrence vs `v14.2.0` `CHUNK_SIZE=16` WY Tensor Core (`tkm_gdn_chunk.cu`):

| Workload (`4L GatedDeltaNet`, `C=256`) | Batch / Seq | Head Config | `v14.1.2` Recurrence | `v14.2.0` Chunk-WY TC | Speedup |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **Built-in `GatedDeltaNet`** | `B=16, T=64` | `H=8, D=32` | 6.521 ms/step | **3.940 ms/step** (`4,061 samp/s`) | **1.66x** |
| **Built-in `GatedDeltaNet`** | `B=16, T=64` | `H=4, D=64` | 11.838 ms/step* | **4.037 ms/step** (`3,964 samp/s`) | **2.93x** |
| **Built-in `GatedDeltaNet`** | `B=16, T=64` | `H=2, D=128` | 19.135 ms/step* | **4.341 ms/step** (`3,686 samp/s`) | **4.41x** |
| **`decay=MambaDecay` Hook** (Pointwise Gate JIT + WY TC) | `B=16, T=64` | `H=4, D=64` | 11.838 ms/step | **4.298 ms/step** (`3,722 samp/s`) | **2.75x** |
| **Built-in `GatedDeltaNet` (Long Seq)** | `B=8, T=256` | `H=4, D=64` | — | **6.154 ms/step** (`1,300 samp/s`) | — |
| **`decay=MambaDecay` Hook (Long Seq)** | `B=8, T=256` | `H=4, D=64` | — | **5.911 ms/step** (`1,354 samp/s`) | — |
| **Built-in `GatedDeltaNet` (Long Seq, `D=128`)** | `B=8, T=256` | `H=2, D=128` | — | **6.357 ms/step** (`1,258 samp/s`) | — |

*\*Compared against v14.1.2 `NT=64` / `NT=128` `GatedDeltaNet` Hook (`MambaDecay + LinearGLA`) recurrence baselines from Section 7.3.*

### 7.6 v14.2.1 `cuBLASLt` Epilogue Fusion & Ampere `cp.async` Hook Benchmarks (`RTX 3060 Laptop sm_86`)

| Workload (`v14.2.1`) | Fusion / Kernels | Arena VRAM | Latency (`ms/step`) | Throughput | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`models/tiny_dit_flow.tkm`** (`B=16`, AdamW) | **19× `cuBLASLt` Epilogue**, `43 -> 6` (`86.0%` dedup) | 96.68 MB | **13.219 ms** | **1,210.4 samp/s** | **`+28.5%`** vs v12 (`16.990 ms`), **`+5.7%`** vs v14.1.2 (`13.967 ms`) |
| **8L `1024-d` MLP `GELU`** (`B=256`, SGD) | **9/9 `cuBLASLt` Epilogue (`0` NVRTC kernels)** | **4.51 MB (`-47.0%`)** | **3.945 ms** | **64,893.7 samp/s** | Zero standalone Bias/GELU kernel launches |
| **8L `1024-d` MLP `ReLU`** (`B=256`, SGD) | **9/9 `cuBLASLt` Epilogue (`0` NVRTC kernels)** | **4.51 MB (`-47.0%`)** | **3.795 ms** | **67,466.0 samp/s** | Zero standalone Bias/ReLU kernel launches |
| **4L `GQA` Built-in FA2 `cp.async`** (`1x128x512`, `d=64`, `B=16`) | `4 -> 1` PlasmaGroup (`75%` dedup) | 38.08 MB | **9.349 ms** | 1,711.4 samp/s | 2-stage Ampere `cp.async` double-buffering |
| **4L `GQA` + `attn_norm=SigmoidAttn`** (`1x128x512`, `d=64`, `B=16`) | `4 -> 1` + Hook JIT `cp.async` | 38.08 MB | **8.920 ms** | **1,793.8 samp/s** | Faster than built-in Softmax (`-4.6%`) |
| **4L `GQA` + `AlibiSoftCap` + `CausalWin`** (`1x128x512`, `d=64`, `B=16`) | `4 -> 1` + Dual-Hook JIT `cp.async` | 38.08 MB | **8.847 ms** | **1,808.5 samp/s** | Faster than built-in Softmax (`-5.4%`) via early-stop |
| **4L `GQA` Built-in FA2 `cp.async`** (`1x256x512`, `d=128`, `B=8`) | `4 -> 1` PlasmaGroup (`75%` dedup) | 42.08 MB | **10.864 ms** | 736.4 samp/s | `HD=128` 2-stage double-buffering (`<= 43.1 KB` SMEM) |

### 7.7 v14.3.0 GPU Whisper Mel, W4A16 Coalesced GEMV & Ampere `mma.sync` 64×64 FA2 (`RTX 3060 Laptop sm_86`)

| Workload (`v14.3.0`) | Previous (`v14.2.x`) | `v14.3.0` | Speedup | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **Whisper Log-Mel (30s, 128-bin)** (`L1.23a`) | ~48.0 ms (CPU) | **2.46 ms** | **~19.5x** | Stockham 400-pt RFFT + Slaney Mel + `atomicMax` on GPU |
| **W4A16 `lm_head` (`1536×151936`, `L1.23b`)** | Half-Warp GEMV | **291 GB/s** | **1.15x** | 8-thread Quarter-Warp 128B coalesced (`86.6%` of 336 GB/s peak) |
| **W4A16 `lm_head` (`896×151936`, `L1.23b`)** | Half-Warp GEMV | Quarter-Warp | **1.12x** | Canonical `[N_out, K/8]` layout, CUDA Graph safe |
| **`Qwen2.5-0.5B-Instruct` (`W4A16 + FP16 KV`)** | 249.1 tok/s (`v14.1.2`) | **326.9 tok/s** | **1.31x** | `3.06 ms/tok` (**`1.76x`** vs FP16 `185.5 tok/s`) |
| **`Qwen2.5-0.5B-Instruct` (`W4A16 + INT8 KV`)** | 270.9 tok/s (`v14.1.2`) | **308.0 tok/s** | **1.14x** | `3.25 ms/tok` (**`1.66x`** vs FP16 `185.5 tok/s`) |
| **FA2 Kernel (`B=2, S=512, 12Q/4KV, d=64, FP16`)** (`L1.23c`) | WMMA `32×16` | **`mma.sync` `64×64`** | **2.04x** | Fwd **`3.41x`**, Bwd **`1.79x`** (zero `atomicAdd`) |
| **FA2 Kernel (`B=2, S=512, 12Q/4KV, d=128, FP16`)** (`L1.23c`) | WMMA `32×16` | **`mma.sync` `64×64`** | **2.44x** | Fwd **`5.74x`**, Bwd **`1.96x`** (zero `atomicAdd`) |
| **FA2 Kernel (`B=2, S=1024, 8Q/2KV, d=128, BF16`)** (`L1.23c`) | WMMA `32×16` | **`mma.sync` `64×64`** | **2.49x** | Fwd **`5.07x`**, Bwd **`2.04x`** (zero `atomicAdd`) |
| **4L `GQA` Training (`1x128x512, d=64, B=16`)** | 9.349 ms/step | **5.959 ms/step** | **1.57x** | `2,685.1 samples/s` (`+68.8%` vs `v14.1.2` `10.060 ms`) |
| **4L `GQA` Training (`1x256x512, d=128, B=8`)** | 10.864 ms/step | **6.800 ms/step** | **1.60x** | `1,176.4 samples/s` (`mma64` + `ldmatrix` + XOR swizzle) |
| **`tkm bench` `Exotic-LLaMA (4L GQA+QKNorm+RoPE)`** | 55.543 ms/step | **41.211 ms/step** | **1.35x** | `776.5 samples/s` (`+43.3%` vs `v14.1.2` `59.050 ms`) |

### 7.8 v14.3.1 `ncu` & SASS-Guided Kernel Micro-Benchmarks (`RTX 3060 Laptop sm_86`, 0 Local Spills)

Locked-clock Nsight Compute (`ncu`) before/after measurements across PR #65 and PR #66:

| Kernel / Workload (`v14.3.1`) | `v14.3.0` | `v14.3.1` | Speedup | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **Online SoftmaxCE (`V=32000`, 51 chunks)** | 32,838.7 us (643.9 us) | **2,623.6 us (51.4 us)** | **12.52x** | 1 CTA/row + `uint4` + 2-pass online; DRAM `7.1% -> 66.9%` |
| **Whisper GPU Log-Mel Kernel (`30s, 128-bin`)** | 705.9 us | **111.6 us** | **6.33x** | Fused STFT+Mel in SMEM + sparse `d_fb_span` |
| **Whisper GPU Log-Mel End-to-End (`L1.23a`, incl. H2D+D2H)** | 2.46 ms | **0.810 ms** | **3.04x** | **`~59x`** vs CPU `~48 ms`; `err80=1.11e-5`, `err128=5.32e-5` |
| **Multi-Tensor Grad Norm (`37.2M` params)** | 1,174.4 us | **502.9 us** | **2.34x** | Contiguous CTA slice + `float4` + 64-float FP64 flush; DRAM `88.8%` |
| **FA2 `mma64` Bwd `dQ` (`HD64 / HD128 FP16`, `B2 S512`)** | 196.9 / 451.6 us | **160.8 / 267.0 us** | **1.22x / 1.69x** | Native `32×HD` K/V tiles (`<= 48 KB` SMEM) |
| **FA2 `mma64` Bwd `dKV` (`HD64 / HD128 FP16`, `B2 S512`)** | 357.9 / 652.3 us | **279.4 / 404.5 us** | **1.28x / 1.61x** | Native `32×HD` Q/dO tiles + `uint4` `O·dO` |
| **FA2 `mma64` `L1.23c` vs WMMA (`HD64 / HD128 FP16 / HD128 BF16`)** | 2.04x / 2.44x / 2.49x | **2.91x / 3.54x / 3.59x** | — | Bwd vs WMMA jumped to **`2.84x / 3.07x / 3.16x`** |
| **GDN Chunk WY `grads_bwd` (`D=32 / 48 / 64 / 128`)** | 45.6 / 61.7 / 81.7 / 180.2 us | **29.3 / 39.8 / 46.2 / 100.6 us** | **1.55x–1.79x** | WMMA `KS_tile` + 128-thread reductions + cached `K_hat` |
| **GDN Chunk WY `state_prop_fwd` (`FP16 / BF16`)** | 21.3 / 21.7 us | **13.6 / 15.5 us** | **1.57x / 1.40x** | 128-bit `float4` vectorized GMEM loads/stores |
| **GDN Chunk WY `dS_prop_bwd` (`FP16 / BF16`)** | 32.5 / 33.2 us | **27.1 / 30.0 us** | **1.20x / 1.11x** | Eliminated duplicate `Q_hat`/`K_hat` GMEM reads |
| **GDN Chunk WY `wy_prep_fwd`** | 18.1 us | **16.1 us** | **1.12x** | WMMA `K@K^T` + full-FP32 `float4` `W`/`U` |
| **GDN Programmable JIT Backward (`SSM.tkm`, `B=32`)** | 131.0 us | **85.4 us** | **1.53x** | Dead `du_j` pruning + SMEM `s_ds` + `D==NT` elision |
| **W4A16 Prefill WMMA GEMM (`L1.22a`)** | 63.5 us | **39.9 us** | **1.59x** | `K_TILE=32` + 1-per-thread `uint4` `X` + single `scale`/`zero` |
| **`Qwen2.5-0.5B-Instruct` W4A16 Prefill (`FP16 / INT8 KV`)** | 1,867.6 / 1,786.5 tok/s | **3,245.3 / 3,243.6 tok/s** | **1.74x / 1.82x** | Real HF checkpoint end-to-end (`+73.8% / +81.6%`; Decode **333.1 / 318.1 tok/s**) |
| **`openai/whisper-tiny` (`jfk.wav` 11s) GPU Mel (`FP16 / W8 / W4`)** | 2.07 / 2.01 / 1.79 ms | **1.80 / 1.78 / 1.72 ms** | **1.04x–1.15x** | Cold-start host+H2D+GPU Mel+D2H (`0.810 ms` warm 30s `L1.23a`) |

### 7.9 v14.4.0 Grouped WMMA MoE, Warp-Per-Row Plasma/AdaLN & `vec4` Conv/GroupNorm (`RTX 3060 Laptop sm_86`)

End-to-end `AdamW` CUDA-Graph training (`B=16`, 100 steps) compared against `v11–v12` and `v14.1.2` (Section 7.1), plus `B=32` runs:

| Model (`v14.4.0`, `AdamW` CUDA Graph) | `v11–v12` (`ms/step`) | `v14.1.2` (`ms/step`) | `v14.4.0` (`ms/step`) | Throughput (`samples/s`) | Speedup vs `v14.1.2` / `v11–v12` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `models/tiny_moe_lm.tkm` (`B=16`) | 18.820 ms | 15.029 ms | **3.332 ms** | **4,802.5** | **4.51x** / **5.65x** |
| `models/tiny_hybrid_ssm.tkm` (`B=16`) | 17.435 ms | 14.602 ms | **3.500 ms** | **4,571.7** | **4.17x** / **4.98x** |
| `models/tiny_dit_flow.tkm` (`B=16`) | 16.990 ms | 13.967 ms | **8.048 ms** | **1,988.2** | **1.74x** / **2.11x** |
| `models/tiny_unet_diffusion.tkm` (`B=16`) | 20.079 ms | 16.589 ms | **13.894 ms** | **1,151.6** | **1.19x** / **1.45x** |
| `models/tiny_moe_lm.tkm` (`B=32`) | — | — | **3.539 ms** | **9,042.3** | Grouped WMMA Tensor Core MoE (`6.75 MB` Arena) |
| `models/tiny_llama_lm.tkm` (`B=32`) | — | — | **6.998 ms** | **4,573.0** | Warp-per-row Plasma Norm (`71.00 MB` Arena) |

`nsys` / `ncu` kernel-level breakdown across PR #74 – PR #77 (all verified with 0 errors across `compute-sanitizer` `memcheck`/`initcheck`/`synccheck`/`racecheck`):

| Subsystem / Kernel (`v14.4.0`) | `v14.3.1` | `v14.4.0` | Speedup | Hardware Metrics / Notes |
| :--- | ---: | ---: | ---: | :--- |
| **MoE End-to-End GPU (`tiny_moe_lm`, `B=32, 20 steps`)** | 473.0 ms | **36.4 ms** | **13.0x** | CUDA-Graph-safe Grouped WMMA TC (0 host sync, 0 extra VRAM) |
| **MoE Fwd GEMMs / Bwd `dW` / Bwd `dH+dX`** | 194.4 / 197.5 / 67.0 ms | **4.57 / 6.66 / 4.83 ms** | **42.5x / 29.6x / 13.9x** | Replaced scalar per-expert loop with device-side grouped WMMA |
| **Plasma Norm `fwd_g0` / `bwd_g0` (`tiny_llama_lm`, `B=32`)** | 15.0 / 69.3 us | **8.0 / 23.8 us** | **1.88x / 2.91x** | 8-rows/CTA warp-per-row `uint4`; `78–82%` DRAM, `0%` barrier stall |
| **DiT `adaln_fwd` / `adaln_bwd_dx` (`tiny_dit_flow`, `B=16`)** | 63.5 / 78.0 us | **13.8 / 21.6 us** | **4.60x / 3.61x** | Register-cached warp-per-row (`C <= 512`), `78.9%` DRAM |
| **DiT `adaln_bwd_dmod` / `bcast_mul_bwd_db`** | 54.8 / 46.9 us | **11.7 / 11.2 us** | **4.68x / 4.19x** | 2D coalesced `(32, 8)` tile reduce (`Sec/Req 17–30 -> 1.5–2.0`) |
| **UNet `col2im` / `im2col` (`tiny_unet_diffusion`, `B=16`)** | 39.37 / 37.45 ms | **14.96 / 28.14 ms** | **2.63x / 1.33x** | 128-bit `uint4` + div-free `stride=1/2` (`92.0% / 87.8%` DRAM) |
| **UNet `GroupNorm bwd_params`** | 10.08 ms | **6.09 ms** | **1.66x** | 2D coalesced split-reduce (`Sec/Req 16.48 -> 1.50`, `LG 37% -> 0%`) |
| **`tkm bench` `ConvNeXt-Vision + DyT + xATLU` (`B=256`)** | 8.977 ms (`v14.3.0`) | **8.326 ms** | **1.08x** | `30,746.6 samples/s` (`+7.8%` via `vec4` Conv + Plasma Norm) |
