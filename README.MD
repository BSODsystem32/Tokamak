<div align="center">
  <img src="assets/logo.png" width="220" alt="Tokamak Logo" />
  <h1>⚡ Tokamak (tkm)</h1>
  <p><b>Bare-Metal Markup-to-CUDA Graph JIT Compiler & Deep Learning Engine</b></p>
  <p><i>Zero Python. Zero PyTorch. Zero LLVM. Pure C & NVRTC.</i></p>
  <p><b>Current release: v11.0.0</b></p>
</div>

---

## 💡 What is Tokamak?

**Tokamak (`tkm`)** is an ultra-lightweight, high-performance deep learning JIT compiler designed for researchers and hackers who want to build custom neural network architectures like puzzle blocks—**without being forced into the heavy Python / PyTorch / Triton ecosystem.**

You write your model architecture in a clean `.tkm` markup DSL. Tokamak parses the computational DAG, automatically infers all tensor shapes, applies a two-pass peephole fusion optimizer (horizontal GEMM merge + vertical register confinement), and compiles the entire forward, backward, and optimizer pipeline into **native CUDA C++ via in-memory NVRTC**—finally launching as a **single, zero-CPU-overhead `cudaGraphExec_t`**.

### v11.0.0 highlights

Tokamak 11.0.0 delivers **Block-Table Paged KV-Cache & Iteration-Level Continuous Batching, Token-Grouped & Host-Offloaded Sparse `MoE`, Pure-C Audio / OpenAI Whisper ASR + `mmproj.gguf` Vision, and Hybrid `GatedDeltaNet` Linear-Attention / State-Space Models**, expanding the verified operator registry to **72** operators:

* **Block-Table Paged KV-Cache, Zero-Copy CoW Prefix Sharing & Continuous Batching (`include/tkm.h`, `src/tkm_v11_kernels.cuh`, `examples/tkm_serve.c`)**:
  * Allocates a unified 16-token physical KV page pool (`FP16` or symmetric `INT8`) with 64-bit FNV-1a + exact token-verified Copy-on-Write (`CoW`) prefix caching, `tkm_runtime_paged_fork_seq` tail-page splitting, multi-sequence batched decode (`tkm_runtime_paged_decode_batch`), and per-sequence `TkmSampleCfg` + grammar bitmask GPU sampling (`tkm_runtime_paged_sample_batch`).
  * Upgrades `tkm_serve` (`--paged-kv --max-batch B --kv-blocks N`) with an iteration-level Continuous Batching scheduler that admits new prompts between decode ticks, reaching **`1,671.1 tok/s`** aggregate decode across `B=8` concurrent clients (`5.62x` over `B=1`) with automatic CoW system-prompt block reuse.
* **Advanced Sparse `MoE`: Token-Grouped Tensor Core GEMM, Shared Experts, MoE QLoRA & Pinned Host Offload (`src/tkm_gpu.cu`)**:
  * Buckets routed `(token, slot)` pairs by expert ID (`rows >= 8`) to dispatch contiguous Tensor Core `cuBLAS` / `W4A16` WMMA GEMMs (`16,015.5 tok/s` `FP16` and `14,772.8 tok/s` `W4A16` grouped prefill), adds DeepSeek-MoE / Qwen2-MoE Shared Experts (`shared_interm`, `shared_gate=true|false`) and per-expert `MoE` LoRA/QLoRA (`FP16`/`W8A16`/`W4A16` with exact router-Jacobian `dX` gradients), and supports 2-stream double-buffered Pinned Host RAM expert offloading (`offload=host` / `tkm_runtime_enable_moe_host_offload`, cutting `FP16` MoE VRAM by **`70.0%`**).
* **Pure-C Audio Codec, OpenAI Whisper ASR (`Conv1D` + `CrossGQA` + `PosEmbed1D`) & `mmproj-*.gguf` VLM (`src/tkm_audio.c`, `examples/hf_whisper_asr.c`)**:
  * Standalone zero-dependency pure-C audio frontend (`include/tkm_audio.h`, `src/tkm_audio.c`—kept strictly outside `libtkm`): decodes RIFF/WAVE (`8/16/24/32-bit` PCM & `32/64-bit` IEEE float) and Base64 audio URIs, resamples arbitrary sample rates via a Blackman windowed-sinc filter, computes exact $N=400$ Stockham mixed-radix ($4\times 4\times 5\times 5$) RFFTs, and extracts 80/128-bin Slaney-normalized log-Mel spectrograms.
  * Adds DSL `Conv1D` (`OP_CONV1D`, dense/grouped/depthwise causal + `TKM_ST_PERMUTE_CONV1D_OIK`), `PosEmbed1D`, and encoder-decoder `CrossGQA` (`OP_CROSS_ATTN` + `tkm_runtime_set_cross_context` / `tkm_runtime_get_cross_context_grads`), powering `hf_whisper_asr` (**`RTF = 0.0174x`** / `57.4x` real-time on `whisper-tiny` `W8A16`) and OpenAI `POST /v1/audio/transcriptions` & `/v1/audio/translations` in `tkm_serve`, alongside `mmproj-*.gguf` CLIP/SigLIP vision projector loading in `hf_vlm_chat` and `tkm_serve`.
* **Hybrid Linear-Attention / State-Space Operator (`GatedDeltaNet` / `OP_GATED_DELTANET`, `models/tiny_hybrid_ssm.tkm`)**:
  * Adds `GatedDeltaNet(heads=H, d=D)` (aliases `DeltaNet`, `SSM`) with L2-normalized key/query delta-rule recurrence $S_t = \gamma_t S_{t-1} + \beta_t (v_t - \gamma_t S_{t-1} k_t) k_t^\top$ in $O(1)$ recurrent state memory inside `decode_exec`, `spec_exec` (with speculative state rollback), and Paged-KV runtimes, 16-step checkpointed exact reverse-time adjoint backward (`< 1e-9` vs FP64 FD), `FP16`/`W8A16`/`W4A16` quantization, and LoRA/QLoRA.

### v10.0.0 highlights

Tokamak 10.0.0 introduces a **Zero-Dependency Single-File `.gguf` Engine, DSL-Native Sparse Mixture-of-Experts (`OP_MOE_FFN`), `Qwen2.5-VL` ViT Primitives (`d=80/96`, `2D-RoPE`, `window_2d`), and CUDA-Graph-Safe Multimodal Fine-Tuning (`SFT` / `VLM-DPO`)**, expanding the verified operator registry to **69** operators:

* **Zero-Dependency Pure-C Single-File `.gguf` Loader & Tokenizer (`src/tkm_gguf.c`, `src/tkm_tokenizer.c`)**:
  * Memory-maps single-file `.gguf` v2/v3 checkpoints (`CreateFileMappingA` / `mmap`) with strict bounds validation, typed metadata & tensor introspection (`tkm_gguf_*`), full GGML block decoding (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`), and a **lossless `0-ULP` fast-path** repacking `Q4_0 -> W4A16(group=32)` and `Q8_0 -> W8A16(group=32)` directly (preserving `0-ULP` exactness across NeoX split-half RoPE row permutations and head-tiled `QKNorm`).
  * Extends `tkm_tokenizer` (kept strictly outside `libtkm`) with `tkm_tokenizer_from_arrays` and `tkm_tokenizer_load_gguf`, supporting both `"gpt2"` ByteLevel BPE and `"llama"` SentencePiece BPE (`U+2581` space prefix, `<0xHH>` UTF-8 byte fallback, and score-ranked greedy merges) across `hf_llm_chat`, `tkm_serve`, `qlora_finetune`, and `align_finetune`.
* **DSL-Native Sparse Mixture-of-Experts (`MoE` / `OP_MOE_FFN`, `src/tkm_gpu.cu`, `models/tiny_moe_lm.tkm`)**:
  * Adds `MoE(experts=E, top_k=K, interm=D, norm_topk=true|false)` with warp-reduced stable softmax + deterministic Top-$K$ routing, per-selected-expert SwiGLU execution across `FP16`, `W8A16`, and `W4A16`, static `decode_exec` and `spec_exec` CUDA Graph compatibility, full analytical backward (`dW_router`, `dW_gu`, `dW_down`, `dX` verified to `< 6e-12` FP64 4th-order FD), and `.safetensors` + 3D-packed `.gguf` (`ffn_{gate,up,down}_exps.weight`) loading.
* **`Qwen2-VL` / `Qwen2.5-VL` Dynamic-Resolution ViT (`d=80/96`, `RoPE(mode=2d)`, `window_2d`)**:
  * Generalizes `QKV-Prep` and 2-pass Tensor Core WMMA `GQA` to `head_dim = 80` and `96`, adds 2D $(y, x)$ spatial patch `RoPE(mode=2d)` and 2D spatial block attention masking (`window_2d`), `TKM_ST_SUM_TEMPORAL_PAIR` 5D `Conv3D(kt=2)` temporal folding, and `tkm_image_preprocess_qwen2vl` + `tkm_build_qwen2vl_mrope_positions`.
* **CUDA-Graph-Safe Multimodal `VLM` Fine-Tuning (`SFT`, `VLM-DPO` & 2-Graph Backprop)**:
  * Adds `tkm_runtime_set_multimodal_features`, `tkm_runtime_clear_multimodal_features`, `tkm_runtime_get_multimodal_grads`, `tkm_runtime_step_multimodal_tokens`, `tkm_runtime_step_dpo_multimodal_tokens`, and `tkm_runtime_step_with_dout` backed by fixed-address device buffers (`d_mm_train_*`), enabling single-graph `SmolVLM` QLoRA SFT (`74.7 ms/step`), `VLM-DPO` (`163.6 ms/step`), and end-to-end 2-graph vision-connector gradient backpropagation.

### v9.0.0 highlights

Tokamak 9.0.0 accelerates **Inference & Structured Output** and upgrades **`tkm_serve` + Public C ABI** for production multi-session serving, tool calling, and embeddings—without adding any Python, PyTorch, or external runtime dependencies:

* **Vocabulary Byte-Trie, TCO Self-Loop Pruning & Shared `TkmVocabTrie` (`include/tkm_grammar.h`, `src/tkm_grammar.c`)**:
  * Builds a flat radix Byte-Trie (`tkm_vocab_trie_build` / `tkm_vocab_trie_free`) shareable across grammars (`tkm_grammar_{from_ebnf,from_json_schema,json_object}_with_trie`) with 64-slot LRU bitmask caching, zero per-step mallocs, tail-call optimization (`gram_expand_state` avoiding stack growth on `*`/`+`), and self-loop subtree pruning (`gram_trie_dfs`), boosting `152K`-vocab `--json-schema` decode on `Qwen3-0.6B` from `16.0 tok/s` to **`174.5 tok/s`** (`10.9x` speedup).
* **Multi-Row `W4A16`/`W8A16` GEMV, Static `spec_exec` CUDA Graph & Split-KV Flash-Decoding (`src/tkm_gpu.cu`)**:
  * Adds register-broadcast multi-row quantized GEMV kernels (`2 <= rows <= 8`, `k_w4a16_multirow_gemv_fwd_h`, `k_w8a16_multirow_gemv_fwd_h`), static `spec_exec` CUDA Graph verification (`num_draft <= 7`, `M <= 8`) with device-resident `d_spec_ctrl` (reaching **`253.3 tok/s`** at `1.79 tok/step` on `Qwen3-0.6B --spec-ngram 5`), and CUDA-Graph-safe Split-KV Flash-Decoding (`k_gqa_splitkv_part_{h,q8,q4}` + `k_gqa_splitkv_reduce_h`, up to 16 splits with 1-split fast exit for `kv_len <= 128`).
* **Multi-Slot LRU `TkmKvSnapshot`s, `POST /v1/embeddings` & OpenAI Function Calling (`include/tkm.h`, `examples/tkm_serve.c`)**:
  * Adds opaque host prefix KV-Cache snapshots (`tkm_kv_snapshot_{create,free,num_tokens}`, `tkm_runtime_{save,restore}_kv_snapshot`) powering `--kv-slots` (default 4, max 16) multi-session LRU caching in `tkm_serve` with `/health` `kv_slots_used`/`kv_slots_total` reporting.
  * Adds hidden-state pooled embeddings (`tkm_runtime_hidden_dim`, `tkm_runtime_embed_tokens`, `TKM_EMBED_POOL_{LAST,MEAN}`) and `POST /v1/embeddings` (`float`/`base64`, `dimensions`, `pooling`), plus OpenAI `tools`/`tool_choice` (`none`, `auto`, `required`, forced function) with `<tools>` injection, `anyOf` JSON Schema Byte-Trie constraint, and non-streaming/SSE `tool_calls` emission.

### v8.0.0 highlights

Tokamak 8.0.0 introduces **Single-Base Post-Training Alignment (`DPO` / `SimPO` / Online `GRPO`) and a Pure-C Multimodal `VLM` & OpenAI Vision Server Engine**, expanding the operator registry to 68 verified operators with zero Python, PyTorch, or external image-library dependencies:

* **Zero-Extra-VRAM Single-Base Alignment (`DPO` / `SimPO` / Online `GRPO`)**:
  * Adds sequence/per-token log-probability evaluation (`tkm_runtime_eval_logprobs_tokens`), signed sequence-weighted backward (`tkm_runtime_backward_weighted_tokens` accumulating exact LoRA gradients across chunks and passes), single-base DPO/SimPO (`tkm_runtime_step_dpo_tokens`, toggling `tkm_runtime_set_lora_scale(0.0f)` for frozen W4A16 reference log-probs vs `1.0f` for policy—zero extra base model copy in VRAM), and live GPU-rollout online GRPO (`tkm_runtime_step_grpo_tokens` with C `TkmRewardFn`, group advantage normalization, PPO clipping, and Schulman KL penalty).
  * Standalone CLI (`examples/align_finetune.c`): aligns HuggingFace models in `--algo dpo|simpo|grpo` and exports HuggingFace PEFT `adapter_model.safetensors` + `adapter_config.json` directly reloadable by `hf_llm_chat` and `tkm_serve`.
* **Universal Pure-C Multimodal `VLM` Primitives (`PosEmbed2D`, `PixelShuffle`, `3D M-RoPE`)**:
  * Adds learnable 2D grid positional embeddings (`OP_POS_EMBED_2D` supporting `mode=bilinear` and Idefics3/SigLIP `mode=bucket`), spatial channel-packing `OP_PIXEL_SHUFFLE` (`PixelShuffle(r)`), 3D Multimodal RoPE (`mrope_t`, `mrope_h`, `mrope_w` + runtime device-resident `tkm_runtime_set_mrope_positions` with monotonic decode continuation past `m_len`), 4D `[C_out, C_in, kH, kW]` `.safetensors` patch-conv loading (`TKM_ST_PERMUTE_CONV_OIHW`), and cross-chunk device vision scattering (`tkm_runtime_prefill_multimodal[_sample]`).
  * Standalone pure-C companion image codec (`include/tkm_image.h`, `src/tkm_image.c`—strictly outside `libtkm` core): native decoders for **PNG** (RFC 1950/1951 Uncompressed/Fixed/Dynamic DEFLATE + all 5 scanline filters), **Baseline JPEG** (`SOF0` 1-ch/3-ch YCbCr `4:4:4`/`4:2:2`/`4:2:0` + byte unstuffing + IDCT), **BMP** (24/32-bit), **PPM/PGM**, Base64/`data:image/...` Data URIs, bilinear RGB resize, and SmolVLM crop splitting, paired with `TKM_CHAT_IDEFICS3` auto-detection in `tkm_tokenizer`.
* **Pure-C Multimodal VLM CLI & OpenAI Vision HTTP/SSE Server (`examples/hf_vlm_chat.c`, `examples/tkm_serve.c`)**:
  * `hf_vlm_chat` ignites dual ViT+Connector and LLM `TkmRuntime`s directly from `<hf_dir>` (e.g., `SmolVLM-256M-Instruct` in `FP16` or `W4A16`, single global crop or `--split` tiling, with `--json`/`--json-schema`/`--ebnf` constraints), hitting **`51.0 ms` ViT+Proj**, **`5,914.5 tok/s` prefill**, and **`463.5 tok/s` W4A16 decode** on an `RTX 3060 Laptop GPU`.
  * `tkm_serve` natively accepts OpenAI Vision `content: [{"type":"image_url","image_url":{"url":...}}, {"type":"text","text":...}]` payloads (Data URIs and local paths), preserves Prefix KV-Cache across follow-up turns on the same image (`cached_tokens` hit covering vision tokens), and automatically invalidates stale KV prefixes via FNV-1a image pixel hashing when the visual input changes.

### v7.2.0 highlights

Tokamak 7.2.0 turns Tokamak into a **Zero-Dependency Local Serving & Structured Generation Runtime**, combining custom Tensor Core `W4A16` WMMA kernels, dual-mode speculative decoding, standalone constrained JSON Schema / EBNF decoding, and a pure-C OpenAI-compatible HTTP/SSE server:

* **Shared-Tile Tensor Core `W4A16` WMMA GEMM (`k_w4a16_wmma_gemm_fwd_h`, `src/tkm_gpu.cu`)**:
  * Replaces `k_w4a16_dequant_to_f16` + full-tile cuBLAS scratch materialization in the prefill/speculative-verify regime (`5 <= rows <= 256`) with a custom `BM=32, BN=64, BK=16` `nvcuda::wmma` kernel (`#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700`) using a unified `5,120 B` shared-memory tile and bank-conflict-free `col_major` `W` staging, reaching **`2,382.6 tok/s`** prefill on `Qwen3-0.6B` and **`1,328.3 tok/s`** prefill on multi-shard `Qwen3-1.7B` (`RTX 3060 Laptop GPU`, `sm_86`).
* **Dual-Mode Speculative Decoding & KV-Cache Rollback (`tkm_runtime_verify_speculative_tokens`, `tkm_speculative_ngram_propose`)**:
  * Adds `tkm_runtime_set_kv_cache_pos` (`O(1)` device prefix/rollback pointer update) and single-pass `M = num_draft + 1` verification (`k_speculative_verify_f16` supporting both deterministic greedy and Leviathan et al. stochastic rejection sampling + bonus token).
  * Supports both **Dual-Model Draft-Target** (`--draft-model`, `--draft-quant`, `--spec-k`) and training-free **N-gram Prompt Lookup** (`--spec-ngram [N]`) in `hf_llm_chat` and `tkm_serve`.
* **Standalone Pure-C Constrained Grammar & JSON Schema Engine (`include/tkm_grammar.h`, `src/tkm_grammar.c`)**:
  * Kept strictly outside `libtkm` core alongside `tkm_tokenizer`: includes a recursive JSON Schema-to-EBNF compiler (`object`, `properties`, `required`, `additionalProperties`, `array`, `minItems`/`maxItems`, `string`, `integer`, `number`, `boolean`, `null`, `enum`, `const`, `anyOf`/`oneOf`, `$defs`/`$ref`), pushdown EBNF automaton with 16-slot state-hash LRU bitmask cache, padded-vocabulary safety (e.g., Qwen3 `151669 -> 151936`), and in-kernel GPU logit masking (`tkm_runtime_set_vocab_bitmask`).
* **Zero-Dependency Pure-C OpenAI Server (`examples/tkm_serve.c`)**:
  * Single-binary HTTP/1.1 + SSE server (`WinSock2` on Windows, POSIX sockets + `pthreads` on Linux) with a 32-slot client queue + dedicated GPU worker thread serving `GET /health`, `GET /v1/models`, and `POST /v1/chat/completions` (streaming SSE `chat.completion.chunk` + `[DONE]`, `response_format` `json_object`/`json_schema`/`ebnf`, automatic Prefix KV-Cache reuse via `cached_tokens`, and per-request Hot LoRA swapping via `tkm_runtime_set_lora_scale`).

### v7.1.0 highlights

Tokamak 7.1.0 adds **Multi-Shard Checkpoints, Quantized Embeddings & KV-Caches, Chunked LM-Head Loss, and `Qwen3` / `Gemma-2` / `Phi-3` Architecture Support**—fitting 28-layer `152K`-vocab Transformers cleanly into `< 600 MiB` VRAM delta on consumer 6 GB GPUs:

* **Multi-Shard `.safetensors` & HuggingFace Architecture Flags (`src/tkm_safetensors.c`)**:
  * `tkm_load_safetensors` accepts either a single `.safetensors` path or a HuggingFace checkpoint directory (reading single-file `model.safetensors` or sequential shards from `model.safetensors.index.json` via OS `mmap`, keeping peak host RAM to one shard at a time).
  * Adds `[row0:row1]` 2D projection slicing (for packed `qkv_proj` / `gate_up_proj` in `Phi-3`), `TKM_ST_ADD_ONE` (for `Gemma-2` `(1 + w)` RMSNorm weights), and `TKM_ST_TILE_HEADS` (with split-half permutation for `GQA` QK-Norm weights).
* **Full-Matrix Quantized `KV-Cache` (`TKM_KV_INT8`, `TKM_KV_INT4`)**:
  * Adds `kv_quant: fp16|int8|int4` in `.tkm` DSLs and `tkm_runtime_enable_kv_cache_ex(rt, max_seq_len, kv_quant)` in C: per-token symmetric `INT8` and outlier-protected group-32 asymmetric `INT4` (preserving the top-2 largest-magnitude RoPE `half2` pairs per 32-channel `K` group in exact `FP16` alongside `INT4` `V`, achieving `2.61x` KV-Cache compression without attention-logit collapse on outlier `QKNorm` models).
* **Quantized `Embedding` & Vocab-Tiled Weight-Tied `FC` (`W8A16` / `W4A16`)**:
  * `Embedding(vocab, dim, quant=w8a16|w4a16, group=128)` and tied `FC(vocab, tie=emb, bias=false)` now store 8-bit (`W8A16`) or 4-bit (`W4A16`) quantized weights on-device and dequantize in `16384`-column vocabulary tiles (`TKM_DEQUANT_N_TILE = 16384`) during tied `FC` forward and backward passes, eliminating multi-hundred-megabyte full-vocab FP16 scratch buffers.
* **Transparent Fused Chunked `LM-Head + SoftmaxCE`**:
  * Automatically slices terminal `FC -> SoftmaxCE/SoftmaxFocal/SoftmaxMSE` sequences along rows (`chunk=64` default when `vocab * batch * seq` is large, or explicit `SoftmaxCE(chunk=N)`), capping logits and logit-gradient arena allocations to `chunk_rows * vocab * 2B` while preserving exact cross-entropy loss (`log_py = (z_y - mx) - log(sum)`), gradient scaling, and `dX` / `dW` / LoRA `dA`/`dB` accumulation across chunks.
* **`Qwen3` / `Gemma-2` / `Phi-3` Primitives & Runner Support (`examples/hf_llm_chat.c`, `examples/qlora_finetune.c`)**:
  * Extends `QKNorm` + 3-way fused `QKV-Prep` to `head_dim = 128` via a 2-warp shared-memory reduction while honoring arbitrary norm `eps`, adds `softcap=` and `sliding_window=`/`window=` to `GQA`, adds `--emb-quant`, `--kv-quant`, and `Qwen3` `--no-think` / `/think` / `/nothink` controls, and fixes `QKNorm` / `RoPE` `head_dim` inference when `head_dim != hidden / heads`.

### v7.0.0 highlights

Tokamak 7.0.0 brings **Group-Wise `W4A16` 4-Bit Quantized Inference & DSL-Native `LoRA / QLoRA` Fine-Tuning** with zero Python dependencies:

* **Group-Wise `W4A16` Quantized Linear Engine**:
  * Add `quant: w4a16(group=128)` globally in `.tkm` DSLs or per-node `quant=w4a16, group=...` inline, automatically quantizing transformer trunk `FC` layers (skipping weight-tied and terminal head projections unless explicitly overridden).
  * Dual execution paths: warp-cooperative fused `k_w4a16_gemv_fwd_h` inside the static `Seq = 1` `decode_exec` CUDA Graph for memory-bandwidth-bound token generation (`rows <= 4`), and `k_w4a16_dequant_to_f16` + Tensor Core `cuBLAS` GEMM for prefill and backward `dX` (`rows > 4`).
* **Native, AutoAWQ, AutoGPTQ & On-the-Fly INT4 Checkpoints (`src/tkm_safetensors.c`)**:
  * `tkm_load_safetensors` natively imports **AutoAWQ** (`I32` un-shuffle `{0,2,4,6,1,3,5,7}`), **AutoGPTQ** (`I32` `qzeros + 1` + `g_idx` row permutation), **Native Tokamak `W4A16`** (`.qweight`/`.scales`/`.qzeros`), and quantizes standard `F16`/`BF16`/`F32` HuggingFace checkpoints on the fly during load (`--quant w4a16 --group-size 128`).
* **DSL-Native `LoRA / QLoRA` & HuggingFace PEFT Adapter Interop**:
  * Add `lora: r=16, alpha=32` (or per-node `lora_r=...`, `lora_alpha=...`) to attach fused 2-way (`FC_Twin2x`) and 3-way (`FC_QKV3x`) low-rank adapters while automatically engaging `freeze_base = 1` (zero gradients and zero AdamW optimizer states for frozen 4-bit base weights, norms, and embeddings; query exact trainable bytes via `tkm_runtime_trainable_bytes`).
  * Export and reload standard HuggingFace PEFT `adapter_model.safetensors` + `adapter_config.json` via `tkm_save_lora_safetensors` / `tkm_load_lora_safetensors` (`examples/qlora_finetune.c`, `models/tiny_qlora_lm.tkm`, and `--lora <dir>` in `examples/hf_llm_chat.c`).

### v6.1.0 highlights

Tokamak 6.1.0 delivers an **End-to-End Zero-Python Pure-C LLM Suite**, keeping `libtkm` strictly focused as a pure tensor & CUDA Graph JIT compiler while adding in-graph GPU sampling, an optional standalone ByteLevel BPE tokenizer module, a generic HuggingFace `.safetensors` chat runner, and a Tiny-Llama pre-training & live generation showcase:

* **In-Graph Zero-Logits-Copy GPU Sampling (`TkmSampleCfg` in `include/tkm.h`)**:
  * Captures a fused device-side sampling kernel (`k_sample_logits_f32`) directly at the tail of the static `Seq = 1` `decode_exec` CUDA Graph (`tkm_runtime_set_sample_cfg`, `tkm_runtime_prefill_sample_tokens`, `tkm_runtime_decode_sample_token`), transferring only **4 bytes (`int32_t`)** D2H per token instead of `vocab_size * 4` bytes (~600 KB on 152K-vocab models).
  * Supports deterministic greedy `argmax`, `temperature`, exact IEEE-754 order-preserving binary-search `top_k` & `top_p` nucleus filtering across arbitrary vocabulary sizes, and non-mutating `repetition_penalty` (preserving exact raw logits for `tkm_runtime_decode_step_token`), with runtime-updatable device-resident `TkmSampleCfg` requiring zero CUDA Graph rebuilds.
* **Standalone Zero-Dependency Pure-C ByteLevel BPE Tokenizer (`include/tkm_tokenizer.h`, `src/tkm_tokenizer.c`)**:
  * Optional companion module (not linked into `libtkm.so` / `tkm.dll`) that directly parses HuggingFace `tokenizer.json` (`vocab`, string & array `merges`, `added_tokens`, and `pre_tokenizer` traits), supports lossless UTF-8 / CJK ByteLevel BPE, stateful token-by-token UTF-8 streaming decode (`TkmUtf8Stream`), and ChatML / Llama-3 prompt formatting.
* **Generic HuggingFace Pure-C Chat & Benchmark Runner (`examples/hf_llm_chat.c`)**:
  * Reads `<model-dir>/{config.json, tokenizer.json, model.safetensors}`, inspects the `.safetensors` header to ground-truth QKV/O/MLP biases and tied embeddings, synthesizes the exact `.tkm` DSL (`--emit-tkm`), and runs streaming multi-turn chat (`/reset`, `/quit`) or single-shot `--prompt` benchmarks.
  * Verified live on an **RTX 3060 Laptop GPU (6 GB VRAM)**: **SmolLM2-135M-Instruct** (`6.07 MB` arena, `6,717.8 tok/s` prefill, **`279.1 tok/s` decode**) and **Qwen2.5-0.5B-Instruct** in Traditional Chinese (`20.81 MB` arena, `2,318.5 tok/s` prefill, **`121.5 tok/s` decode**).
* **End-to-End Pure-C Tiny-Llama Trainer & Generator (`examples/tiny_llm_train.c`, `models/tiny_llama_lm.tkm`)**:
  * Pre-trains a 4-layer Tiny-Llama in Byte-level (`vocab=256`) or HuggingFace BPE (`--tokenizer`) mode on any `.txt` file (with an embedded fallback corpus), exports/resumes `.safetensors` checkpoints (`--save` / `--resume`), and switches directly into stateful KV-Cache + in-graph GPU sampling for live text generation, plus expanded `30–32+` layer graph capacities (`TKM_MAX_NODES=2048`, `TKM_MAX_GROUPS=512`, `TKM_MAX_TENSORS=1024`).

### v6.0.0 highlights

Tokamak 6.0.0 upgrades Tokamak into a self-contained **In-Graph LLM Training, Stateful Autoregressive `KV-Cache` Inference, and Zero-Dependency `.safetensors` Engine**, expanding the operator registry to 66 verified operators:

* **In-Graph LLM Training Engine (`AdamW` + Dynamic Loss Scaler + `Embedding` + Zero-Copy Weight Tying)**:
  * Adds `optimizer: adamw(beta1, beta2, eps, wd, grad_clip, loss_scale=dynamic)` alongside Nesterov `sgd`, executing FP64 global L2 gradient-norm reduction, Inf/NaN overflow detection & scale backoff, global norm clipping, and bias-corrected decoupled `AdamW` entirely inside a single captured `cudaGraphExec_t` with zero host synchronizations per step.
  * Adds `input: tokens 1xSeq`, `Embedding(vocab, c)`, biasless `FC(c, bias=false)`, zero-copy weight-tied output heads `FC(vocab, tie=emb, bias=false)`, and warp-cooperative arbitrary-vocabulary (`> 256` classes) `int32_t` `SoftmaxCE`/`SoftmaxFocal`/`SoftmaxMSE` losses with `ignore_index < 0` padding masks (`tkm_runtime_step_tokens`, `tkm_runtime_step_i32`, `tkm_runtime_eval_tokens`, `tkm_runtime_forward_tokens`).
* **Stateful `KV-Cache` Autoregressive Inference Engine**:
  * Adds `tkm_runtime_enable_kv_cache`, `tkm_runtime_reset_kv_cache`, `tkm_runtime_prefill` / `tkm_runtime_prefill_tokens` (supporting arbitrary multi-chunk prompt lengths and multi-turn chat offsets), and `tkm_runtime_decode_step` / `tkm_runtime_decode_step_token` backed by a dedicated `Seq = 1` NVRTC module and static `cudaGraphExec_t` reading device-resident `*d_kv_pos` (`KARG_POS_OFFSET`) with zero host graph updates per generated token.
* **Two-Phase Liveness Arena Reuse & Parameterized Formula-Only Research Ops**:
  * `tkm_plan_memory_ex(g, training_enabled)` performs compile-time best-fit 256-byte-aligned `[live_birth, live_death]` interval coloring on `d_arena` (saving > 55% inference activation VRAM on multi-layer Transformers) while keeping `d_grad_arena` (`grad_offset`) strictly disjoint for `+=` accumulation.
  * Extends `OP_USER_FLUID` (`TkmOpSpec`) with `bwd_w_expr` so learnable per-channel `RES_PARAM_WEIGHT` operators (showcased by `SwishW`) can be authored in pure math formulas (`x`, `w`, `fval`) without writing CUDA C++.
* **Zero-Dependency Pure-C `.safetensors` Loader & Exporter (`src/tkm_safetensors.c`)**:
  * Uses native OS memory mapping (`CreateFileMappingA`/`MapViewOfFile` on Windows, `mmap` on POSIX), strict JSON bounds validation, `F32`/`F16`/`BF16` decoding, automatic packing/unpacking of fused `FC_Twin2x` and `FC_QKV3x` + `QKV-Prep` tensors, and `TkmSafetensorMapEntry` flags (`TKM_ST_TRANSPOSE_2D`, `TKM_ST_PERMUTE_ROPE_SPLIT_HALF`) for HuggingFace weight import (`--load-st` / `--save-st`).

### v5.0.0 highlights

Tokamak 5.0.0 is a major release that completes mathematical and engine parity
across all 64 operators, compiler fusion paths, and CUDA Graph executions, backed
by a new decoupled two-tier verification suite (`tkm_audit`):

* **Exact 2-Pass Tensor Core GQA FlashAttention-2 Backward & Unfused GQA**:
  Replaces the incomplete single-pass backward stub with a two-pass WMMA
  `16x16x16` pipeline (`k_gqa_flash_attn_tc_bwd_dq` + cross-group reduced
  `k_gqa_flash_attn_tc_bwd_dkv`) with bank-conflict-free `SMEM_PAD_16` strides,
  plus native support for unfused 3-input `GQA`, standalone `Mul`, `RoPE`, and
  `QKNorm`.
* **Breaking Mathematical & ABI Fixes**:
  * Corrects `RoPE` frequency exponents to standard $\theta^{-2i/d}$ (including
    LLaMA-3 wavelength interpolation thresholds).
  * Extends `PlasmaGroup` normalizations (`LN`, `BN`, `RMSNorm`, `L2Norm`) to
    arbitrary channel widths ($C > 64$ CTA shared-memory reduction and $C > 512$
    register chunking) with two-pass centered variance $\mathbb{E}[(x-\mu)^2]$
    and isolated per-head `QKNorm` `save_istd` storage.
  * Unifies `Conv` direct and general `(k, s, p)` weight layouts on `[K, C_out]`
    with full input-gradient (`din`) propagation, honors `fval` initialization on
    `LayerScale` and `xATLU`, hardens `Softplus` and `SoftmaxFocal` against
    overflow/saturation, fixes Register Micro-Replay across `Add`/`Mul`/`Drop`
    and SSA launch ordering, and isolates `d_sgd` per `TkmRuntime` instance.
  * Exposes `tkm_optimize_and_bind_ex` in `include/tkm.h` (updating public
    `TkmNode` IR layout) and enforces fail-fast compile-time guards on invalid
    `Conv` shapes and mid-network coordinate augmentations.
* **Decoupled Two-Tier Audit Suite (`tkm_audit`) & Sanitizer Cleanliness**:
  Separates zero-calculus `.cu`/NVRTC/Arena/CUDA Graph node-binding audits
  (Layer 1) from a 4th-order Richardson self-verified CPU `double` reference,
  algebraic invariants, and extreme numerical stress tests (Layer 2), passing
  CUDA `compute-sanitizer` (`memcheck`, `initcheck`, `synccheck`, `racecheck`)
  with zero errors.

### v4.2.0 highlights

Tokamak 4.2.0 refines direct, `1x1` GEMM, WMMA, and general `im2col` convolution
backends with automatic alignment-aware dispatch.

### v4.1.0 highlights

Tokamak 4.1.0 adds a dataset-backed epoch API with automatic VRAM-resident
FP16 batches and a pinned ping-pong CUDA Graph fallback. Dataset epochs keep
batch preparation, forward, backward, SGD, and loss accumulation on the GPU
graph path, with one loss readback per epoch. Sub-warp Plasma backward groups
also use grid-stride replay with a capped backward grid to reduce L2 atomic
contention.

### v4.0.1 highlights

Tokamak 4.0.1 improves the CIFAR-10 example with unbiased PCG32
Fisher-Yates epoch shuffling and tuned Nesterov SGD learning-rate warmup and
cosine decay. It also preserves full `32x32` stage-1 resolution in
`resnet_cifar10.tkm`, cleans NVRTC unused-variable codegen warnings, and
documents `AvgPool` as a `half2`-kernel operator requiring even channels.

### v4.0.0 highlights

Tokamak 4.0.0 is a breaking release that extends the fused zero-shared-memory
coordinate augmentation pipeline from grayscale MNIST inputs to RGB natural
images. It adds reflective borders, ordered RGB register augmentations, a
CIFAR-10 ResNet example, and exact `AvgPool` runtime dispatch. Existing model
DSLs remain source-compatible except where the new even-channel pooling and
three-channel color-augmentation constraints apply.

### v3.0.0 highlights

Tokamak 3.0.0 adds an explicit inference runtime alongside the existing training
runtime. The `run` command now selects a mode automatically based on whether
the graph contains a loss sink, while `--train`, `--inference`, and the `--infer`
alias let callers override that choice. Inference runs use the tensor-output
path without allocating training/backward state; embedding applications can use
`tkm_runtime_ignite_inference` for the same lower-level behavior. See
[docs/C_API.md](docs/C_API.md) for the runtime lifecycle and ABI details.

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
* **Hardware Tensor Core (WMMA 16x16x16) GQA FlashAttention-2**: Hardware `mma_sync` acceleration for both Forward and Backward attention matrices with bank-conflict-free shared memory.
* **Multi-Scheme PRNG Engine**: Built-in support for `pcg32`, `philox4x32_7`, `wang_xorshift32`, and `xorshift32`—selectable globally or per-operator.
* **Math-Defined Custom Kernels (`src/tkm_registry.c`)**: Add supported pointwise research operators with scalar forward and derivative formulas; the engine emits the CUDA kernel, so no CUDA code or new enum is required. Reductions, standalone Softmax, and loss sinks remain runtime-specialized.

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
│   ├── mnist_idx.c         # External C ABI caller using raw MNIST IDX files
│   ├── cifar10_bin.c       # External C ABI caller for CIFAR-10 binary batches
│   ├── hf_llm_chat.c       # Generic zero-Python HF/GGUF runner (+ Speculative, Grammar, MoE)
│   ├── hf_vlm_chat.c       # Zero-Python Multimodal VLM runner (HF & mmproj.gguf + PNG/JPEG)
│   ├── hf_whisper_asr.c    # Zero-Python OpenAI Whisper Speech-to-Text runner (WAV -> Text)
│   ├── tkm_serve.c         # Pure-C OpenAI Server (Continuous Batching, Paged KV, Vision, Whisper)
│   ├── tiny_llm_train.c    # Pure-C Tiny-Llama AdamW pre-training, resume & generation
│   ├── qlora_finetune.c    # Pure-C QLoRA fine-tuner (standalone + HF PEFT exporter)
│   └── align_finetune.c    # Zero-extra-VRAM Single-Base SFT / DPO / SimPO / Online GRPO aligner
├── docs/
│   ├── ARCHITECTURE.md     # Compiler passes, Paged KV, MoE, Whisper, SSM & Two-Tier Audit
│   ├── C_API.md            # Host-side C ABI, Paged KV, Alignment, Multimodal & Checkpoints
│   ├── CONTRIBUTING_OP.md  # Formula-only & learnable w operator authoring guide
│   ├── SPEC_DSL.md         # Complete .tkm language & 72-operator specification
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
│   ├── tkm_v11_kernels.cuh # Paged KV-Cache, Grouped/Offloaded MoE, Conv1D, CrossGQA & GDN Kernels
│   ├── tkm_gpu.cu          # WMMA W4A16, FlashAttention-2, Paged KV, MoE, VLM, SSM & Graph Engine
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
│   └── llama3_style.tkm    # LLaMA 3 8B-shaped decoder graph
├── build.bat               # Windows MSVC Build Script (CLI, DLL, static lib, examples, audit)
├── Makefile                # Linux GCC/NVCC Build Script (tkm, libtkm.so, libtkm.a, tkm_audit)
└── README.MD
```

---

## ⚡ Building & Running

### Windows (MSVC + CUDA 11.6 ~ 13.x)
Open `x64 Native Tools Command Prompt for VS` and run:
```cmd
build.bat
```
This builds **`tkm.exe`** (CLI executable with an optional embedded icon), **`tkm.dll` / `tkm.lib`** (shared library and import library), **`tkm_static.lib`** (static SDK library), C ABI examples (`mnist_idx`, `cifar10_bin`, `hf_llm_chat`, `hf_vlm_chat`, `hf_whisper_asr`, `tkm_serve`, `tiny_llm_train`, `qlora_finetune`, `align_finetune`, dynamic and static), and **`tkm_audit.exe`** (the decoupled two-tier verification suite).

### Linux (GCC + CUDA 11.6 ~ 13.x)
```bash
make -j
```
This builds `tkm`, `libtkm.so`, `libtkm.a`, and `tkm_audit`. Build the dynamic and static C ABI callers with `make mnist_idx mnist_idx_static cifar10_bin cifar10_bin_static hf_llm_chat hf_llm_chat_static hf_vlm_chat hf_vlm_chat_static hf_whisper_asr hf_whisper_asr_static tkm_serve tkm_serve_static tiny_llm_train tiny_llm_train_static qlora_finetune qlora_finetune_static align_finetune align_finetune_static`.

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
Runs built-in benchmark suite across 4 major architectures (ResNet, ConvNeXt, SIREN, LLaMA):
```bash
tkm.exe bench
```
```text
=========================================================================================
 Architecture                       | Batch | FusedK | Arena MB (Saved) | ms/step | Samples/s
------------------------------------+-------+--------+------------------+---------+----------
 ResNet-CNN + 7-Op Aug + SwiGLU     |   512 |     12 |  94.94 MB (48.3%) |   6.024 |   84995.5
 ConvNeXt-Vision + DyT + xATLU      |   256 |     12 |  95.83 MB (62.5%) |   6.896 |   37120.8
 SIREN-PINN Periodic Field Net      |  1024 |     14 |  12.31 MB (72.2%) |   0.992 | 1032665.8
 Exotic-LLaMA (4L GQA+QKNorm+RoPE)  |    32 |     50 | 520.47 MB (30.8%) |  38.136 |     839.1
=========================================================================================
```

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
    "exp(min(x, 0.0)) / (1.0 + exp(-abs(x)))"  // Derivative with respect to x
}
```
Expressions support `x`, `w` (when `RES_PARAM_WEIGHT` is set alongside `bwd_w_expr`), `fval`, `pi`, arithmetic, parentheses, and the functions `exp`, `log`/`ln`, `sqrt`, `sin`, `cos`, `tanh`, `abs`, `max`, `min`, and `pow`. The derivative expressions are multiplied by the incoming gradient automatically (`SwishW` demonstrates a formula-only learnable per-channel activation). Cross-channel reductions and spatial/attention kernels still use dedicated runtime support. See [docs/CONTRIBUTING_OP.md](docs/CONTRIBUTING_OP.md) for the full authoring contract.

Research-derived example: `Snake(1.7)` is registered as a formula-only pointwise operator, so it uses generated CUDA code and remains eligible for fluid fusion. Its formula is $x+\sin^2(\alpha x)/\alpha$; `alpha` must be positive. The implementation credits [BigVGAN (Lee et al., 2023)](https://arxiv.org/abs/2206.04658).
