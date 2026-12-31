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
     ▼  Pass 4: Two-Phase Liveness Arena & Disjoint Grad-Arena Planner
[Interval-Colored d_arena + Disjoint d_grad_arena + 0-Byte Register Internals]
     │
     ▼  Pass 5: Bi-Directional NVRTC CUDA C++ Codegen
[In-Memory PTX String with Multi-Tier Sub-Warp / CTA / Chunked Kernels]
     │
     ▼  Pass 6: GPU Ignite, In-Graph AdamW/Scaler & Static KV-Cache Graph Capture
[Training & Seq=1 Autoregressive Decode cudaGraphExec_t Locked in VRAM]
```

---

## 2. Two-Pass Peephole Optimizer

### 2.1 Horizontal Fusion (Sibling Merge)
The fuser can combine projections that share an input when each projection and its branch operations have a single live consumer. It preserves shared intermediates. For example, a scale feeding two branches cannot be folded into a second scale on just one branch.

The twin epilogue replays pointwise operations. QKNorm requires a separate per-head reduction.

QKV preparation uses one bias setting for all three branches. Each FC must have exactly one leading Bias when its bias is enabled and none when disabled. An explicit Bias after a biasless FC prevents the QKV merge, preserving the parameter and its gradient even if all three branches specify it. A standalone FC epilogue may still implement that Bias.

After the optional bias, Q and K may apply QKNorm and RoPE in that order. Fused QKNorm needs matching epsilon values and a head width of 64 or 128. Other widths, different epsilon values and additional branch activations use separate operations. The same fallback applies if only one branch normalizes or rotates, or if the RoPE configurations differ.

Examples of supported merges:

* **2-Way SwiGLU Merge**:
  `{ gate: FC(1024) -> SiLU, up: FC(1024) } -> Mul`  
  $\implies$ Single `FC_Twin2x(2048)` GEMM. The NVRTC kernel loads the left and right halves from the single buffer into registers (`vl`, `vr`), applies asymmetric branch activations in-register, and executes `vl * vr` without intermediate VRAM traffic.
* **3-Way GQA QKV Merge**:
  `{ q: FC(512) -> QKNorm -> RoPE, k: FC(128) -> QKNorm -> RoPE, v: FC(128) } -> GQA`  
  $\implies$ Single `FC_QKV3x(768)` GEMM. The subsequent `QKV-Prep` NVRTC kernel performs in-place Bias addition, per-head sub-warp QK-RMSNorm (storing independent per-head `save_istd[row * num_qk_heads + head]`), and 2D RoPE rotation ($\theta^{-2i/d}$ with optional LLaMA-3 wavelength scaling) in a single pass. Unfused 3-input `GQA`, standalone `Mul`, `RoPE`, and `QKNorm` are also supported directly when horizontal fusion is disabled or bypassed.

### 2.2 Vertical Plasma Confinement & Topological Launch
Kernel reuse distinguishes linear and 2D RoPE even when tensor dimensions match. An activation followed by standalone QKNorm ends its group before the normalization.

For standalone QKNorm, generic backward kernels for even non-power-of-two head widths from 18 to 62 can reuse the saved normalized values and incoming gradients when accumulating the scale gradient. With 1, 2, 4 or 8 heads each group of threads handles one head across 16-row tiles. Multiple heads of width 18–30 use two 16-lane groups per warp. The other eligible shapes use a whole warp per group. When several groups contribute to a scale gradient, the block combines their partials before issuing FP32 atomic additions. Inactive groups contribute zero. For four or eight heads wider than 32 elements, a single 16-row tile keeps the separate scan for the scale gradient. Other head counts outside 1, 2, 4 and 8 also keep the separate scan. Fused QKV and power-of-two specializations are unchanged.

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

## 4. Two-Phase Liveness Arena Planner & Per-Runtime Isolation

Tokamak plans activation and gradient memory statically at compile time via `tkm_plan_memory_ex(g, training_enabled)`:
* **Zero-Byte Register Confinement**: Every node internal to a `PlasmaGroup` (`i != out_node_id`) is marked `Register-Only` (`out_buf_id = -1`, `out_bytes = 0`), consuming **0 bytes** of VRAM.
* **Best-Fit Liveness Interval Coloring (`d_arena`)**: Materialized forward activations are tracked across a two-phase timeline `[live_birth, live_death]` (`0 .. N-1` forward, `N .. 2N-1` backward consumers such as GEMM inputs, GQA inputs, and `branch_in` micro-replay). Dead buffers are recycled into 256-byte-aligned holes, saving over 55% of inference activation VRAM on multi-layer Transformers while preserving every activation still needed by backward passes in training mode.
  The planner tries offset zero and each distinct end offset in first-seen
  order. A reused address contributes only one candidate. Every tensor at
  that address keeps its own lifetime for conflict and gap checks. L1.0
  checks placement across inference, training and a return to inference
  on a graph with a skip connection and mixed slice sizes.
* **Strictly Disjoint `d_grad_arena` (`grad_offset`)**: Because backward kernels zero `d_grad_arena` once at step start and accumulate via `+=`, `grad_offset` remains strictly disjoint across all materialized nodes (`grad_arena_bytes == 0` in inference mode).
* **Runtime NVRTC target selection**: The compiler queries the loaded NVRTC library and picks the highest supported generic target at or below the device capability, starting at SM75 for FP16 and SM80 for BF16. It tries a native CUBIN for an exact match. A lower target uses PTX so the driver can JIT for the device. With no eligible target compilation fails. The driver must support the PTX version emitted by the toolkit. The cache key includes the selected target and device, and new entries are stored only after a successful module load.
* **Per-Runtime Device State**: Optimizer tensor descriptors (`d_sgd`), dynamic loss-scaler state (`d_opt_state`), KV-Cache buffers (`d_k_cache`, `d_v_cache`, `d_kv_pos`), cuBLAS workspaces, streams, and captured `cudaGraphExec_t` instances are owned exclusively by each `TkmRuntime`.

---

## 5. Multi-Tier Reductions & 2-Pass Tensor Core FlashAttention-2

### 5.1 Arbitrary-Width Deadlock-Free Normalization Hierarchy
* **Sub-Warp Multi-Row Packing ($C_2 \le 32$, i.e., $C \le 64$)**: A 256-thread block packs $256 / C_2$ rows simultaneously using `subwarp_reduce_sum` (`__shfl_xor_sync`).
* **Single-Row CTA Shared-Memory Reduction ($32 < C_2 \le 256$, i.e., $64 < C \le 512$)**: One 256-thread CTA reduces a row across warps via `block_reduce_sum_256`.
* **Register-Chunked Wide-Channel CTA ($C_2 > 256$, i.e., $C > 512$)**: Each thread holds $K_{\text{vec}} = \lceil C_2 / 256 \rceil$ `float2` pairs in registers, accumulating local sums before a single CTA-wide reduction.
* **Two-Pass Centered Variance**: `LN` and `BN` evaluate $\mu = \mathbb{E}[x]$ first and then $\sigma^2 = \mathbb{E}[(x - \mu)^2]$, preventing catastrophic cancellation on large-offset activations.

### 5.2 2-Pass Tensor Core GQA FlashAttention-2 (`mma.sync` 64×64 & WMMA)
* **Generated attention windows** restrict forward and dQ to the 16-key tiles that can contribute to each 32-row query block. dKV uses the inverse query range. All three keep per-element masks. The generator leaves loop bounds unchanged when there is no window, the sequence fits in one block or the window exceeds half the sequence. For sequences shorter than 128, cropping also requires a radius of at most 16 (window at most 17), so the second query block can omit at least one key tile. L1.43 checks the generated fallback and compares both paths to FP64 gradients.
* **Generated attention kernels** use one warp pair to compute scores for 32 rows. Additional pairs own disjoint 16-column output or gradient tiles within the same block. The generator and driver share the pair counts in `src/tkm_jit_attention.h`. The first pair alone updates hook gradients. For training, each Runtime reserves one FP32 row buffer sized for the largest attention hook. dQ writes it, then dKV reads it on the same stream. CUDA Graph replay keeps the allocation alive. SM80 and later use aligned matrix loads. Earlier supported devices retain scalar loads. L1.50 checks gradients and replay, and L1.25 compiles both windowed and unwindowed hooks.
* **Saved CUDA source** generated by earlier versions has unversioned attention entry points. The Runtime looks for the `_v2` forward entry first. Only a missing symbol selects the previous 64-thread launch and original dKV arguments for that node. The versioned dQ appends the row-buffer argument. A missing backward entry for the selected version is an error.
* **Spatial attention backward** computes the FP32 dot product of the output and upstream gradient once per query row in dQ, then reads it in dKV on the same stream. This path applies to spatial self-attention below 64 channels per head and to BF16 CrossGQA up to 64 channels with at least 256 queries and 256 active keys. For either operation, a width above 32 additionally requires 512 or more queries, or at least two query heads and 128 or more queries. Other shapes retain their previous reductions. FlashAttention and FP16 CrossGQA keep their existing dispatch.
* **Attention scratch space** uses one workspace, shared with generated attention, for the largest eligible training node. It holds one float per batch item, query row and query head. CrossGQA reserves it based on the query shape and checks the actual context length at launch. The same allocation is reused during graph replay.
* **Launch diagnostics** use `cudaPeekAtLastError` on the calling thread after FlashAttention, KV-cache and paged attention launches. This preserves earlier errors and adds no stream synchronization. A reported error can originate in earlier asynchronous work. The MMA64 probe checks the exact kernel for the head size and dtype on the current device. A lower binary version selects the fallback. CUDA query and shared-memory opt-in errors follow the normal fatal error path.
* **MMA64 capability cache** is per runtime, device and dtype. Initialization queries the exact static D64 and D128 specializations used by live nodes. Inference skips the backward probes. The lower-binary fallback and launch error checks stay active. L1.41b checks the cache against the device attributes.
* **Static sliding windows** skip score tiles outside the entire block's reachable rows. Forward and dQ clip the key range, while dKV clips the query range with the causal direction reversed. Tile boundaries stay aligned for cooperative loads. The per-element causal, distance and 2D masks still apply. L1.42 checks the result and gradients against the CPU reference.
* **Forward**: On `sm_80+` with `d ∈ {64, 128}` (`FP16`/`BF16`), dispatches inline PTX `mma.sync.m16n8k16` + `ldmatrix` + 2-stage `cp.async` double-buffered `64×64` tile kernels (`src/tkm_fa2_mma.cuh`, `<= 48 KB` SMEM) with online softmax and per-head log-sum-exp $L = m + \ln \ell$. Falls back seamlessly to `cp.async`-pipelined WMMA `32×16` tiles for `d = 80, 96`, `sm_75`, and programmable Hook JIT FA2.
* **Backward Pass 1 (`k_gqa_flash_attn_mma64_bwd_dq` / `tc_bwd_dq`)**: Query-centric Tensor Core pass computing row-wise $D_i = \sum_d dO_{i,d} O_{i,d}$ and exact $dQ$ with zero atomic operations (`32×HD` `Q`/`dO` tiles on `mma64`, `<= 48.25 KB` SMEM).
* **Backward Pass 2 (`k_gqa_flash_attn_mma64_bwd_dkv` / `tc_bwd_dkv`)**: KV-centric Tensor Core pass iterating over all query heads in each GQA group ($g = Q_H / KV_H$) and reducing exact $dK$ and $dV$ in registers before writing once to global memory.

### 5.3 In-Graph `AdamW`, Dynamic Loss Scaler & Stateful `KV-Cache` Decode Graph
* **Zero-Host-Sync Optimizer & Loss Scaler**: For `optimizer: adamw(..., grad_clip=..., loss_scale=dynamic)`, `k_opt_begin_step`, `k_opt_reduce_grad_norm` (FP64 global squared-norm & Inf/NaN reduction), `k_opt_finalize_scale` (automatic backoff/growth + global L2 clipping), and `k_tkm_multi_tensor_adamw` all execute inside the captured training `cudaGraphExec_t`.
* **Zero-Host-Update `KV-Cache` Decode Graph & In-Graph GPU Sampler (`v6.1.0`)**: `tkm_runtime_enable_kv_cache` compiles a dedicated `Seq = 1` NVRTC module (`decode_mod`) and captures a static `decode_exec` (`cudaGraphExec_t`). `RoPE`, `k_kvcache_write_h`, and `k_gqa_kvcache_attn_fwd_h` read the device-side token position `*d_kv_pos` (`KARG_POS_OFFSET`) directly in VRAM, followed by `k_kvcache_record_and_advance` and `k_sample_logits_f32` (exact IEEE-754 order-preserving `uint32_t` binary-search Top-K / Top-P / Temperature / Repetition-Penalty sampling reading device-resident `TkmSampleCfg`), transferring only 4 bytes (`int32_t`) D2H per token with zero graph updates.
* **Zero-Dependency `.safetensors` I/O (`src/tkm_safetensors.c`) & Standalone ByteLevel BPE (`src/tkm_tokenizer.c`)**: Maps `.safetensors` files directly via OS virtual memory (`MapViewOfFile` / `mmap`), validates all JSON shapes and byte offsets, decodes `F32`/`F16`/`BF16`/`I32`/`U8`, and transparently packs/unpacks horizontally fused `FC_Twin2x` and `FC_QKV3x` + `QKV-Prep` tensors (including selective QKV biases and 1D/2D split-half $\to$ interleaved RoPE permutation). An optional pure-C companion module (`tkm_tokenizer.c`, kept outside `libtkm` core) parses HuggingFace `tokenizer.json` directly for lossless UTF-8 ByteLevel BPE and streaming multi-byte decoding.

### 5.4 Group-Wise `W4A16` Quantized Engine & DSL-Native `LoRA / QLoRA` (`v7.0.0`)
* **Unified Sequential `uint32_t` Packing**: Quantized weights store 8 unsigned 4-bit nibbles per `uint32_t` (`q4` in `[c_in / 8, c_out]`), paired with per-group `half` scales and zero-points (`[c_in / G, c_out]`). Native checkpoints, `AutoAWQ` (`{0,2,4,6,1,3,5,7}` nibble un-shuffle), `AutoGPTQ` (`qzeros + 1` and `g_idx` row permutation), and on-the-fly INT4 quantization all normalize into this single GPU layout at load time.
* **Dual-Path `W4A16` Forward & Backward Execution**:
  * **Decode / Thin-Batch (`rows <= 4`)**: Launches the warp-cooperative fused dequant-GEMV kernel `k_w4a16_gemv_fwd_h`, which reads packed 4-bit nibbles once from VRAM, reconstructs `(q - z) * s` in registers, reduces across warps via `__shfl_xor_sync`, and executes inside the static `Seq = 1` `decode_exec` CUDA Graph.
  * **Prefill & Training (`rows > 4` / Backward)**: Materializes temporary `FP16` weights into a shared transient scratch workspace (`d_w4a16_dequant_ws`) via `k_w4a16_dequant_to_f16` and dispatches Tensor Core `cuBLAS` GEMMs (`exec_fc_or_quant_lora_fwd`, plus backward `dX` propagation).
* **Fusion-Aware `LoRA` & `freeze_base` Optimizer Filtering**: Horizontal `FC_QKV3x` and `FC_Twin2x` rules require matching `quant_type`, `quant_group_size`, `lora_r`, and `lora_alpha`, storing up to 3 independent low-rank `A`/`B` slice pairs (`W_lora_A[3]`, `W_lora_B[3]`) per fused node (`y += (x @ A) @ B * (alpha / r)`). When `lora_r > 0`, `g->freeze_base = 1` skips base weight/norm/embedding gradient and `AdamW` moment allocation, optimizing only FP32-mastered LoRA parameters while supporting HuggingFace PEFT `adapter_model.safetensors` import/export.

### 5.5 Multi-Shard Streaming, Quantized Embeddings & KV-Caches, Chunked Loss & Modern Attention (`v7.1.0`)
* **Sequential Multi-Shard `.safetensors` & Slicing (`src/tkm_safetensors.c`)**: `StShardSet` opens either a single file or every shard listed in `model.safetensors.index.json` via sequential `mmap`, mapping packed projections (`[row0:row1]`), `(1 + w)` norms (`TKM_ST_ADD_ONE`), and head-tiled QK-Norms (`TKM_ST_TILE_HEADS`) directly into streaming `W8A16`/`W4A16`/`FP16` GPU buffers.
* **Vocab-Tiled `Embedding` & Tied `FC` (`W8A16` / `W4A16`)**: `Embedding` lookup uses vectorized `k_embedding_{w8,w4}_fwd_h2`, while tied `FC(..., tie=emb)` dequantizes `[N, K]` weights into `d_w4a16_dequant_ws` in `TKM_DEQUANT_N_TILE = 16384` vocabulary column tiles across forward GEMM and backward `dX` accumulation—avoiding full `V x H` `FP16` scratch allocation on `152K`-vocab models.
* **Full-Matrix Quantized `KV-Cache` (`TKM_KV_INT8` / `TKM_KV_INT4`)**:
  * **`INT8`**: Symmetric per-token/per-head quantization (`int8_t` + `FP16` scale) over `d = 64` and `d = 128`.
  * **`INT4` (Outlier-Protected Mixed Precision)**: Per-32-channel asymmetric `INT4` on `K`/`V` with automatic **Top-2 `FP16` `half2` outlier preservation** on `K` (`d_k_ex_val` + packed 4-bit pair index `d_k_ex_idx`), preventing attention-logit collapse on extreme `QKNorm` / RoPE outlier channels (`2.61x` compression vs `FP16`, `49 B` vs `128 B` per 32 KV dims).
* **Transparent Fused Chunked `LM-Head + SoftmaxCE`**: `tkm_plan_memory_ex` detects large terminal `FC -> Softmax*` pairs (`chunk_rows`), capping logits and `dlogits` arena buffers to `chunk_rows * vocab * 2 B` while looping chunked forward GEMM + exact log-sum-exp CE (`log_py = (z_y - mx) - log(sum)`) + backward `dX`/`dW`/LoRA gradient accumulation (`accumulate_dx = (r0 > 0)`).
* **`Qwen3` & `Gemma-2` Attention/Norm Kernels**: `QKV-Prep` preserves per-op norm `eps` and executes a 2-warp `__shared__ float s_qkn_w[8]` reduction for `head_dim = 128`; `GQA` FlashAttention-2 and all three KV-Cache decode kernels apply `softcap` (`tanh(dot / cap) * cap` with exact `d_dot` derivative `1 - tanh^2(...)` in backward) and causal/bidirectional `sliding_window` masking.

### 5.6 Shared-Tile `W4A16` WMMA, Speculative Verification, `tkm_grammar` & `tkm_serve` (`v7.2.0`)
* **Shared-Tile Tensor Core `W4A16` WMMA GEMM (`k_w4a16_wmma_gemm_fwd_h`)**: For intermediate sequence/batch counts `5 <= rows <= 256` (prefill chunks and speculative verification batches), weights are unpacked on the fly from `uint32_t` nibbles directly into `col_major` shared-memory staging (`smem.ab.w[64][24]`) interleaved with `smem.ab.x[32][24]` and accumulated in `nvcuda::wmma` `16x16x16` `FP16->FP32` fragments (`BM=32, BN=64, BK=16`, 4 warps, `5,120 B` SMEM union reusing output `c[4][16][20]`), eliminating transient `d_w4_dequant_ws` allocation for pure `<=256`-row `W4A16` inference runtimes.
* **Sampling thresholds** in `src/tkm_sampling_helpers.cuh` are shared by dense, paged and speculative decoding. The 256-thread block breaks logit ties by smaller token ID. For 2 ≤ K ≤ 32 with V ≥ 1024 and more than K eligible tokens, each warp maintains a list in registers. The top-p search visits winning IDs in the original per-thread order to preserve floating-point accumulation. For larger K and at least 2,048 vocabulary entries, SM70+ selects an ordered-logit threshold five bits at a time with warp-private histograms. Smaller vocabularies and older architectures keep the ordered binary search. Greedy sampling only needs the maximum. L1.48 compares retained token sets with an independent CPU rank and FP64 probability calculation.
* **Single-Pass Speculative Verification & Vocab Bitmask**: When `kv.spec_verify_active == 1`, `execute_forward_pass` skips single-last-row chunk slicing so the logits head produces all `M = num_draft + 1` rows; `k_speculative_verify_f16` validates drafts sequentially on device (greedy or Leviathan et al. stochastic rejection sampling) with `repetition_penalty` and packed `d_vocab_bitmask` masking before rolling `d_kv_pos` / `cur_pos` atomically to `start_pos + emitted`.
* **Standalone Constrained Grammar & Pure-C OpenAI Server**: `src/tkm_grammar.c` compiles JSON Schemas to deterministic EBNF automata with a 16-slot LRU bitmask cache (handling padded model vocabularies such as `Qwen3` `151669 -> 151936`), while `examples/tkm_serve.c` decouples non-blocking `WinSock2`/POSIX HTTP/SSE socket parsing from a single GPU worker thread over a 32-slot request queue with longest-common-prefix KV-Cache reuse and Hot LoRA switching.

### 5.7 Single-Base Post-Training Alignment & Multimodal `VLM` / Vision Server (`v8.0.0`)
* **Single-Base `DPO` / `SimPO` & Live Online `GRPO` (`k_token_logprob_and_weighted_grad_h`)**:
  * **Reference/Policy Sharing in 1 Base Copy**: `tkm_runtime_step_dpo_tokens` toggles `lora_scale = 0.0f` to evaluate the frozen `W4A16`/`W8A16`/`FP16` base reference log-probabilities (`h_chosen` and `h_rejected`), toggles `lora_scale = 1.0f` for policy log-probs, and dispatches `tkm_runtime_backward_weighted_tokens` with explicit gradient zero/accumulate flags (`accum_param`) so chosen (`+w`) and rejected (`-w`) gradients sum cleanly before a single `AdamW` step (`execute_backward_pass_ex`, plus `OP_CONV` `accum_param` support).
  * **Online `GRPO` Rollouts**: `tkm_runtime_step_grpo_tokens` executes $G \in [1,16]$ live GPU rollouts using device-side KV-Cache sampling (`INT8`/`INT4`/`FP16`), evaluates user-supplied pure-C `TkmRewardFn` rewards, standardizes group advantages, computes per-token `old_lp` / `ref_lp` / `cur_lp`, and applies PPO-clipped + Schulman KL-regularized policy gradients across `ppo_epochs`.
* **Multimodal Vision & `3D M-RoPE` Kernels (`PosEmbed2D`, `PixelShuffle`, `k_scatter_multimodal_embeds_h2`)**:
  * **`PosEmbed2D` & `PixelShuffle`**: `k_pos_embed_2d_{fwd,bwd}_h2` interpolates learned `G x G` patch position tables onto dynamic spatial grids via bilinear or floor-bucketed sampling (`Idefics3` / `SmolVLM`), while `k_pixel_shuffle_{fwd,bwd}_h2` packs `r x r` spatial patches into `C * r^2` channels before the visual connector projection.
  * **Device-Resident `3D M-RoPE`**: `emit_compute_rope_pos` reads pre-allocated `d_mrope_pos` (`KARG_MROPE_POS`) inside both `QKV-Prep` and standalone `RoPE` kernels to rotate temporal, height, and width head lanes (`mrope_t`, `mrope_h`, `mrope_w`), seamlessly continuing with `max(t, h, w) + offset` once decoding passes `mrope_len` without invalidating captured `decode_exec` CUDA Graphs.
  * **Cross-Chunk Vision Scattering & Pure-C Image Codec**: `prefill_multimodal_core` maps `<image>` slots per prefill chunk (`k_scatter_multimodal_embeds_h2`) directly into the `OP_EMBEDDING` output arena slot before Transformer blocks run. Companion module `src/tkm_image.c` (kept outside `libtkm`) provides pure-C RFC-1951 DEFLATE PNG, Baseline `SOF0` JPEG (`4:4:4`/`4:2:2`/`4:2:0`), BMP, PPM/PGM, and Base64 URI decoders driving both `examples/hf_vlm_chat.c` and OpenAI `image_url` requests (with FNV-1a image-hash Prefix KV-Cache invalidation) in `examples/tkm_serve.c`.

### 5.8 Vocabulary Byte-Trie, Multi-Row GEMV, Split-KV Flash-Decoding, Static `spec_exec` Graph & Production Serving (`v9.0.0`)
* **Vocabulary Byte-Trie & Self-Loop Subtree Pruning (`src/tkm_grammar.c`)**:
  * Replaces `O(V)` linear byte-scanning with a shared flat CSR Byte-Trie (`TkmVocabTrie`, grouped with leaves ordered first inside `[sub_off, sub_off + sub_cnt)`), pre-allocated `depth_states`, 64-slot state-hash LRU bitmask cache, and lazy top-frame self-loop propagation (`local_self` skips subtree DFS expansion via $O(1)$ bitset marking whenever a single byte keeps all active top-frame byte-classes on self-loop transitions).
* **Register-Broadcast Multi-Row `W4A16` / `W8A16` GEMV (`k_w{4,8}a16_multirow_gemv_fwd_h`)**:
  * Processes `2 <= rows <= 8` batched vectors (speculative verify batches and small prefill chunks) by streaming each packed `uint32_t` weight block (`W4A16`) or `int8_t` quad (`W8A16`) once across warp lanes while holding up to 8 FP32 row accumulators in registers—eliminating WMMA shared-memory staging and transient dequantization overhead.
* **Static Speculative Verify CUDA Graph (`spec_exec`) & Split-KV Flash-Decoding**:
  * `ensure_spec_verify_graph` lazily captures `kv.spec_exec` at fixed batch shape `M = min(8, chunk_rows)` with device-resident control words (`d_spec_ctrl[0] = dyn_seq_len`, `d_spec_ctrl[1] = num_draft`) and causal history mask (`k_spec_stage_history`) so varying `num_draft <= 7` executes cleanly inside one static CUDA Graph replay without CPU re-capture or stream synchronization.
  * `k_gqa_splitkv_part_{h,q8,q4}` + `k_gqa_splitkv_reduce_h` parallelize KV attention over up to `16` warps/splits along long context lengths (with a zero-scratch 1-split fast exit for `kv_len <= 128`) while preserving exact causal masking, `sliding_window`, `attn_softcap`, and `cudaGraphExec_t` invariance (`d_dyn_clen` bounds).
* **Opaque Prefix KV-Cache Snapshots, Hidden Embeddings & OpenAI Tool Calling (`include/tkm.h`, `examples/tkm_serve.c`)**:
  * `TkmKvSnapshot` exports multi-layer KV slices cleanly across `FP16`/`INT8`/`INT4` formats (`--kv-slots`, default 4 LRU sessions in `tkm_serve`), while `tkm_runtime_embed_tokens` + `k_accum_hidden_rows_f32` deliver OpenAI `POST /v1/embeddings` (`float`/`base64`, `dimensions`, `last`/`mean` pooling) alongside full OpenAI `tools` & `tool_choice` (`none`, `auto`, `required`, forced function) schema-constrained `<tool_call>` streaming and non-streaming JSON emission.

### 5.9 Single-File `.gguf` Engine, Sparse `MoE`, `Qwen2.5-VL` ViT (`2D-RoPE` + `window_2d`) & Multimodal Training (`v10.0.0`)
* **Zero-Dependency Single-File `.gguf` Parser & `0-ULP` Quantized Fast-Path (`src/tkm_gguf.c`)**:
  * Memory-maps GGUF v2/v3 single-file checkpoints (`CreateFileMappingA` / `mmap`) with strict header/offset bounds checks, typed metadata inspection (`tkm_gguf_*`), GGML block decoders (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`), and a **lossless `0-ULP` fast-path** repacking `Q4_0 -> W4A16(group=32)` (`zp=8`) and `Q8_0 -> W8A16(group=32)` directly (preserving `0-ULP` exactness even under NeoX split-half RoPE output-row permutation). Companion `src/tkm_tokenizer.c` adds `tkm_tokenizer_from_arrays` + `tkm_tokenizer_load_gguf` supporting both `"gpt2"` ByteLevel BPE and `"llama"` SentencePiece BPE (`U+2581` space + `<0xHH>` UTF-8 byte fallback + score-ranked merges).
* **DSL-Native Sparse Mixture-of-Experts (`OP_MOE_FFN`, `src/tkm_gpu.cu`)**:
  * `k_moe_router_topk_fwd` computes warp-reduced stable softmax + deterministic Top-$K$ routing (optional `norm_topk`), dispatching only selected experts per token through `k_moe_gu_silu_fwd_{f16,w8,w4}` and `k_moe_down_combine_fwd_{f16,w8,w4}` across eager forward, `decode_exec`, `spec_exec` (`d_active_rows` CUDA Graph bounds), and full analytical backward (`k_moe_bwd_*`), with `.safetensors` and 3D-packed `.gguf` (`ffn_{gate,up,down}_exps.weight`) loading.
* **Generalized `GQA` (`d=80, 96`), `2D-RoPE` & Spatial `window_2d` Attention (`Qwen2-VL` / `Qwen2.5-VL`)**:
  * Generalizes `QKV-Prep` modulo lane indexing and 2-pass WMMA `16x16x16` FlashAttention-2 to `d = 80` and `96` (`5` and `6` WMMA K-tiles), adds 2D $(y, x)$ spatial patch `RoPE(mode=2d)` and 2D spatial block masking `window_2d`, `TKM_ST_SUM_TEMPORAL_PAIR` 5D `Conv3D(kt=2)` folding, and `tkm_image_preprocess_qwen2vl` + `tkm_build_qwen2vl_mrope_positions`.
* **CUDA-Graph-Safe Multimodal Fine-Tuning (`SFT` / `VLM-DPO` / End-to-End 2-Graph Backprop)**:
  * Pre-allocates device-resident `d_mm_train_{ctrl,slots,embeds_h,grads_f32}` so `step_exec` replays across dynamic vision embeddings without re-capturing; `k_embedding_bwd_h2` skips placeholder `<image>` token IDs (`dW[img_id] == 0`) while `k_gather_multimodal_grads_ctrl_h2` unscales upstream vision gradients for `tkm_runtime_get_multimodal_grads` + `tkm_runtime_step_with_dout`.

### 5.10 Block-Table Paged KV-Cache, Grouped/Offloaded `MoE`, Pure-C Whisper ASR & Hybrid `GatedDeltaNet` (`v11.0.0`)
* **Block-Table Paged KV-Cache & Continuous Batching (`src/tkm_paged_kv.cu`, `examples/tkm_serve.c`)**:
  * Each active sequence maps logical 16-token pages to a shared FP16 or INT8 KV pool. Prefill can reuse complete cached prefixes. Forked sequences copy a shared partial tail before writing to it.
  * Decode and sampling prepare all rows before publishing changes. Tables up to 1 KiB use direct copies. For larger tables on devices with unified addressing, the GPU reads one pinned 16-byte descriptor per active sequence. Devices without unified addressing keep the direct path. `k_paged_publish_step` updates the changed slot (if any), positions, input tokens and sampling history on the runtime stream. Both public calls synchronize that stream before the host buffer is reused.
  * Allocation, fork, reset and prefill still refresh complete rows. L1.46 checks the switch boundary, rollback after a partial reservation, slot reuse, prefix sharing and masked sampling against the direct path.
* **Token-Grouped Sparse `MoE`, Shared Experts, MoE QLoRA & Pinned Host Offload (`src/tkm_gpu.cu`)**:
  * For `rows >= 8`, `k_moe_group_{hist,scan,gather_x}` bucket routed `(token, k)` pairs into contiguous per-expert slices dispatched through Tensor Core `cuBLAS` / `W4A16` WMMA GEMMs and `k_moe_group_{silu_mul,scatter_combine}`. Adds Shared Expert branches (`shared_interm`, optional `shared_gate` sigmoid scalar), per-expert LoRA/QLoRA (`k_moe_lora_*` + exact router-Jacobian input gradients in `k_moe_bwd_*`), and 2-stream double-buffered Pinned Host RAM offloading (`tkm_runtime_enable_moe_host_offload` overlapping `moe_xfer_stream` PCIe H2D staging with `rt->stream` compute via `cudaEvent_t` handshakes).
* **Pure-C Audio Frontend, `Conv1D` / `CrossGQA` / `PosEmbed1D` & `mmproj-*.gguf` Vision (`src/tkm_audio.c`, `examples/hf_whisper_asr.c`)**:
  * Companion `src/tkm_audio.c` (kept outside `libtkm`) implements pure-C RIFF/WAVE PCM/IEEE-float decoding, Blackman windowed-sinc resampling, exact $N=400$ Stockham mixed-radix ($4\times 4\times 5\times 5$) RFFT, and Slaney-normalized 80/128-bin log-Mel extraction. Together with DSL `OP_CONV1D` (`im2col` GEMM + grouped/depthwise causal ring state + `d_conv1d_spec_in` speculative liveness buffer), `PosEmbed1D`, and `OP_CROSS_ATTN` (caching projected encoder `K, V` across autoregressive decode steps), it powers `hf_whisper_asr` and `tkm_serve` `/v1/audio/transcriptions`, while `hf_vlm_common.h` loads GGUF `mmproj-*.gguf` vision encoders.
* **Hybrid Linear-Attention / State-Space Recurrence (`OP_GATED_DELTANET`, `src/tkm_v11_kernels.cuh`)**:
  * Executes fused L2-normalized key/query projection + log-space decay $\gamma_t = \exp(-\exp(a_t)\,\text{softplus}(\cdot))$ + delta-rule update $S_t = \gamma_t S_{t-1} + \beta_t (v_t - \gamma_t S_{t-1} k_t) k_t^\top$ in $O(1)$ per-sequence state memory (`d_gdn_state`, plus `d_gdn_spec_states` for exact speculative verification rollback). Training checkpoints $S_t$ every `TKM_GDN_CKPT_STRIDE = 16` steps (`d_gdn_ckpt`) and runs exact reverse-time analytical adjoint backpropagation (`k_gdn_recurrent_bwd`).

### 5.11 Generative Diffusion & Rectified Flow-Matching Engine (`DiT`, `UNet2DCondition`, `AutoencoderKL` VAE, `v12.0.0`)
* **79-Operator DSL, `@<scope>` Skip-DAG & Spatial Broadcasts (`src/tkm_registry.c`, `src/tkm_core.c`)**:
  * Adds `TimeEmbed` / `CondInput`, true 2D spatial `GroupNorm`, `AdaLN` / `AdaRMSNorm`, `Unpatchify` (`OP_PIXEL_UNSHUFFLE`), `Upsample2D` (`nearest` / half-pixel `bilinear`), `Concat`, and `MSELoss` (`OP_MSE_LOSS`), plus `@<scope>` long-range skip references with backward liveness extension, spatial broadcast `[B, H, W, C] op [B, 1, 1, C]` on `Add`/`Mul`, odd-channel `C=3` RGB `OP_BIAS`, and arbitrary-even-head-dim (`8..512`) non-causal spatial `GQA` / `CrossGQA`.
* **Zero-Sync In-VRAM Multi-Solver Denoising & Single-Graph Training (`src/tkm_v12_kernels.cuh`, `src/tkm_gpu.cu`)**:
  * `tkm_runtime_sample_diffusion` captures the denoiser forward pass into `diff_fwd_exec` and runs all $N$ steps (`Rectified-Flow`, `DDIM`, `Euler`, or 2nd-order `DPM-Solver++ 2M`, with optional 2-row Classifier-Free Guidance) completely in VRAM without intermediate host-GPU syncs. `tkm_runtime_step_diffusion` / `tkm_runtime_step_regression` train `MSELoss` pipelines (including `W4A16`/`W8A16` QLoRA) inside a single `step_exec` `cudaGraphExec_t`.
* **Pure-C Diffusers Pipeline & OpenAI `/v1/images/generations` (`examples/hf_diffusion_common.h`, `examples/hf_diffusion.c`, `examples/tkm_serve.c`)**:
  * Synthesizes `.tkm` graphs on the fly for CLIP Text Encoder + `UNet2DConditionModel` (`SD 1.5` / `Tiny-SD` / `SD 2.1`) or `DiT` + `AutoencoderKL` VAE Decoder directly from `.safetensors` (with 1D `.bias[r0:r1]` slicing, `4D [O,I,1,1] <-> 2D [O,I]` bridging, and `--low-vram` sequential staging), and serves in-memory Base64 PNGs (`tkm_image_save_png_memory`) via `POST /v1/images/generations`.

### 5.12 Modular GPU Backend, Persistent `CUBIN` Cache, Dynamic IR & Zero-Sync GradAccum (`v12.1.0`)
* **Modular Zero-RDC CUDA Split (`src/tkm_*.cu`, `src/tkm_gpu_internal.cuh`)**: Separates NVRTC compilation/caching (`tkm_nvrtc.cu`), quantized/MoE kernels (`tkm_quant_moe_kernels.cu`), FlashAttention-2 Forward (`tkm_flash_attn_fwd.cu`), Backward `dQ` (`tkm_flash_attn_bwd_dq.cu`), Backward `dK/dV` (`tkm_flash_attn_bwd_dkv.cu`), Dense/Split-KV inference kernels (`tkm_kv_kernels.cu`), GatedDeltaNet Chunk-wise WY (`tkm_gdn_chunk.cu`), GPU Whisper Mel (`tkm_audio_gpu.cu`), core graph/optimizer runtime (`tkm_gpu.cu`), stateful KV/speculative/alignment (`tkm_kv_infer.cu`), Paged-KV continuous batching (`tkm_paged_kv.cu`), generative diffusion (`tkm_diffusion.cu`), serialization/audit bridges (`tkm_lora_moe_audit.cu`), and multi-GPU collectives (`tkm_multigpu.cu`) into 14 parallel-compilable translation units.
* **SHA-256 `CUBIN`/PTX Disk Cache & Dynamic IR**: Compiles NVRTC Plasma/decode/paged modules directly to `sm_XX` SASS `CUBIN` cached in `.tkm_cache/*.tkmjit` (with payload SHA-256 verification and atomic rename), while dynamically growing `TkmGraph` (`nodes`/`groups`) and 64-bit `SgdTensorList` (`int64_t` offsets) without static array caps.
* **3-Graph Gradient Accumulation & Device-Side LR Schedule**: Captures `accum_first_exec`, `accum_mid_exec`, and `step_exec` for $K$-step micro-batch accumulation, folding $1/K$ mean scaling and `TKM_LR_{COSINE,LINEAR,CONSTANT_WARMUP}` updates directly into `k_opt_finalize_scale` with zero host sync.

### 5.13 Activation Checkpointing, Feathered Tiled VAE & Img2Img/Inpainting (`v12.2.0`)
* **Two-Interval Liveness Checkpointing & Shared Auxiliary Arena (`src/tkm_core.c`, `src/tkm_gpu.cu`)**: Extends `tkm_plan_memory_ex` with `[live_birth, live_death]` + `[recomp_birth, recomp_death]` coloring so checkpointed blocks (`checkpoint: true` / `layer x N checkpoint: { ... }`) discard interior activations after forward and recompute them deterministically inside captured `cudaGraphExec_t` backward passes while sharing a single `d_ckpt_aux_arena`.
* **Feathered Tiled VAE, LRU Bucket Cache & `/v1/images/edits` (`src/tkm_diffusion.cu`, `examples/hf_diffusion_common.h`, `examples/tkm_serve.c`)**: Synthesizes the full `AutoencoderKL` VAE Encoder (with asymmetric `pad_rb` stride-2 convolutions), adds 2D raised-cosine feathered tiled VAE encode/decode + 3-slot LRU resolution bucket caching, and exposes `tkm_runtime_sample_diffusion_ex` for `img2img`, noise-matched latent `inpainting`, and multi-sample GPU batching.

### 5.14 Production Serving Hardening, Chunked Prefill & LoRA/GGUF Export (`v12.3.0`)
* **KV decode eligibility**: Both cache APIs return zero before replacing a cache if the live graph uses a 2D window, 2D RoPE (standalone or in QKV preparation), or a programmable attention score, mask or normalization. Use ordinary forward execution for these graphs. This restriction does not exclude 1D RoPE or sliding windows.
* **Long KV prefill**. In a single unsplit GQA launch, the contiguous and paged kernels distribute more than 65,535 query rows across grid Y and Z. Grid X indexes batch and query head. Split-KV reserves Z for splits.
  * The public paged APIs `tkm_runtime_paged_prefill_seq` and `tkm_runtime_paged_prefill_chunk` currently process at most 64 tokens per internal step. A 65,537-token prompt can therefore span many launches while each paged attention grid still has Z = 1. Cache capacity, available memory and model context limits still apply.
  * Other operators have independent launch limits. For example, the W4A16 and W8A16 MoE fallback in `tkm_gpu_exec_moe_fwd_ex` uses grid Y for `rows * top_k` in the gate/up projection and `rows` in the down projection. Both must fit within 65,535 per launch. When using these paths, keep the prefill batch and chunk size small enough to satisfy both limits.
* **Chunked Prefill & Grammar-Constrained Speculative Decoding (`src/tkm_paged_kv.cu`, `src/tkm_kv_infer.cu`, `examples/tkm_serve.c`)**: Interleaves long prompt prefill chunks (`tkm_runtime_paged_prefill_chunk`) between decode steps, enforces per-step PDA grammar bitmasks during speculative verification (`tkm_runtime_set_spec_vocab_bitmasks`), and hardens `tkm_serve` with `--api-key` auth, SSE disconnect cancellation, and Prometheus `/metrics`.
* **LoRA Merge & Quantized Exporters (`src/tkm_lora_moe_audit.cu`, `src/tkm_safetensors.c`, `src/tkm_gguf.c`)**: Adds in-place `tkm_runtime_merge_lora`, non-destructive `tkm_save_safetensors_ex` (with optional `W4A16`/`W8A16` re-quantization), and `tkm_save_gguf` (`F16`/`F32`/`Q8_0`/`Q4_0`).

### 5.15 Native `BF16` Pipeline, `FP8` + `sm_89+ cublasLt` & Multi-GPU P2P Parallelism (`v13.0.0`)
* **Zero-Duplicate `BF16` NVRTC/cuBLAS/WMMA Pipeline (`src/tkm_nvrtc.cu`, `src/tkm_gpu.cu`, `src/tkm_v12_kernels.cuh`)**: Adds `#ifdef TKM_USE_BF16` (`cvt.rn.bf16.f32`) to the standalone NVRTC prelude with SHA-256 CUBIN cache isolation, propagates `CUDA_R_16BF` through `cublasGemmEx`, templates `k_gqa_flash_attn_tc_*` for native `__nv_bfloat16` WMMA (guarded via `TkmWmmaActTrait` for `< sm_80` build safety), and extends `k_v12_spatial_attn_*`, `k_v12_mse_loss_fwd_bwd_h`, Diffusion, LoRA, and weight I/O helpers with explicit `is_bf16` dispatch.
* **`FP8` (`E4M3FN` / `E5M2`) + `sm_89+ cublasLt` (`src/tkm_quant_moe_kernels.cu`)**: Stores `[N, K]` row-major FP8 weights with tensor + per-row scales; on `sm_89+` runs two-stage multi-block NaN/Inf-safe dynamic E4M3 activation quantization (`k_fp8_amax_reduce_act` + `k_fp8_quantize_act_scaled`) followed by `cublasLtMatmul` (`CUBLAS_COMPUTE_32F`, `FAST_ACCUM`) + `k_fp8_apply_row_scales`, automatically falling back to tiled `k_fp8_dequant_tile` + `cublasGemmEx` on `sm_80`–`sm_86`.
* **Single-Node Multi-GPU Engine (`src/tkm_multigpu.cu`)**: Provides device-pinned `tkm_runtime_ignite_on_device`, `TkmPipelineEngine` (sequential stage-to-stage handoff over `cudaMemcpyPeerAsync`, same-GPU D2D + events, or `cudaHostAllocPortable` pinned-host staging), and concurrent Column/Row Tensor Parallelism collectives (`tkm_tp_gather_concat_f32`, `tkm_tp_allreduce_sum_f32`) with non-fatal `MG_CUDA_OK` error handling.
* **Same-device tensor parallelism** uses distinct runtimes on one GPU with equal input lengths. Gather uploads the shared input once. Each stream converts its output into its own columns of a row-major FP32 buffer. For two to four shards, the sum kernel accumulates FP32 values in shard order. With different input pointers, this path is limited to 32,768 input and 32,768 output elements per shard. Larger independent transfers keep the general path. The first stream waits for the other writers before downloading the result. Single shards, repeated runtime pointers, unequal input lengths and multiple devices keep the general path.
  * Calls are synchronous. Finish a call before reusing any participating runtime. The first runtime retains its largest local output buffer. The runtimes release their buffers and events at teardown.
  * The single-GPU audit case `L1.44` checks this path. It cannot validate device-to-device transport in `L1.18`.

### 5.16 Programmable Multi-Variable `defop` Hooks, Structural Kernel Deduplication & Tokamak Studio (`v14.0.0`–`v14.1.x`)
* **Multi-Variable Formula AST, Symbolic Auto-Diff & DAG CSE (`src/tkm_formula.c`, `src/tkm_formula.h`, `src/tkm_codegen.c`)**: Extends `defop` to up to 8 named parameters plus optional learnable `w`, automatically deriving all partial derivatives and compiling them into: (1) 2–3 input fused FFN/GEMM epilogues (`OP_FC_TWIN_FUSED`), (2) standalone PTX `mma.sync` FlashAttention-2 hooks (`GQA(score=, mask=, attn_norm=)`), and (3) 16-step checkpointed adjoint SSM hooks (`GatedDeltaNet(decay=, beta=, state_update=)`).
* **Structural Kernel Deduplication & Arena JSON Export (`src/tkm_codegen.c`, `src/tkm_core.c`, `src/tkm_studio.c`)**: Deduplicates structurally identical `PlasmaGroup` kernels across repeated Transformer layers (up to `85.5%` fewer NVRTC kernels) and exports canonical `schema_version: 1` arena maps via `tkm_graph_export_arena_json` / `tkm_runtime_export_arena_json` and the embedded pure-C **Tokamak Studio** (`tkm studio`).

### 5.17 `cuBLASLt` Epilogue Fusion, `LOP3` Quantized GEMV & Chunk-Wise WY `GatedDeltaNet` (`v14.2.0`)
* **`cuBLASLt` Epilogue Fusion & `vec4` Normalization (`src/tkm_gpu.cu`, `src/tkm_codegen.c`)**: Fuses `FC -> Bias [-> ReLU/GELU]` into single-launch `cublasLtMatmul` (`CUBLASLT_POINTER_MODE_HOST`, CUDA Graph safe) with `BGRADA` backward bias reduction, paired with `uint4`/`float4` 128-bit vectorized CTA `RMSNorm`/`LN`/`BN` Plasma groups.
* **`LOP3` Half-Warp GEMV & Chunk-Wise WY `GatedDeltaNet` (`src/tkm_quant_moe_kernels.cu`, `src/tkm_gdn_chunk.cu`)**: Accelerates `W4A16`/`W8A16` decode with inline PTX `lop3.b32` + `__byte_perm` half-warp kernels, and adds 5-kernel Chunk-wise WY parallel Tensor Core `GatedDeltaNet` training (`T >= 32, D <= 128`, `FP16`/`BF16`) with `cp.async` double-buffered FA2.
* A custom **GatedDeltaNet state update** uses the generated recurrence even when a decay-only model would use the chunked WY path. For D > 114, forward formulas that read the key projection of the previous state separate the two uses of the key vector with a block barrier. Threads with no output column still participate. This limits register pressure at D116, where strict NVRTC 13.3 builds for SM100 spilled even when the fast-math build did not. At D128, the backward state hook partitions four rows of query and key gradients across each warp. The lane groups use the same XOR reduction order before writing the shared partials. Checkpoints and replay storage retain their existing layout.

### 5.18 GPU Whisper Mel, `mma.sync` 64×64 FA2 & `ncu`/SASS Micro-Architecture Tuning (`v14.3.0`–`v14.3.1`)
* **Fused Single-Pass GPU Whisper Log-Mel (`src/tkm_audio_gpu.cu`)**: Implements a 400-pt Stockham RFFT (`4×4×5×5`) fused directly with the 80/128-bin Slaney Mel filterbank (`tkm_gpu_whisper_log_mel`), cutting 30s 128-bin Mel extraction to `0.81 ms` warm E2E (`~59x` vs CPU).
* **Ampere+ `mma.sync` 64×64 FA2, `W4A16` Quarter-Warp/Prefill & Vectorized Loss/Opt (`src/tkm_fa2_mma.cuh`, `src/tkm_quant_moe_kernels.cu`, `src/tkm_gpu.cu`)**: Replaces WMMA `32×16` on `sm_80+` `HD ∈ {64, 128}` with `mma.sync.m16n8k16` + `ldmatrix` `64×64` forward/backward kernels (`2.91x–3.59x` Fwd+Bwd); adds Quarter-Warp / 128-thread `W4A16` decode GEMV and `K_TILE=32` prefill WMMA (`+74%` prefill); and vectorizes `SoftmaxCE` (`uint4` 2-pass online softmax, `12.52x`) and multi-tensor `GradNorm` (`float4` CTA-slice with 64-element FP64 flush, `2.34x`).

---

## 6. Decoupled Two-Tier Verification Suite (`tkm_audit`)

To prevent kernel indexing, shared-memory, fusion, or CUDA Graph bugs from corrupting or masking mathematical gradient checks, Tokamak separates verification into two independent tiers (`tests/`):

1. **Layer 1 — Zero-Calculus Engine, Memory, Fusion, KV-Cache, Safetensors, CUDA Graph & CR Guards (`tkm_audit_engine.cu`, `tkm_audit_guards.cu`)**:
   * `L1.40h` checks the NVRTC selection policy without a GPU. `L1.40` uses a private scratch directory to check the actual module image, cache metadata and GPU result for each target. It rejects one fresh load before the driver call and requires an empty cache, then checks cold misses and warm hits. With `TKM_NO_CACHE=1`, every request must miss and leave no entry. A device without a native or lower target reports partial coverage.
   * Static liveness-overlap disjointness proofs (training & inference), `Register-Only` confinement, kernel ABI binding checks, and in-memory NVRTC PTX compilation checks (including ViT `PosEmbed2D`+`PixelShuffle`, 3D `M-RoPE`, `Conv1D`, `CrossGQA`, `GatedDeltaNet`, and v12 Diffusion `@<scope>` skip-DAG ops `TimeEmbed`/`CondInput`/`GroupNorm`/`AdaLN`/`Unpatchify`/`Upsample2D`/`Concat`/`MSELoss`).
   * Staircase reduction boundary probes ($C = 32 \dots 514$), causal/batch `0-ULP` cross-talk probes, per-head `QKNorm` `save_istd` isolation ($d = 64$ & $d = 128$), fused-vs-unfused compiler equivalence, `+=` multi-branch gradient accumulation, CUDA Graph Driver API node inspection (`cuGraphKernelNodeGetParams`), multi-runtime isolation, `FP16`/`INT8`/`INT4` `KV-Cache` prefill+decode vs. eager equivalence, Block-Table Paged KV-Cache (`FP16` & `INT8` ragged `B=3`, CoW prefix block reuse, `fork_seq` tail split, per-sequence bitmask sampling), stateful `GatedDeltaNet` + causal `Conv1D` decode & `spec_exec` rollback, Token-Grouped `MoE` & 2-stream Pinned Host Offload (`FP16`/`W8A16`/`W4A16`), `v11`/`v12` `.safetensors` round-trips (including 1D `.bias[r0:r1]` slicing & `4D [O,I,1,1] <-> 2D [O,I]` bridging), Diffusion multi-solver/CFG consistency, `GroupNorm`/`Odd-Bias`/`step_with_dout` `accum_param=0` zero-grad checks, Multi-Row GEMV, Split-KV Flash-Decoding, `TkmKvSnapshot` `0-ULP` restore, dynamic loss-scaler Inf injection probes, and **CR Safety Guards (`tkm_audit_guards.cu`)**: dynamic `sm_count` dispatch sweeps (`20..192`), multi-SM NVRTC SASS zero-spill verification (`-f spill --all-archs`), single-source `PlasmaGroup` launch-dimension ABI parity, KV/Paged-KV sub-graph parity, non-finite/boundary stress probes, and the compact `--sanitizer-fast` target for 4-tool `compute-sanitizer`.
2. **Layer 2 — Multi-Tier Mathematical, Tokenizer, Grammar, Image & Audio Codec Verification (`tkm_cpu_ref.c`, `tkm_audit_math.c`, `tkm_audit_grammar.c`, `tkm_audit_image.c`, `tkm_audit_audio.c`)**:
   * **Stage-A Self-Verified FP64 Reference**: Pure-C `double` reference and sampled graph checks (including dynamic evaluation of all formula-defined `OP_USER_FLUID` operators, `TimeEmbed`/`CondInput`, `GroupNorm`, `AdaLN`/`AdaRMSNorm`, `Unpatchify`, `Upsample2D` nearest/bilinear, `Concat`, `MSELoss`, spatial broadcast `Add`/`Mul`, odd-channel `Bias`, `Conv1D` dense/grouped/depthwise-causal, `PosEmbed1D`, `CrossGQA` internal & external context, multi-chunk `GatedDeltaNet` + LoRA, `OP_MOE_FFN` with Shared Expert `shared_gate=true/false` + LoRA, `RoPE(mode=2d)`, `GQA(d=80, window_2d)` & non-causal spatial `GQA`, `Embedding`, zero-copy `TiedFC`, `PosEmbed2D`, `PixelShuffle`, `3D M-RoPE`, and formula-only `SwishW`), self-verified against 4th-order Richardson extrapolated central differences to $< 10^{-9}$ relative error.
   * **Stage-B GPU vs. FP64 Ground Truth**: Full forward, input-gradient (`dX`), and parameter-gradient (`dW`, `dbias`, `dw_vec`, `dbeta`, LoRA `dA`/`dB`) verification across `DiT`/`UNet`/`VAE` + `MSELoss` pipelines, external `CrossGQA` (`tkm_runtime_get_cross_context_grads`), `GatedDeltaNet` `W4A16`/`W8A16` QLoRA, `MoE` `W4A16` QLoRA + SharedGate, synthetic `mmproj.gguf` CLIP ViT end-to-end loading/encoding, `.gguf` `0-ULP` `Q4_0`/`Q8_0` + `Q4_K`, multimodal SFT/VLM-DPO, 4,096-vocab `TkmVocabTrie` grammar audit, pure-C PNG (including `tkm_image_save_png_memory` & `tkm_image_from_float_nhwc`)/JPEG/BMP/PPM image audit, and pure-C WAV/Sinc-Resampler/Stockham-RFFT-400/Slaney-Mel audio audit.

### Interpreting coverage

The registry validates operator definitions and fusion rules. The FD64
inventory counts operators in sampled, passing graphs. Of 98 entries in
the current inventory, 51 appear in single-operator checks and 27 appear
only in composites. Another 17 are coordinate operators, two are metadata
and `Flatten` has no FD64 sample. A CPU reference implementation can
exist without a dedicated gradient check. `L2.Coord` tests the coordinate
policies separately on hardware. Recompute the table after changing the
registry with `python tests/test_audit_operators.py --table`.

The case registry in `tests/audit_cases.def` drives selection. A separate
inventory in `tests/audit_contract.py` defines the IDs expected in each
suite. This catches a missing descriptor even when the remaining tests
all pass. A top-level count includes neither the number of sampled graphs
nor the number of subcases that ran. An unmet device requirement can
leave a case partially covered. Inspect the individual coverage notes.

Each execution uses an isolated workspace and Tokamak cache. L1.0 and
L1.25 queue independent NVRTC jobs and collect their results in descriptor
order. Only an explicit `--verify-round` can reuse successful compile
checks between passes. `--independent` disables that reuse. The report
records fresh and reused work separately. GPU execution and L1.27 controls
run independently. The driver cache has its own lifetime.

The [verification profiles](CLI_GUIDE.md#verification-profiles) compare
the actual exit code, verbose log, case IDs, math mode and JSON summary.
For L1.25 the verifier checks every module's dtype, channel count and SM
list against the expected matrix. L1.27 must reject a deliberately spilling
probe. The static PTXAS sweep checks translation units separately. Neither
cross-compilation nor shared-memory lint proves execution on another GPU.

---

## 7. Project Structure

```text
tkm/
├── include/
│   ├── tkm.h                   # Core IR, Unified ABI Signature table & Public C APIs
│   ├── tkm_tokenizer.h         # Optional Standalone Pure-C ByteLevel & SentencePiece BPE API
│   ├── tkm_grammar.h           # Optional Standalone Pure-C EBNF & JSON Schema Grammar API
│   ├── tkm_image.h             # Optional Standalone Pure-C PNG/JPEG/BMP/PPM Codec & VLM API
│   └── tkm_audio.h             # Optional Standalone Pure-C WAV/Resampler/RFFT/Slaney-Mel API
├── src/
│   ├── tkm_registry.c          # [Contributor Hub] Operator Specs, Paper Credits & Fusion Rules
│   ├── tkm_formula.c           # Multi-Variable Formula Parser, Symbolic Auto-Diff & DAG CSE
│   ├── tkm_formula.h           # Formula AST & Symbolic Auto-Diff Internal Interface
│   ├── tkm_core.c              # DSL Parser, Hierarchical Scopes & Liveness Arena Planner
│   ├── tkm_codegen.c           # Table-Driven Bi-Directional NVRTC CUDA C++ & Hook JIT Generator
│   ├── tkm_safetensors.c       # Zero-Dependency Pure-C mmap .safetensors Loader & Exporter
│   ├── tkm_gguf.c              # Zero-Dependency Pure-C mmap .gguf v2/v3 Inspector & Loader
│   ├── tkm_tokenizer.c         # Standalone Pure-C HuggingFace & GGUF BPE Engine
│   ├── tkm_grammar.c           # Standalone Pure-C EBNF Pushdown Automaton & JSON Schema Compiler
│   ├── tkm_image.c             # Standalone Pure-C PNG/JPEG/BMP/PPM Decoder & VLM Preprocessor
│   ├── tkm_audio.c             # Standalone Pure-C WAV Decoder, Sinc Resampler & Slaney Mel Frontend
│   ├── tkm_audio_gpu.cu        # GPU Stockham 400-pt RFFT & Slaney Log-Mel Frontend (tkm_gpu_whisper_log_mel)
│   ├── tkm_fa2_mma.cuh         # Ampere+ (sm_80+) Inline PTX mma.sync.m16n8k16 & ldmatrix FA2 Primitives
│   ├── tkm_gpu_internal.cuh    # Shared Zero-RDC GPU Runtime Structs & Cross-TU Kernel Prototypes
│   ├── tkm_sampling_helpers.cuh # Shared Device Top-K / Top-P CDF & Grammar Bitmask Helpers
│   ├── tkm_v11_kernels.cuh     # Conv1D, CrossGQA, GatedDeltaNet SSM & Positional Kernels
│   ├── tkm_v12_kernels.cuh     # TimeEmbed, GroupNorm, AdaLN, Spatial Attn & MSELoss Kernels
│   ├── tkm_nvrtc.cu            # NVRTC Compiler, Persistent SHA-256 CUBIN/PTX Disk Cache & PTX Audit
│   ├── tkm_quant_moe_kernels.cu # WMMA W4A16/W8A16/FP8 Quantized GEMMs & Token-Grouped Sparse MoE
│   ├── tkm_flash_attn_fwd.cu   # FlashAttention-2 Tensor Core (mma.sync 64x64 + WMMA) Forward Kernels (FP16/BF16)
│   ├── tkm_flash_attn_bwd_dq.cu # FlashAttention-2 Tensor Core (mma.sync 64x64 + WMMA) Backward dQ Kernels (FP16/BF16)
│   ├── tkm_flash_attn_bwd_dkv.cu # FlashAttention-2 Tensor Core (mma.sync 64x64 + WMMA) Backward dK/dV Kernels (FP16/BF16)
│   ├── tkm_kv_kernels.cu       # Dense KV-Cache & FlashDecoding Split-KV Kernels (FP16/Q8/Q4)
│   ├── tkm_gdn_chunk.cu        # GatedDeltaNet Chunk-wise WY Parallel Tensor Core Engine (FP16/BF16)
│   ├── tkm_gpu.cu              # Core CUDA Graph Runtime, Dynamic Optimizer, GradAccum & LR Scheduler
│   ├── tkm_kv_infer.cu         # Stateful KV-Cache, Speculative Decoding, VLM & DPO/SimPO/GRPO
│   ├── tkm_paged_kv.cu         # Block-Table Paged KV-Cache, CoW Prefix Sharing & Continuous Batching
│   ├── tkm_diffusion.cu        # Generative Diffusion, Flow-Matching Training & 4-Solver CFG Sampling
│   ├── tkm_lora_moe_audit.cu   # Safetensors Quant/LoRA/MoE Bridges, Host Offload & Audit Probes
│   ├── tkm_multigpu.cu         # Single-Node Multi-GPU Pipeline & Tensor Parallelism Collectives
│   ├── tkm_studio.c            # Pure-C Local Web Studio HTTP Server & JSON APIs
│   ├── tkm_studio.h            # Local Web Studio Internal Interface
│   ├── tkm_studio_ui.h         # Embedded Zero-Dependency HTML5/SVG/Canvas Multilingual Studio UI
│   ├── tkm.rc                  # Windows Executable Icon & Version Resource
│   └── main.c                  # Standalone CLI Entry (tkm.exe / tkm)
├── examples/
│   ├── hf_common.h             # Shared HF/GGUF LLM config, safetensors inspector & DSL synthesizer
│   ├── hf_vlm_common.h         # Shared HF & mmproj.gguf ViT config & multimodal encoder helpers
│   ├── hf_whisper_common.h     # Shared OpenAI Whisper Conv1D Encoder + CrossGQA Decoder helpers
│   ├── hf_diffusion_common.h   # Shared Pure-C Diffusers CLIP + UNet/DiT + AutoencoderKL VAE helpers
│   ├── hf_llm_chat.c           # Generic zero-Python HF/GGUF runner (+ Speculative, Grammar, MoE)
│   ├── hf_vlm_chat.c           # Zero-Python Multimodal VLM runner (HF & mmproj.gguf + PNG/JPEG)
│   ├── hf_whisper_asr.c        # Zero-Python OpenAI Whisper Speech-to-Text runner (WAV -> Text)
│   ├── hf_diffusion.c          # Zero-Python Text-to-Image / Img2Img / Inpainting Diffusion runner
│   ├── tkm_serve.c             # Pure-C OpenAI Server (Paged KV, Vision, Whisper, Images)
│   ├── tiny_llm_train.c        # Pure-C Tiny-Llama AdamW pre-training, resume & generation
│   ├── tiny_diffusion_train.c  # Pure-C DiT / UNet Rectified-Flow trainer & PNG grid sampler
│   ├── qlora_finetune.c        # Pure-C QLoRA fine-tuner (standalone + HF PEFT exporter)
│   ├── align_finetune.c        # Zero-extra-VRAM Single-Base SFT / DPO / SimPO / Online GRPO aligner
│   ├── mnist_idx.c             # External C ABI caller using raw MNIST IDX files
│   └── cifar10_bin.c           # External C ABI caller for CIFAR-10 binary batches
├── tests/
│   ├── tkm_audit.h             # Decoupled Layer-1 & Layer-2 verification interface
│   ├── tkm_audit_engine.cu     # Layer 1: Zero-calculus NVRTC, Paged KV, MoE, SSM, Hook & Graph Audit
│   ├── tkm_audit_guards.cu     # Layer 1 CR Guards: sm_count sweep, NVRTC zero-spill, ABI parity & --sanitizer-fast
│   ├── tkm_cpu_ref.c           # Self-verified FP64 reference (4th-order Richardson FD < 1e-9)
│   ├── tkm_cpu_ref.h           # Self-verified FP64 Reference Header
│   ├── tkm_audit_math.c        # Layer 2: GPU-vs-FP64, Alignment, VLM, mmproj, CrossGQA, GDN & MoE
│   ├── tkm_audit_grammar.c     # Standalone Constrained EBNF & JSON Schema PDA Audit
│   ├── tkm_audit_image.c       # Standalone PNG/JPEG/BMP/PPM/Base64/SmolVLM Codec Audit
│   ├── tkm_audit_audio.c       # Standalone WAV/Sinc-Resampler/RFFT-400/Slaney-Mel Audio Audit
│   └── audit_main.c            # Unified CLI runner (tkm_audit.exe / tkm_audit)
├── models/                     # Reference .tkm graphs (ResNet, LLaMA, MoE, Hybrid SSM, VLM, DiT, UNet)
├── docs/
│   ├── ARCHITECTURE.md         # Compiler passes, Paged KV, MoE, Whisper, SSM, Hooks & Two-Tier Audit
│   ├── BENCHMARKS.md           # Full RTX 3060 hardware benchmark tables (LLM, VLM, ASR, Diffusion)
│   ├── CLI_GUIDE.md            # Complete CLI & zero-Python application reference
│   ├── C_API.md                # Host-side C ABI, SDK linking & deployment guide
│   ├── CONTRIBUTING_OP.md      # Formula-only & learnable w operator authoring guide
│   ├── OPERATORS.md            # Registered research operators & academic paper credits
│   ├── SPEC_DSL.md             # Complete .tkm language & operator specification
│   └── TRADEMARK.md            # Branding and redistribution policy
├── assets/                     # Logo & Tokamak Studio screenshots
├── scripts/
│   ├── build.ps1               # Windows Parallel Incremental Build Engine (shared .obj + auto tkm.def + gate)
│   ├── check_spills.ps1        # Windows Static SMEM Bank-Conflict Lint & Multi-SM PTXAS Zero-Spill Gate
│   └── check_spills.sh         # POSIX sh Static SMEM Bank-Conflict Lint & Multi-SM PTXAS Zero-Spill Gate
├── build.bat                   # Windows MSVC Build Entrypoint (all, core, gate, tkm, dll, audit, fast, examples, clean, rebuild)
├── Makefile                    # Linux GCC/NVCC Incremental Build Script (tkm, libtkm.so, libtkm.a, tkm_audit, gate)
├── CONTRIBUTING.md             # Contributor workflow, CI vs. local GPU gate & PR checklist
├── CHANGELOG.md                # Release notes (v3.0.0 – v14.6.0)
└── README.MD
```
