# Changelog

All notable changes and release highlights for **Tokamak (`tkm`)** are documented in this file.

## v14.6.0 highlights

Eleven-PR **Studio UX, Full-Codebase Security Hardening & Sanitizer Audit release** (PR #93–#103) adding a static GitHub Pages Studio live demo, multi-select/copy-paste node editing, end-to-end CUDA/Core/Server security hardening, and automated ASan/UBSan + negative security audit CI gates:

* **Studio Live Demo, Node Editor UX & Round-Trip Fidelity (`docs/studio/`, `src/tkm_studio_ui.h`, `src/tkm_studio.c`, PR #94, #96, #97)**:
  * Added a zero-backend static GitHub Pages Studio live demo (`docs/studio/index.html`) and refreshed Studio screenshots.
  * Fixed responsive layout overflow and added multi-select, box selection, and copy/paste node editor workflows.
  * Preserved `Conv1D`, `MoE`, `RoPE`, `GQA`, and `token-input` attributes across visual-graph <-> `.tkm` round-trips.
* **CUDA Runtime, BF16, CUDA Graph & Kernel Hardening (`src/tkm_gpu.cu`, `src/tkm_kv_infer.cu`, `src/tkm_paged_kv.cu`, `src/tkm_v11_kernels.cuh`, `src/tkm_v12_kernels.cuh`, `src/tkm_flash_attn_*.cu`, PR #100)**:
  * Hardened BF16 math and dispatch paths, CUDA Graph invalidation/lifetime guards, Cross-Attention dispatch, and kernel boundary checks across `sm_75`–`sm_120`.
* **Core C & Parser Memory-Safety Hardening (`src/tkm_core.c`, `src/tkm_codegen.c`, `src/tkm_tokenizer.c`, `src/tkm_image.c`, `src/tkm_gguf.c`, `src/tkm_grammar.c`, PR #98, #101)**:
  * Hardened tokenizer UTF-8/token-ID bounds, shape inference integer overflow checks, PNG DEFLATE/IHDR and BMP `INT32_MIN` height handling, GGUF header/KV/tensor bounds, EBNF/JSON-Schema grammar recursion & token-ID bounds, and codegen buffer bounds.
* **Server, Studio, CLI & Installer Security Hardening (`examples/tkm_serve.c`, `src/tkm_studio.c`, `src/main.c`, `scripts/install.{sh,ps1}`, `deploy/`, PR #98, #99, #102)**:
  * Hardened `tkm_serve`: `data:`-only image URLs by default (local paths / `file://` require `TKM_ALLOW_LOCAL_IMAGES=1`; UNC always rejected), removed wildcard CORS, added 10 s socket send/recv timeouts, early `--host` validation before model load, `--max-seq >= 16`, `501` on `Transfer-Encoding`, query-string stripping, NULL-token guard, and `/health` slot-count locking.
  * Hardened `tkm studio`: loopback-only default, Host / Origin / `Sec-Fetch-Site` CSRF checks (`403`), constant-time token comparison (`401`), strict JSON MIME / method (`405`) / 256 KB body (`413`) limits, and shell-quoted CLI one-liner filenames.
  * Validated `tkm run`/`inspect` unknown commands and options early; rendered `tokamak.pc` in both Linux and Windows release SDK packages; hardened systemd unit and installer scripts; pinned all GitHub Actions to commit SHAs.
* **Automated ASan/UBSan + ShellCheck CI & `L2.sec` Security Audit (`tests/tkm_audit_security.c`, `tests/tkm_cpu_ref.c`, `Makefile`, `.github/workflows/ci.yml`, PR #103)**:
  * Added `L2.sec` negative/malformed-input security audit suite covering GGUF, PNG/BMP/JPEG/PPM/Base64 images, tokenizer, EBNF/JSON-Schema grammar, Core DSL, and Studio HTTP/JSON API routes/auth.
  * Added `SANITIZE=1` host ASan + UBSan build mode in `Makefile` and a dedicated `ASan + UBSan Audit & Script Lint (ubuntu-22.04)` CI job running `shellcheck` on `scripts/*.sh` and `./tkm_audit --headless --verbose` under ASan/UBSan.
  * Fixed a stack-buffer-overflow in `tests/tkm_cpu_ref.c` (`verify_graph_fd64` `labels` buffer) caught by ASan.
* **Documentation & Case Study (`docs/CASE_STUDY.md`, `docs/CLI_GUIDE.md`, `README.MD`, PR #93, #95)**:
  * Added Research-to-Prod case study, benchmark report scripts, and synchronized CLI/release documentation.

## v14.5.0 highlights

Four-PR **Three-Persona UX & Deployment release** (PR #88–#91) streamlining day-one adoption across **Researchers (`tkm studio`)**, **Engineers (Pure-C SDK)**, and **Server / Cluster Ops (`tkm_serve` + deployment)**:

* **Unified CLI Diagnostics & Single-Source Version (`include/tkm.h`, `src/tkm_core.c`, `src/tkm_nvrtc.cu`, `src/main.c`, PR #88)**:
  * Added single-source `TKM_VERSION_{MAJOR,MINOR,PATCH,STR}`, `tkm_version()`, and `tkm_diagnose_env()` (`TkmEnvInfo`) C APIs.
  * Added `tkm --version` (`-v`), `tkm --help` (`-h`), and `tkm doctor [--json]` reporting GPU architecture, SM count, VRAM, CUDA driver/runtime/NVRTC compatibility, and persistent CUBIN cache stats (`L1.20` audit coverage).
* **Researcher Remote Studio UX (`src/tkm_studio.c`, `src/tkm_studio_ui.h`, `src/main.c`, PR #89)**:
  * Added SSH port-forwarding startup banner (`ssh -N -L`), optional Bearer/query-token authentication (`--token` / `TKM_STUDIO_TOKEN`) with non-loopback no-token warning, `.tkm` file open/drag-drop, direct downloads for `.tkm` / generated `.cu` / `arena.json`, HTTP clipboard fallback, CLI one-liner generator, and trilingual UI updates (`en` / `zh-TW` / `ja`).
* **Engineer Pure-C SDK Packaging (`packaging/tokamak.pc.in`, `packaging/TokamakConfig.cmake`, `examples/sdk_minimal.c`, `Makefile`, PR #90)**:
  * Added `pkg-config` (`tokamak.pc`), relocatable CMake package config (`Tokamak::tokamak`, `Tokamak::tokamak_shared`, `Tokamak::tokamak_static`), `make install` / `make uninstall` (`PREFIX` / `DESTDIR`), and a zero-CUDA-header AOT codegen + arena JSON export example (`examples/sdk_minimal.c`) verified end-to-end in Linux/Windows CI.
* **Server / Cluster Hardening, Containers & One-Line Installers (`examples/tkm_serve.c`, `deploy/Dockerfile`, `deploy/tokamak-serve.service`, `scripts/install.{sh,ps1}`, `.github/workflows/release.yml`, PR #91)**:
  * Hardened `tkm_serve` with `tkm_version()`, `-v`/`--version`, `TKM_MODEL_DIR`/`TKM_HOST`/`TKM_PORT`/`TKM_API_KEY` env vars, unauthenticated Kubernetes probes (`GET /livez`, `GET /readyz`), `localhost` loopback binding, and non-loopback no-key security warnings.
  * Added multi-stage CUDA 12.6.3 `deploy/Dockerfile`, hardened `deploy/tokamak-serve.service` systemd unit, SHA256-verified one-line installers (`scripts/install.sh` & `scripts/install.ps1`), and bundled SDK packaging files into GitHub Release archives.

## v14.4.1 highlights

Seven-PR **cross-SM portability, strict 7-SM zero-spill enforcement, and non-regressive kernel optimization patch** (PR #80–#86) eliminating every local memory spill across `sm_75`–`sm_120` (`legacy=0`) while accelerating Grouped WMMA MoE, Conv1D `dW`, and general 2D Im2Col:

* **Cross-SM Portability & Sub-Graph ABI Fixes (`src/tkm_codegen.c`, `src/tkm_core.c`, `src/tkm_kv_infer.cu`, `src/tkm_paged_kv.cu`, `src/tkm_v12_kernels.cuh`, `src/tkm_gpu.cu`, PR #80)**:
  * Synchronized KV / Speculative / Paged-KV sub-graph `PlasmaGroup` launch dimensions (`grid_x`/`block_x`) with `tkm_compute_plasma_group_launch_dims` and switched all 4 sub-graph NVRTC compile paths to `tkm_gpu_compile_nvrtc_module_ex2(rt->strict_ieee, rt->compute_dtype, 1, ...)` (fixing BF16 KV/Paged-KV decode).
  * Added runtime `rt->sm_count` grid caps and upgraded Hopper+ (`sm_90+`) cuBLAS/cuBLASLt workspace to **32 MB**.
  * Eliminated Plasma JIT Norm (`13.1 MB -> 0 B`) and templated AdaLN Warp (`6.3–8.4 MB -> 0 B`) local memory spills across `sm_75`–`sm_120`.
* **Zero-Atomic Grouped / Depthwise Conv1D `dW` (`src/tkm_v11_kernels.cuh`, `src/tkm_gpu.cu`, PR #81)**:
  * Added 1D CTA (`dw_tot <= 256`) and 2D coalesced `(32, 8)` CTA (`256 < dw_tot <= clamp(sm_count*256, 4096, 20480)`) zero-atomic reduction kernels with padded SMEM (`[8][33]`), delivering **`1.12x–79.3x`** speedup with 100% coalesced sector efficiency and zero cross-SM regressions.
* **Barrett Fast-Div Output-Coalesced General Im2Col (`src/tkm_v12_kernels.cuh`, `src/tkm_gpu.cu`, PR #82)**:
  * Added `TkmFastDiv` (32-bit Barrett division) + 1D output-coalesced `k_im2col_general_coalesced_h` for `k_sz > 1 && C_in < 8` across Conv2D Fwd and Bwd `dW` (**`1.26x–3.95x`** speedup across 12 shapes).
* **One-Command CR Gate & Strict Zero-Spill Enforcement (`scripts/check_spills.{ps1,sh}`, `tests/tkm_audit_guards.cu`, `CONTRIBUTING.md`, `src/tkm_v11_kernels.cuh`, `src/tkm_flash_attn_{fwd,bwd_dkv}.cu`, PR #83–#84)**:
  * Added `build.bat gate` / `make gate`, static 2D `__shared__` bank-conflict lint, `tkm_audit` targeted filters (`-f`, `--list`, `--sanitizer-fast`, `L1.24`–`L1.26` regression guards), and `CONTRIBUTING.md` / PR template.
  * Eliminated all remaining legacy register spills in `k_gdn_recur_{fwd,bwd}_d128` (split-column `NT=256`), `k_gqa_flash_attn_tc_bwd_dkv` (SMEM K/V staging), `k_gqa_flash_attn_mma64_fwd<128>` (`sm_100`), and `k_moe_down_combine_fwd_f16` (`sm_120`), removing all gate exemptions (`legacy=0` across all 11 `.cu` files × `sm_75`–`sm_120`).
* **Grouped WMMA MoE `K_TILE=32`, 128-Bit Vector Loads & Odd-Dim Audit (`src/tkm_quant_moe_kernels.cu`, `tests/tkm_audit_engine.cu`, PR #85–#86)**:
  * Upgraded `k_moe_grouped_wmma_ab_{nn,nt}_f16` and `k_moe_grouped_wmma_atb_f32` to `K_TILE=32` with 128-bit `uint4` loads/stores (`-87%` global load requests, **`2.22x–2.62x`** kernel speedup, **`1.80x`** end-to-end MoE CUDA Graph training `49.29 -> 27.46 ms/step`), padded epilogue SMEM `c[32][36]` (zero bank conflicts, 0 extra SMEM), and added permanent odd-dimension unaligned MoE Fwd+Bwd FP64 parity test (`L1.12`).
* **Verification**: `MULTI_SM=1 build.bat gate` PASS (`[0-SPILL]` across all 11 `.cu` files × `sm_75`–`sm_120`, `legacy=0`), 98 registry specs, full `tkm_audit` **0 failures**, and 4-tool `compute-sanitizer` **0 errors / 0 hazards**.

## v14.4.0 highlights

Four-PR **Nsight Systems (`nsys`) & Nsight Compute (`ncu`) cross-architecture performance wave** (PR #74–#77) delivering a **13.0x end-to-end MoE training speedup** and **1.3x–4.7x** kernel speedups across Plasma JIT Norms, DiT AdaLN, and UNet Conv/GroupNorm — zero GPU-overfitted magic numbers, full `sm_75`–`sm_120` & CUDA Graph capture compatibility:

* **Device-Side CUDA-Graph-Safe Grouped WMMA Tensor Core MoE (`src/tkm_quant_moe_kernels.cu`, `src/tkm_gpu.cu`, PR #77)**:
  * Added device-side Grouped WMMA Tensor Core kernels (`k_moe_grouped_wmma_ab_nn_f16`, `k_moe_grouped_wmma_ab_nt_f16`, `k_moe_grouped_wmma_atb_f32`) plus grouped backward helpers (`k_moe_group_gather_dout_w_h`, `k_moe_grouped_swiglu_bwd_h`, `k_moe_grouped_scatter_dx_h`) reusing existing `d_moe_grp_*` buffers with **zero host sync and zero extra VRAM**.
  * Eliminates the CUDA Graph capture fallback to scalar MoE loops and upgrades MoE backward `dW_gu`/`dW_down`/`dH`/`dX` to Tensor Cores (`32×32×16` tiles, FP32 accumulation): **42.5x** Fwd GEMMs, **29.6x** Bwd `dW`, **13.9x** Bwd `dH/dX`, slashing end-to-end `tiny_moe_lm.tkm` GPU time from `473.0 ms` to **`36.4 ms` (`13.0x`)**.
* **Plasma JIT Warp-Per-Row Vec4 Norms & SMEM Epilogue (`src/tkm_codegen.c`, `src/tkm_core.c`, `src/tkm_nvrtc.cu`, PR #74)**:
  * Added 8-rows/CTA warp-per-row 128-bit `uint4` path for `128 <= C <= 512` (zero inner `__syncthreads()`, bank-conflict-free SMEM backward reduction cutting `atomicAdd` contention by 8x–32x) and adaptive 128/256-thread CTA sizing with hoisted invariant weights for `C > 512`.
  * Accelerates `tkm_plasma_bwd_g0` by **`2.91x`** (`69.3 -> 23.8 us`) and `tkm_plasma_fwd_g0` by **`1.88x`** (`15.0 -> 8.0 us`, `78–82%` DRAM, `0%` barrier stall).
* **DiT Warp-Per-Row AdaLN & 2D Coalesced Broadcast Reductions (`src/tkm_v12_kernels.cuh`, `src/tkm_gpu.cu`, PR #75)**:
  * Added register-cached warp-per-row `k_v12_adaln_fwd_warp_h` (**`4.60x`**, `63.5 -> 13.8 us`) and `k_v12_adaln_bwd_dx_warp_h` (**`3.61x`**, `78.0 -> 21.6 us`, `78.9%` DRAM) for `C <= 512`.
  * Rewrote `k_v12_adaln_bwd_dmod_h` (**`4.68x`**, `Sec/Req 16.96 -> 1.50`) and `k_v12_bcast_{mul,add}_bwd_db_h` (**`4.19x`**, `Sec/Req 30.01 -> 2.00`) as 2D coalesced `(32, 8)` tile reductions.
* **UNet 128-Bit Vec4 `im2col`/`col2im` & 2D Split-Reduce GroupNorm (`src/tkm_gpu.cu`, `src/tkm_v12_kernels.cuh`, PR #76)**:
  * Added `k_im2col_vec4_h` (**`1.33x`**, `87.8%` DRAM) and `k_col2im_vec4_h` (**`2.63x`**, `92.0%` DRAM roofline) with `stride=1/2` zero-division fast paths, plus 2D coalesced split-reduce `k_v12_groupnorm_bwd_params_h` (**`1.66x`**, `Sec/Req 16.48 -> 1.50`, `LG_Throttle 37.2% -> 0%`).
* **Verification**: Full `tkm_audit.exe` **0 failures** and 4-tool `compute-sanitizer` (`memcheck`, `initcheck`, `synccheck`, `racecheck`) **0 errors / 0 hazards** across all 4 PRs.

## v14.3.1 highlights

Two-round **Nsight Compute (`ncu`) & SASS-guided cross-architecture performance patch** (PR #65 + PR #66) delivering major kernel-level speedups across LLM training, FlashAttention-2, GatedDeltaNet, Whisper GPU Mel, and W4A16 Prefill — zero GPU-overfitted magic numbers, **0 local spills**, full `sm_75`–`sm_120` & CUDA 12.6/13.3 compatibility:

* **Vectorized 2-Pass Online SoftmaxCE (`src/tkm_quant_moe_kernels.cu`, `src/tkm_gpu.cu`, `src/tkm_gpu_internal.cuh`)**:
  * Added 1-CTA-per-row templated `k_softmax_loss_cta_fwd_bwd_t<ActT>` (`__half` / `__nv_bfloat16`) for `cols >= 256` with 128-bit `uint4` loads/stores, 2-pass online softmax (eliminates an entire DRAM read pass and 32K `expf` loop), empty-lane NaN-safe merge guard, hoisted `inv_sum * inv_rows * lscale`, and in-register `lbl` subtraction.
  * Accelerates chunked `vocab=32000` SoftmaxCE from `32.84 ms` (`643.9 us/call`, `7.1%` DRAM) to **`2.62 ms` (`51.4 us/call`, `66.9%` DRAM) — `12.52x` speedup**.
* **Vectorized Multi-Tensor Grad Norm (`src/tkm_gpu.cu`)**:
  * Rewrote `k_opt_reduce_grad_norm` with contiguous per-CTA global slices (1 binary search per CTA), 128-bit `float4` `__ldg` loads, raw `isfinite` checks, and FP32 accumulation flushed to `double` every 16× `float4` (64 floats), accelerating 37.2M-param grad norm from `1,174.4 us` (`37.8%` DRAM) to **`502.9 us` (`88.8%` DRAM) — `2.34x` speedup**.
* **Fused Single-Pass Whisper GPU Log-Mel (`src/tkm_audio_gpu.cu`)**:
  * Fused `k_whisper_stft_power` + `k_whisper_mel_log10_max` in shared memory (eliminating 2.4 MB `d_pwr` GMEM round-trip) and precomputed non-zero Slaney filterbank spans (`int2 *d_fb_span`) to skip ~97% zero weights.
  * Cuts 30s 128-bin GPU Mel kernel from `705.9 us` to **`111.6 us` (`6.33x`)** and end-to-end `L1.23a` (incl. H2D+D2H) from `2.46 ms` to **`0.810 ms` (`3.0x` vs `v14.3.0`, `~59x` vs CPU)**.
* **FlashAttention-2 `mma.sync` 64×64 Backward Tile & Occupancy (`src/tkm_fa2_mma.cuh`, `src/tkm_flash_attn_{fwd,bwd_dq,bwd_dkv}.cu`)**:
  * Shrunk K/V tiles in `bwd_dq` and Q/dO tiles in `bwd_dkv` to native `32×HEAD_DIM` (`HD=128` SMEM `66–67 KB -> 48–48.25 KB`, unlocking 2–4 CTAs/SM across `sm_80`–`sm_120`), vectorized `O·dO` with `uint4`, and set spill-free `__launch_bounds__`.
  * Accelerates `bwd_dq` by **`1.22x–1.69x`** and `bwd_dkv` by **`1.28x–1.61x`**, pushing `L1.23c` Fwd+Bwd speedup over WMMA `32×16` to **`2.91x`** (`HD64 FP16`), **`3.54x`** (`HD128 FP16`), and **`3.59x`** (`HD128 BF16`) with Bwd at **`2.84x–3.16x`**.
* **GatedDeltaNet Chunk-wise WY & Programmable JIT (`src/tkm_gdn_chunk.cu`, `src/tkm_codegen.c`)**:
  * `k_gdn_chunk_grads_bwd`: WMMA `KS_tile`, 128-thread parallel reductions, cached `K_hat` in SMEM (**`1.55x–1.79x`** across `D=32..128`).
  * `state_prop_fwd` (`1.40x–1.57x`), `dS_prop_bwd` (`1.11x–1.20x`, eliminated duplicate GMEM `Q_hat`/`K_hat` reads), `wy_prep_fwd` (`1.12x`, WMMA `K@K^T` + FP32 `float4` `W`/`U`).
  * Programmable GDN JIT Backward (`tkm_codegen.c`): dead `u_raw`/`du_j` pruning, SMEM `s_ds[D][D]`, `D == NT` guard elision, register-resident chunk replay, and 4× interleaved `SHFL.BFLY` (**`1.53x`**, `131.0 -> 85.4 us`).
* **W4A16 Prefill WMMA GEMM `K_TILE=32` (`src/tkm_quant_moe_kernels.cu`)**:
  * Upgraded `k_w4a16_wmma_gemm_fwd_h` to `K_TILE=32`, 1-per-thread `uint4` `X` loads, and single `scale`/`zero` read per `K_TILE=32` for `(group_size & 31) == 0` (**`1.59x`**, `63.5 -> 39.9 us`).
* **Verification**: Full `tkm_audit --latest -v` **0 failures** and `compute-sanitizer` (`memcheck`, `initcheck`, `synccheck`, `racecheck`) **0 errors / 0 hazards**.

## v14.3.0 highlights

Minor performance release delivering **3 high-impact GPU kernel & frontend upgrades** across Whisper ASR, W4A16 LLM decode, and Ampere+ FlashAttention-2 training:

* **Track 1 — GPU Whisper Log-Mel Spectrogram Frontend (`src/tkm_audio_gpu.cu`, `include/tkm.h`, `examples/hf_whisper_common.h`)**:
  * Added `tkm_gpu_whisper_log_mel` C ABI (14-unit CUDA split) implementing fused 400-point Stockham radix-`4×4×5×5` RFFT + center reflect-padding + Slaney mel filterbank projection + ordered-int `atomicMax` global log-scale normalization with persistent process-level GPU cache and seamless fallback to pure-C `src/tkm_audio.c`.
  * Accelerates 30s 128-bin Whisper Log-Mel from `~48 ms` (CPU) to **`2.46 ms` (~19.5×)**, and slashes `openai/whisper-tiny` (`jfk.wav` 11.0s) Mel latency from `47.88–49.84 ms` to **`1.79–2.07 ms` (24×)** — pushing end-to-end Whisper ASR to **`104.26 ms` (`W4A16`, `RTF=0.0095x`, `105.5×` real-time)** and **`124.96 ms` (`FP16`, `88.0×` real-time)**.
* **Track 2 — W4A16 Quarter-Warp Coalesced `lm_head` & 128-Thread `down_proj` Decode GEMV (`src/tkm_quant_moe_kernels.cu`, `src/tkm_gpu.cu`)**:
  * Added 8-thread Quarter-Warp `k_w4a16_gemv_qw_fwd_h` (128-byte coalesced `uint4` loads, exact 8-lane shuffle mask `0xffu << (threadIdx.x & 24)`) for wide-`N_out` projections (`lm_head`, `gate_up`) and 128-thread `k_w4a16_gemv_w128_fwd_h` for large-`K` projections (`down_proj`), unified under `tkm_dispatch_w4a16_gemv_row1()` with canonical `[N_out, K/8]` layout (zero loader changes, CUDA Graph safe).
  * Achieves **`1.15×`** speedup on `1536×151936` `lm_head` (**`291 GB/s`** effective DRAM bandwidth on 336 GB/s RTX 3060 Laptop) and **`1.12×`** on `896×151936`, accelerating end-to-end `Qwen2.5-0.5B-Instruct` decode to **`326.9 tok/s`** (`W4A16 + FP16 KV`, **`+31.2%`** over `v14.1.2` `249.1 tok/s`, **`1.76×`** vs FP16) and **`308.0 tok/s`** (`W4A16 + INT8 KV`).
* **Track 3 — Ampere+ (`sm_80+`) FlashAttention-2 `mma.sync.m16n8k16` + `ldmatrix` + `64×64` Tile (`src/tkm_fa2_mma.cuh`, `src/tkm_flash_attn_{fwd,bwd_dq,bwd_dkv}.cu`)**:
  * New inline PTX `mma.sync.aligned.m16n8k16` + `ldmatrix.sync.aligned.m8n8.x4` + XOR-swizzled `cp.async` double-buffered `64×64` tile kernels for `HEAD_DIM ∈ {64, 128}` (`FP16` & `BF16`) with per-device dynamic SMEM attribute caching (`attr_dev_mask`), preserving dual-kernel zero-`atomicAdd` deterministic backward and retaining existing WMMA `32×16` fallback for `HD=80/96`, `sm_75`, and JIT Hooked FA2.
  * Delivers **`2.04×–2.49×`** kernel-level Fwd+Bwd speedup (`3.41×–5.74×` Fwd, `1.79×–2.04×` Bwd), accelerating end-to-end `tkm bench` `Exotic-LLaMA (4L GQA+QKNorm+RoPE)` from `55.543 ms` to **`41.211 ms/step` (`+34.8%`)** and 4L `GQA` training from `9.349 -> 5.959 ms/step` (`d=64`, **`1.57×`**) and `10.864 -> 6.800 ms/step` (`d=128`, **`1.60×`**).
  * Verified zero errors/hazards across `L1.23a`–`L1.23c` and full `tkm_audit --all` with all 4 `compute-sanitizer` tools (`memcheck`, `initcheck`, `synccheck`, `racecheck`).

## v14.2.2 highlights

Comprehensive **full-codebase security, memory-safety, and numerical hardening** patch across CUDA kernels, GPU runtime, Multi-GPU, GGUF/Safetensors/Tokenizer parsers, and C core:

* **CUDA Kernel & Tensor Core Safety (`src/tkm_gdn_chunk.cu`, `src/tkm_paged_kv.cu`, `src/tkm_quant_moe_kernels.cu`, `src/tkm_flash_attn_*.cu`, `src/tkm_gpu_internal.cuh`)**:
  * Enforced `D <= 128` bounds across GDN Chunk-wise WY allocation, dispatch, and kernel entry to prevent static shared-memory OOB.
  * Templated all 4 GDN Chunk-wise WY WMMA kernels (`state_prop_fwd`, `output_fwd`, `dS_prop_bwd`, `grads_bwd`) on `ActT` (`__half` / `__nv_bfloat16` via `TkmWmmaActTrait`) so `BF16` training preserves full dynamic range (`> 65504`) without FP16 saturation to `Inf`/`NaN`.
  * Added `block_table` bounds (`0 <= blk_idx < max_blocks_per_seq`) and `phy_blk >= 0` guards across all 3 Paged-KV attention readers, plus `head_dim <= 256` validation and early-return `node_to_kv_slot` cleanup in `tkm_runtime_enable_paged_kv`.
  * Hardened `k_moe_router_topk_fwd` and its launcher against `E > 256` / `K_top > E` OOB expert indices.
  * Upgraded FlashAttention-2 WMMA SMEM alignment to `alignas(16)`, promoted `save_lse` indexing to `size_t`, and guarded 4-byte vectorized sync loads against unaligned pointers/odd strides.
  * Hardened `tkm_cublaslt_fp8_fc_fwd` with `INT_MAX` element checks, nullable `d_cublas_ws` handling, post-heuristic activation quantization, and `CUBLASLT_POINTER_MODE_HOST`.
* **GPU Runtime & Multi-GPU (`src/tkm_gpu.cu`, `src/tkm_multigpu.cu`)**:
  * Fixed `tkm_dataset_create` resident-VRAM path to encode `BF16` inputs with `__float2bfloat16` instead of FP16 bits, and guarded `ds->sample_elems == 0` division-by-zero.
  * Promoted Multi-GPU `in_elems` calculations to `size_t` with `INT_MAX` bounds checks and cleared sticky CUDA error state on `cudaDeviceEnablePeerAccess` fallback.
* **C Core, Codegen, Grammar & Model I/O (`src/tkm_codegen.c`, `src/tkm_core.c`, `src/tkm_grammar.c`, `src/tkm_gguf.c`, `src/tkm_safetensors.c`, `src/tkm_tokenizer.c`)**:
  * Checked `malloc`/`calloc`/`realloc` returns (eliminating self-assign `realloc` leaks and negative `vsnprintf` wraps) in `StrBuf`, `tkm_plan_memory_ex`, and `jcur_parse_val`.
  * Added overflow, unknown-type (`be == 0`), quantized `ne[0] % be == 0`, and `gs <= 0` guards in `tkm_gguf.c`, and removed dead `ndims == 5` OOB read.
  * Rejected silent JSON string truncation, `.index.json` path traversal (`..` / absolute paths), `E > 256` MoE completion false positives, slice-spec signed overflow, and export byte-size overflow in `tkm_safetensors.c`, plus `int64_t -> int32_t` token ID range checks in `tkm_tokenizer.c`.
  * Added `L1.22e` regression tests in `tests/tkm_audit_engine.cu` covering BF16 resident dataset training and BF16 GDN Chunk-WY high-dynamic-range (`> 65504`) forward/backward.

## v14.2.1 highlights

Patch release fixing a **CUDA 13.3 `cuBLASLt` `POINTER_MODE_DEVICE` silent matmul bug** and refreshing the **v14.2 hardware benchmark suite**:

* **`cuBLASLt` Epilogue `CUBLASLT_POINTER_MODE_HOST` Fix (`src/tkm_gpu.cu`, `tests/tkm_audit_engine.cu`)**:
  * Switched `tkm_cublaslt_fc_fwd` and `tkm_cublaslt_fc_bwd_dw_dbias` from `CUBLASLT_POINTER_MODE_DEVICE` to `CUBLASLT_POINTER_MODE_HOST` (`alpha = 1.0f`, `beta = 0.0f`). On CUDA 13.3 (`sm_86`), `cublasLtMatmul` under `DEVICE` pointer mode with `CUBLASLT_EPILOGUE_BIAS` / `GELU_BIAS` silently dropped `A * B` (writing only `bias`) for certain row counts (`rows = 512, 1496, 1500, 1504` — notably breaking Whisper-tiny `FP16` 1500-frame Audio Encoder). `HOST` scalar mode is CUDA-Graph-capture safe, eliminates the corruption, and allows `cuBLASLt` to skip reading `C` when `beta == 0`.
  * Added `rows = 512` and `rows = 1500` Whisper-scale `FC(1536, bias=true) -> GELU -> FC(384, bias=true)` regression tests to `L1.22b`, verified with `tkm_audit --all` and all 4 `compute-sanitizer` tools (`memcheck`, `initcheck`, `synccheck`, `racecheck`).
  * Corrected static SMEM accounting comment in `k_gdn_chunk_grads_bwd` (`src/tkm_gdn_chunk.cu`, `42,244 B / ~41.3 KB <= 48 KB`).
* **v14.2.1 Hardware Benchmarks (`docs/BENCHMARKS.md`)**:
  * Re-measured `tkm bench` (`Exotic-LLaMA` `59.050 -> 55.543 ms/step`, `+6.3%`), `tiny_dit_flow.tkm` (`19x` `cuBLASLt` epilogue fusion, `13.219 ms/step`, `+28.5%` vs v12), `0`-NVRTC-kernel `cuBLASLt` 8L `1024-d` `GELU`/`ReLU` MLP (`-47.0%` Arena VRAM), v14 `GQA` `cp.async` Hooks (`AlibiSoftCap + CausalWin` `8.847 ms/step`), and `openai/whisper-tiny` `FP16` (`Encoder 22.89 -> 18.73 ms`, `+22.2%`, `183.01 ms` total, `60.1x` real-time).

## v14.2.0 highlights

Minor performance release delivering a **4-track bare-metal CUDA kernel & Tensor Core upgrade** across quantized LLM decode, cuBLASLt GEMM epilogue fusion, Ampere FlashAttention-2 `cp.async` double-buffering, and Chunk-wise WY Parallel Tensor Core GatedDeltaNet training:

* **Track 1 — Vectorized `W4A16`/`W8A16` LOP3 Half-Warp GEMV & Split-KV (`src/tkm_quant_moe_kernels.cu`, `src/tkm_kv_kernels.cu`, `scripts/build.ps1`)**:
  * Upgraded `W4A16`/`W8A16` thin-batch GEMV with 128-bit `uint4`/`int4` loads, PTX `lop3.b32` + `__byte_perm` branchless nibble-to-FP16 dequantization, and half-warp (`0x0000ffffu`/`0xffff0000u`) reductions; vectorized Split-KV (`FP16`/`Q8`/`Q4`) decode with `uint2` loads and hoisted scales; hardened `scripts/build.ps1` process-tree cleanup and `tkm.def` stamp tracking.
* **Track 2 — `cuBLASLt` Epilogue Fusion & 128-bit `float4` CTA Norm (`src/tkm_core.c`, `src/tkm_codegen.c`, `src/tkm_gpu.cu`)**:
  * Fuses `FC -> Bias`, `FC -> Bias -> ReLU`, and `FC -> Bias -> GELU` directly into `cublasLtMatmul` (`CUBLASLT_EPILOGUE_BIAS` / `RELU_BIAS` / `GELU_BIAS` + `BGRADA` backward bias gradient) with CUDA-Graph-safe cached heuristics and activation-checkpoint `d_save_xhat` sizing.
  * Added 128-bit `uint4`/`float4` vectorized CTA-Norm plasma codegen for `C >= 256 && (C % 8) == 0`.
* **Track 3 — FlashAttention-2 Ampere `cp.async` 2-Stage Double-Buffering (`src/tkm_flash_attn_fwd.cu`, `src/tkm_flash_attn_bwd_dq.cu`, `src/tkm_flash_attn_bwd_dkv.cu`, `src/tkm_codegen.c`, `src/tkm_nvrtc.cu`)**:
  * Overlaps `sm_80+` 16-byte `cp.async.cg.shared.global` tile prefetches with `16x16x16` WMMA Tensor Core matmuls across both built-in FA2 and v14 Hook JIT Attention (`HD <= 128`), plus CTA-uniform causal early-stopping while keeping all kernels strictly `<= 48 KB` static shared memory (`HD=256` preserved on single-buffer).
* **Track 4 — GatedDeltaNet Chunk-wise WY Parallel Tensor Core Training (`src/tkm_gdn_chunk.cu`, `src/tkm_codegen.c`, `src/tkm_gpu.cu`)**:
  * New dedicated CUDA unit (`src/tkm_gdn_chunk.cu`, 13-unit CUDA split) implementing exact `CHUNK_SIZE = 16` WY representation forward & adjoint backward with column-tiled (`BV = 32`) `16x16x16` WMMA Tensor Core state propagation and division-free decay products (`P[i][j]`, `G[i]`) supporting `FP16`/`BF16`, arbitrary tail lengths `T >= 32`, and `D <= 128`.
  * Supports programmable `decay=` / `beta=` hooks (including per-head learnable `w`) via lightweight pointwise NVRTC gate kernels (`tkm_jit_gdn_gate_fwd/bwd`) feeding the Tensor Core WY engine, achieving up to **4.41×** training speedup (`19.135 ms -> 4.341 ms/step` at `T=64, D=128`) while matching recurrence to `~1e-5` (1 ULP FP16); `T < 32`, stateful decode, and custom `state_update=` hooks seamlessly retain the v14.1.1 warp-specialized recurrence.
  * Verified zero errors/hazards across `L1.22a`–`L1.22d` and full `tkm_audit --all` with all 4 `compute-sanitizer` tools (`memcheck`, `initcheck`, `synccheck`, `racecheck`).

## v14.1.3 highlights

Patch release fixing **bias-free Twin-FC 2-input custom epilogue fusion** and refreshing the full **v14.1 hardware & build benchmark suite**:

* **Bias-Free Twin-FC 2-Input `OP_USER_FLUID` Epilogue Fix (`src/tkm_core.c`)**:
  * Fixed `pg->is_twin_epilogue` detection to check `g->nodes[n->in0].op == OP_FC_TWIN_FUSED` (in addition to `left_len > 0 || right_len > 0`), so `{ gate: FC(N, bias=false); up: FC(N, bias=false) } -> CustomEpilogue` with zero intermediate branch ops properly binds dual-track registers `(g, u)` in both standard and `C > 64` CTA-Norm plasma groups.
  * Added end-to-end NVRTC ignite & training regression coverage in `tests/tkm_audit_engine.cu` (`L1.21g`).
* **v14.1 Hardware & Build Benchmarks (`docs/BENCHMARKS.md`, `README.MD`)**:
  * Re-measured `tkm bench`, reference `.tkm` models (`+19.4%` to `+25.2%` speedup with up to `85.5%` kernel dedup), custom `defop` + `vec4`, v14.0 programmable `GQA` / `Twin-FC` / `GatedDeltaNet` (`NT=32/64/128`) hooks, HuggingFace `Qwen2.5-0.5B` (`275.7 tok/s` W8A16) & `Whisper-tiny` (`152.0 ms`, `72.4x` RT), and v14.1.2 parallel incremental build timings (`0.26 s` no-op, `1.60 s` single-C, `4.07 s` single-CUDA, `36.68 s` clean 80-step build).

## v14.1.2 highlights

Patch release accelerating **full and incremental project builds** via parallel incremental build orchestration and semantic CUDA translation-unit splitting:

* **Parallel Incremental Windows Build System (`build.bat`, `scripts/build.ps1`)**:
  * Eliminates double compilation of all core `.c`/`.cu` files by auto-generating `build\tkm.def` (167 `TKM_API` exports from `include/tkm.h`) so `tkm_static.lib` and `tkm.dll` share a single set of `build\obj\lib\*.obj` objects.
  * Adds timestamp + configuration-fingerprint (`ARCH`/flags) incremental caching, parallel `cl.exe`/`nvcc`/`link.exe` job pools, single-pass shared helper objects (`tkm_tokenizer.c`, `tkm_grammar.c`, `tkm_image.c`, `tkm_audio.c`), and target splitting (`build.bat core|tkm|dll|audit|examples|clean|rebuild`).
  * Reduces Windows incremental single-C-file `build.bat core` to **~1.3 s**, no-op rebuilds to **~0.36 s**, and full 79-target cold rebuilds from 3+ min to **~41 s**.
* **12-Unit Semantic Zero-RDC CUDA Split (`src/tkm_flash_attn_fwd.cu`, `src/tkm_flash_attn_bwd_dq.cu`, `src/tkm_flash_attn_bwd_dkv.cu`, `src/tkm_kv_kernels.cu`, `src/tkm_gpu.cu`, `src/tkm_gpu_internal.cuh`)**:
  * Extracts FlashAttention-2 Tensor Core (WMMA) Forward, Backward `dQ`, Backward `dK/dV`, and Dense/Split-KV (`FP16`/`Q8`/`Q4`) inference kernels out of `src/tkm_gpu.cu` into dedicated semantic translation units (`tkm_gpu.cu` compile time drops from 65.4 s to 23.5 s).
* **Makefile & Documentation Sync (`Makefile`, `README.MD`, `docs/ARCHITECTURE.md`, `docs/C_API.md`)**:
  * Separates `.c` vs `.cu` header dependencies in `Makefile`, compiles pure-C sources directly with `$(CC)`, reuses `build/*.o` across `tkm`, `tkm_audit`, and examples, and documents the new build targets and 12-unit CUDA layout.

## v14.1.1 highlights

Patch release specializing **GatedDeltaNet SSM block size & warp reductions** across both NVRTC JIT hook kernels and built-in recurrent kernels:

* **Dynamic Warp-Specialized GatedDeltaNet JIT & Built-In Kernels (`src/tkm_codegen.c`, `src/tkm_gpu.cu`, `src/tkm_v11_kernels.cuh`)**:
  * Dynamically specializes CTA block size `NT = (D <= 32) ? 32 : ((D <= 64) ? 64 : 128)` with `__launch_bounds__(NT, 256 / NT)` for both programmable hooked `tkm_jit_gdn_fwd/bwd` and built-in `k_gdn_recur_fwd/bwd`.
  * For `D <= 32` (`NT=32`, 1 warp per head): eliminates idle warps (4× resident heads per SM), replaces `__syncthreads()` with `__syncwarp()`, reduces via pure-register `__shfl_xor_sync` (`tkm_jit_gdn_warp_sum_32` / `TkmGdnWarpOps<32>`) without `s_red`, and stores backward `dq_hat`/`dk_hat` directly in registers (eliminating `s_dq`/`s_dk`, reducing `D=32` backward shared memory by 80.2% from 1,296 B to 256 B).
  * For `32 < D <= 64` (`NT=64`, 2 warps per head): uses 2-warp reduction (`tkm_jit_gdn_block_sum_64` / `TkmGdnWarpOps<64>`) and halves `s_dq`/`s_dk` shared memory.
  * Verified zero errors/hazards across `D=32/48/64/96` with `compute-sanitizer` (`memcheck`, `initcheck`, `synccheck`, `racecheck`).

## v14.1.0 highlights

Minor release adding **non-breaking Arena Memory Map JSON C ABI & headless CLI export** alongside the interactive Tokamak Studio Arena Memory Map visualizer:

* **Non-Breaking Arena JSON C ABI (`include/tkm.h`, `src/tkm_core.c`, `src/tkm_gpu.cu`)**:
  * Added `tkm_graph_export_arena_json(const TkmGraph *g, int train_mode)` and `tkm_runtime_export_arena_json(const TkmRuntime *rt)` exporting canonical `schema_version: 1` JSON (`summary`, `groups[]` with `func`/`bwd_func`/`dup_of`/`is_vec4`, and live `nodes[]` with `slot`, 256-byte aligned `out_offset`/`grad_offset`, `out_bytes`, `live_birth`..`live_death`, and `slot == -1` for register-confined `REG-FUSED` ops).
* **Headless CLI Export (`src/main.c`)**:
  * Added `--emit-arena <map.json|->` to `tkm inspect` / `tkm run` so engineers and CI pipelines can emit both generated NVRTC CUDA (`--emit out.cu`) and exact Arena byte-offset JSON without launching the web UI.
* **Tokamak Studio Arena Memory Map & Fusion Offsets (`src/tkm_studio.c`, `src/tkm_studio_ui.h`)**:
  * Extended `POST /api/graph/compile` `nodes[]` payload with `out_buf_id`, `out_offset`, `grad_offset`, `live_birth`, and `live_death`.
  * Added an interactive **2D Static Arena Memory Map** canvas (topological step lifetime X-axis vs. byte offset Y-axis) with hover inspection, bidirectional table highlighting, `All` / `Arena Slots` / `Reg-Fused` filters, and one-click `Copy JSON` export aligned with `schema_version: 1`.
  * Upgraded **GPU Fusion View** node cards (`S#k @0x...` / `REG-FUSED (0B)`) and **GPU PlasmaGroups** table (fused op chain + output slot & hex offset) with full `en` / `zh` / `ja` i18n.
* **Documentation & Audit (`docs/C_API.md`, `docs/CLI_GUIDE.md`, `README.MD`, `tests/tkm_audit_engine.cu`)**:
  * Documented the canonical Arena Memory Map JSON Schema (`schema_version: 1`), C ABI usage, headless CLI export, and Studio HTTP `curl` usage in `docs/C_API.md` (§7.1).
  * Updated `README.MD` with refreshed Studio & Arena Memory Map screenshots and split detailed documentation under `docs/`.
  * Added unit tests in `tests/tkm_audit_engine.cu` verifying `tkm_graph_export_arena_json`, `tkm_runtime_export_arena_json`, NULL safety, and Studio `v14.1.0` API fields.

## v14.0.0 highlights

Tokamak 14.0.0 upgrades `defop` into a **Universal Multi-Variable Programmable Hook System** spanning Attention, GEMM/FFN Epilogues, and SSM/Linear-Recurrent layers — zero Python, zero Triton, zero external CUDA headers:

* **Generalized Multi-Variable Formula & Auto-Diff Engine (`src/tkm_formula.h`, `src/tkm_formula.c`, `src/tkm_nvrtc.cu`)**:
  * Upgrades the AST from fixed `x`/`w` to up to 8 named variables (`FN_VAR`), adding infix comparisons & logic (`<`, `<=`, `>`, `>=`, `==`, `!=`, `&&`, `||`, `!`) plus `softplus`, `silu`, `relu`, `gelu`, `clamp`, `floor`, and `mod` with exact symbolic partial derivatives.
  * Adds `tkm_formula_eval_vars_f64`, `tkm_formula_diff_vars_string`, `tkm_formula_validate_vars`, and `tkm_formula_emit_cuda_vars_cse` with multi-statement Kahn WAR-safe dependency scheduling and automatic `_orig_<k>` cycle snapshotting.
* **Programmable Attention Hooks (`GQA(..., score=..., mask=..., attn_norm=...)`) (`src/tkm_core.c`, `src/tkm_codegen.c`, `src/tkm_nvrtc.cu`, `src/tkm_gpu.cu`)**:
  * Inject custom formulas between $QK^T \cdot \text{scale}$ and Softmax (`score(s, q, k, h, nh, seq[, w])` for Gemma-2 SoftCap, ALiBi, relative biases, or learnable per-head `w`), dynamic masks (`mask(q, k, h, nh, seq)`), or replace Softmax entirely (`attn_norm(s, ...)` for Sigmoid/ReLU Attention).
  * Dual-track standalone NVRTC JIT: **Inline PTX `mma.sync.aligned.m16n8k16` Tensor Core (`sm_80+`, FP16 & BF16)** + **Shared-Memory Tiled Warp Fallback (`sm < 80`)**, auto-generating Forward, Backward `dQ`/`dKV`, and per-head `dw[Q_H]` reduction kernels with zero external `<mma.h>` headers. Unhooked `GQA` keeps the precompiled fast path; KV-Cache / Paged-KV explicitly reject hooked `GQA` with clear diagnostics.
* **Multi-Input GEMM / FFN Epilogue Fusion (`defop Name(a, b[, c][, w]) = <expr>`) (`src/tkm_registry.c`, `src/tkm_core.c`, `src/tkm_codegen.c`)**:
  * Supports 2-input and 3-input custom `defop` merge operators in pure `.tkm` dataflow (`{ gate: FC(1024); up: FC(1024) } -> SwiGLUMod` or `{ x: ...; r: Identity; g: FC(...) } -> GatedResid`).
  * Extends `OP_FC_TWIN_FUSED` horizontal fusion and `PlasmaGroup` ABI to fuse 2-input custom `defop` directly into Twin-FC epilogues with joint CSE backward gradients for all branches and optional `w`.
* **Programmable SSM / GatedDeltaNet Hooks (`GatedDeltaNet(..., decay=..., beta=..., state_update=...)`) (`src/tkm_core.c`, `src/tkm_codegen.c`, `src/tkm_gpu.cu`)**:
  * Inject custom `decay(a[, w])`, `beta(b[, w])` (e.g., Mamba `exp(-softplus(a))`), and optional scalar `state_update(s, k, v, u, g, b)` (e.g., Linear GLA `g * s + b * k * v`) compiled via NVRTC into both stateful Forward and 16-step Checkpointed Adjoint Backward kernels with full 6-partial symbolic differentiation.
* **Tokamak Studio v14.0.0 Multi-Mode Formula Lab (`src/tkm_studio.c`, `src/tkm_studio_ui.h`)**:
  * Adds 7 Hook modes (`pointwise`, `epilogue`, `attn_score`, `attn_mask`, `attn_norm`, `ssm_decay`, `ssm_state`) to `POST /api/formula/analyze` & Formula Lab UI with multi-partial previews, research presets (`AlibiSoftCap`, `CausalWin`, `SigmoidAttn`, `SwiGLUMod`, `MambaDecay`, `LinearGLA`), and v14 DSL templates.
* **Verification (`tests/tkm_audit_engine.cu`)**:
  * Adds `test_1_21_v14_programmable_hooks` verifying multi-variable auto-diff & Richardson gradcheck, PTX TC Attention hooks (SoftCap+ALiBi+Mask, learnable per-head `w`, Sigmoid/ReLU Attention, KV-Cache guard), 2/3-input Twin-FC/Residual Epilogues, GatedDeltaNet `decay`/`beta`/`state_update` hooks, Studio v14 API, and zero errors across all 4 `compute-sanitizer` tools (`memcheck`, `initcheck`, `synccheck`, `racecheck`).

## v13.3.2 highlights

Patch release adding **dependency-aware statement scheduling** to the joint DAG CSE CUDA code generator and fixing Formula Lab backward preview ordering:

* **WAR-Safe Joint CSE Statement Scheduler (`src/tkm_formula.c`, `src/tkm_formula.h`)**:
  * `tkm_formula_emit_cuda_joint_cse` now performs whole-token identifier/member read-write dependency analysis across both output statements (covering both `assign` expressions and unhoisted `FN_X`/`FN_W` leaves).
  * Automatically reorders statements on one-way WAR hazards (e.g., emitting `dw += grad * ...` before `grad *= ...` or reading an aliased `x` before overwriting it), and inserts a `_orig_0` pre-update snapshot when both statements mutually read each other's destination.
* **Studio Formula Lab Backward Preview Fix & Audit Coverage (`src/tkm_studio.c`, `tests/tkm_audit_engine.cu`)**:
  * Aligned `POST /api/formula/analyze` joint-CSE argument order with `src/tkm_codegen.c` so `dw` is always emitted before `grad *=`.
  * Added unit tests verifying `POST /api/formula/analyze` backward ordering plus direct joint-CSE tests for WAR auto-reordering, input-alias WAR reordering, and cyclic dependency snapshotting.

## v13.3.1 highlights

Patch release refining **Tokamak Studio (`tkm studio`)** Visual DAG Builder usability:

* **Intuitive Wiring, Disconnect & Live Preview (`src/tkm_studio_ui.h`)**:
  * Supports both **drag-to-connect** and **click-to-connect** with a live dashed Bezier rubber-band preview wire and glowing target ports.
  * Cancel active wiring by clicking blank canvas space, re-clicking the same green output port, clicking the status badge, or pressing `ESC`.
  * Disconnect existing wires by clicking any wire directly (highlights red on hover), right-clicking an input port (`in0`/`in1`), or clicking `Unlink` in Node Properties; unlinked ports show a dashed red indicator and defer auto-compile until reconnected.
* **Readable Default Zoom, Wheel Zoom, Panning, Undo/Redo & Shortcuts (`src/tkm_studio_ui.h`)**:
  * Defaults canvas rendering, mode switching, and auto-layout to crisp `100%` scale with mouse-wheel cursor-anchored zoom (`0.55x`–`1.6x`), click-and-drag canvas panning, a live `100%` reset button, enlarged `440px` canvas height, and a `0.72` minimum floor for `Fit`.
  * Adds 40-step **Undo/Redo** (`Ctrl+Z` / `Ctrl+Y` + toolbar buttons), `Delete`/`Backspace` & hover `×` quick node deletion, selected-node wire flow highlighting, auto-scroll to newly added blocks, `Ctrl+Enter` compile in `.tkm` editor, and toast feedback.
* **Complete Collapsible Dynamic Block Palette (`src/tkm_studio_ui.h`)**:
  * Populates the left Block Palette dynamically from `GET /api/ops` (all 93 user-facing registered operators across 6 collapsible sections, with Paper Formula Ops collapsed by default and auto-expanded on search), single-line aligned buttons, and parameter inspector/DSL generation support for `Conv1D`, `Upsample2D`, `PixelShuffle`, `Unpatchify`, `GQA`/`CrossGQA`, `Embedding`, `MoE`, `AdaLN`, `SoftmaxFocal`, and `fval`-parameterized formula ops.

## v13.3.0 highlights

Tokamak 13.3.0 introduces **Tokamak Studio (`tkm studio`)** — a zero-dependency pure-C Local Web GUI embedded directly inside `tkm.exe` — along with non-fatal DSL compilation APIs:

* **Zero-Dependency Multilingual Local Web Studio (`src/tkm_studio.h`, `src/tkm_studio.c`, `src/tkm_studio_ui.h`, `src/main.c`)**:
  * Adds `tkm studio [--host 127.0.0.1|0.0.0.0] [--port 8080] [--open]`, built on raw WinSock2/POSIX sockets and an embedded HTML5/SVG/Canvas single-page UI with instant **Traditional Chinese / English / Japanese** i18n switching (zero Qt, zero Electron, zero npm/CDN; works offline and over SSH port-forwarding).
  * **Bidirectional Visual DAG Builder $\leftrightarrow$ `.tkm` (`POST /api/graph/compile`, `POST /api/graph/bench`)**: Drag-and-drop block palette, interactive port-to-port branch/residual wiring with cycle detection, auto-layout, zoom/fit controls, node property inspector, bidirectional `.tkm` $\leftrightarrow$ Visual conversion for the supported visual block subset (`FC`/`Conv`/`AvgPool`/`Flatten`/Norm/Activation/Merge/Loss + custom `defop` via `raw_nodes` & `custom_ops`), **GPU Fusion View** highlighting `PlasmaGroup` / `VEC4` / `DEDUP` / `TWIN` regions, generated NVRTC CUDA viewer, and live GPU throughput benchmarking.
  * **Formula Lab (`POST /api/formula/analyze`)**: Interactive $f(x)$, $f'(x)$, and $\partial f/\partial w$ canvas curve plotter with hover readout, symbolic auto-diff preview, live 4th-order Richardson finite-difference gradcheck, DAG CSE CUDA preview, and one-click addition of custom `defop` operators directly into the Visual Block Palette.
  * **Operator Registry (`GET /api/info`, `GET /api/ops`)**: Live GPU/VRAM telemetry and searchable catalog of all 98 registered operators with paper credits and one-click loading into Formula Lab.
* **Non-Fatal Safe DSL Parse & Optimize C APIs (`include/tkm.h`, `src/tkm_core.c`)**:
  * Adds `tkm_parse_dsl_safe(g, dsl_text, batch_size, err_buf, err_cap)` and `tkm_optimize_and_bind_safe(g, err_buf, err_cap)` backed by a file-local error trap that cleans up partial graph/symbol allocations and returns diagnostic strings instead of calling `exit(1)`—100% backward compatible with existing `tkm_parse_dsl` / `tkm_optimize_and_bind`.
* **Verification (`tests/tkm_audit_engine.cu`)**:
  * Adds `test_1_20_v13_3_web_studio_and_safe_dsl` covering non-fatal DSL/optimizer error trapping and all Studio HTTP API endpoints (`GET /`, `/api/info`, `/api/ops`, `/api/formula/analyze`, `/api/graph/compile`, `/api/graph/bench`, `404`/`405`/`413`), verified alongside live end-to-end TCP/HTTP testing.

## v13.2.0 highlights

Tokamak 13.2.0 overhauls the **Custom Formula Operator Engine** and **NVRTC JIT Compilation / Execution Pipeline** for researcher ergonomics and cold-start / bandwidth efficiency:

* **Formula AST, Symbolic Auto-Diff & DAG CSE (`src/tkm_formula.h`, `src/tkm_formula.c`, `src/tkm_codegen.c`)**:
  * Replaces raw string substitution with a hash-consed expression DAG supporting constant folding, algebraic simplification, strength reduction (`pow(u, 2)` $\to$ `u*u`, `pow(u, 3)` $\to$ `u*u*u`, `1/sqrt(u)` $\to$ `rsqrtf(u)`), and new primitives `where(cond, a, b)`, `step(x)`, `sigmoid(x)`, and `rsqrt(x)`.
  * **Symbolic Auto-Differentiation**: Automatically derives `df/dx` and `df/dw` from a forward-only formula string (verified against all 22 built-in paper operators to $< 10^{-6}$ relative error).
  * **Joint Forward/Backward DAG CSE**: Hoists shared transcendentals into local `const float _t0.._tN` registers and shares subexpressions jointly across `bwd_expr` and `bwd_w_expr` for parameterized operators (`MishW`, `PSerf`, `ErfAct`, etc.).
* **Graph-Scoped DSL `defop` & Global Runtime C API (`include/tkm.h`, `src/tkm_registry.c`, `src/tkm_core.c`)**:
  * Adds `.tkm` top-level `defop Name(x[, w][, default=1.0]) = <expr>` declarations stored inside `TkmGraph` (`g->custom_ops[]`)—parsed, auto-differentiated, and frozen at graph-compile time with zero global state mutation, full thread-safety, and 100% participation in horizontal twin-branch fusion, vertical `PlasmaGroup` fusion, kernel deduplication, 128-bit vectorization, and CUDA Graph capture.
  * Adds `tkm_register_formula_op`, `tkm_reset_custom_ops`, and `tkm_graph_register_formula_op` C APIs.
* **Structural Kernel Deduplication & Inference-Only Backward Skipping (`src/tkm_core.c`, `src/tkm_codegen.c`, `src/tkm_nvrtc.cu`, `src/tkm_gpu.cu`)**:
  * Refactors `PlasmaGroup` kernel parameter naming from global `node_id` to group-local slot indices (`_s0`, `_s1`, ...), allowing structurally identical layers to share a single compiled `CUfunction` (on a 28-layer Qwen-like Transformer: **225 PlasmaGroups $\to$ 6 unique kernels, 97.3% deduplicated**, reducing generated CUDA source to **11.0 KB** infer-only / **29.2 KB** full).
  * Adds `tkm_codegen_cuda_string_ex(g, include_backward)` and `#ifndef TKM_INFER_ONLY` guards so `tkm_runtime_ignite_inference` automatically skips backward kernel NVRTC compilation and `cuModuleGetFunction` loading.
  * Upgrades `tkm_gpu_compile_nvrtc_module_ex2` to return an error status instead of calling `exit(1)` on NVRTC failure.
* **True PTX `ld.global.nc` (`__ldg` / `__ldg_u4`) & 128-bit `uint4` Vectorized Pointwise Path (`src/tkm_nvrtc.cu`, `src/tkm_codegen.c`)**:
  * Replaces placeholder `__ldg` with inline PTX `ld.global.nc.u16` / `ld.global.nc.u32` / `ld.global.nc.v4.u32` read-only cache loads.
  * Emits a 128-bit `uint4` (4×`__half2` = 8×`FP16`/`BF16`) vectorized forward path for aligned pure pointwise `PlasmaGroup`s (`C % 8 == 0`), matching `SiLU` latency on complex paper/custom operators (`Smish`, `PSerf`, `MishW`, `defop`).
* **Verification (`tests/tkm_audit_engine.cu`)**:
  * Adds `test_1_19_v13_2_custom_ops_and_jit_opt` covering all 22 paper ops auto-diff, graph-scoped `defop` isolation & GPU training, kernel deduplication, infer-only JIT, and FP16/BF16 128-bit `uint4` vectorization—all passing full `tkm_audit.exe`, `tkm.exe numcheck`, and `compute-sanitizer` (`memcheck`, `initcheck`, `synccheck`, `racecheck` — 0 errors / 0 hazards).

## v13.1.0 highlights

Tokamak 13.1.0 expands the **Formula-Defined Research Operator Registry (`src/tkm_registry.c`)** with 19 peer-reviewed activations and formal paper credits:

* **Formula Engine Math Extensions (`src/tkm_registry.c`, `src/tkm_codegen.c`, `tests/tkm_cpu_ref.c`)**:
  * Adds `erf`, `atan`, and `log1p` to both the FP64 scalar evaluator and the NVRTC CUDA C++ code generator (`erff`, `atanf`, `log1pf`).
* **19 New Zero-CUDA Formula-Defined Research Operators (`OP_USER_FLUID`, `src/tkm_registry.c`)**:
  * **Stateless / Parametric `fval` (14 ops)**: `CELU` (Barron 2017), `SELU` (Klambauer et al. 2017), `QuickGELU` (CLIP, Radford et al. 2021), `GELUExact` (Hendrycks & Gimpel 2016), `StarReLU` (MetaFormer, Yu et al. 2023), `TeLU` (Fernandez & Mali 2024), `Smish` (Wang et al. 2022), `Serf` (Nag et al. 2023), `Logish` (Zhu et al. 2021), `ISRU` / `ISRLU` (Carlile et al. 2017), `Softsign` (Bergstra et al. 2009), `ArcTan`, and `LogSigmoid`.
  * **Learnable Per-Channel `w` (`RES_PARAM_WEIGHT` + `bwd_w_expr`, 5 ops)**: `SirenW` (Sitzmann et al. 2020), `SnakeW` (log-frequency division-safe Snake, Ziyin et al. 2020 / BigVGAN 2023), `MishW` (learnable-$\beta$ Mish, Misra 2020), `ErfAct`, and `PSerf` (Biswas et al. 2021).
* **Structured Paper Credits & CLI Discovery (`include/tkm.h`, `src/main.c`, `README.MD`, `docs/SPEC_DSL.md`, `docs/CONTRIBUTING_OP.md`)**:
  * Adds `citation` metadata to `TkmOpSpec` and a new `tkm list-ops [--cited]` CLI subcommand to display all 98 registered operator specs and their source papers.
  * All 22 `OP_USER_FLUID` operators pass `tkm verify-registry`, Host & GPU `tkm numcheck`, full `tkm_audit` (Stage-A 4th-order Richardson FP64 $< 10^{-9}$ + Stage-B GPU vs CPU FP64), and `compute-sanitizer` (`memcheck`, `initcheck`, `synccheck`, `racecheck` — 0 errors).

## v13.0.1 highlights

Tokamak 13.0.1 adds **One-Shot Inference-Only Loader C APIs** and publishes **v13.0 Hardware Benchmark Leaderboards**:

* **One-Shot Inference-Only Loaders (`include/tkm.h`, `src/tkm_gpu.cu`, `docs/C_API.md`)**:
  * Adds `tkm_load_file_inference`, `tkm_load_string_inference`, and `tkm_load_buffer_inference` backed by `tkm_plan_memory_ex(g, 0)` and `tkm_runtime_ignite_inference`, skipping FP32 master weights, gradient buffers, optimizer moments, and the backward activation arena (~3x–4x lower VRAM on unquantized FP16/BF16 inference models).
  * Adds audit coverage in `tests/tkm_audit_engine.cu` (`test_1_18`) verified with `compute-sanitizer` (`memcheck`, `initcheck`, `synccheck`, `racecheck` — 0 errors).
* **v13.0 Hardware Benchmarks (`README.MD`)**:
  * Publishes RTX 3060 Laptop (`sm_86`, 6 GB VRAM, CUDA 13.3) leaderboards covering built-in `tkm.exe bench`, 1B-scale LLaMA Zero-Host-Update CUDA Graph Decode (up to **267.7 tok/s** in **584 MB VRAM** with `W4A16 + INT4 KV`, and **120.9 tok/s** / **4,919 tok/s** prefill in **1,610 MB** with native `FP16`), `FP16`/`BF16`/`FP8`/`W8A16`/`W4A16` precision matrix, `checkpoint` (-86.5% Arena VRAM), and `DiT`/`UNet` diffusion training.

## v13.0.0 highlights

Tokamak 13.0.0 delivers a **Native `BF16` Full Training & Inference Pipeline (`sm_80+`), `FP8` (`E4M3FN` / `E5M2`) Quantized Storage + `sm_89+` `cublasLt` Tensor Core GEMMs, and Single-Node Multi-GPU Pipeline & Tensor Parallelism**:

* **Native `BF16` Full Pipeline (`include/tkm.h`, `src/tkm_core.c`, `src/tkm_nvrtc.cu`, `src/tkm_gpu.cu`, `src/tkm_v12_kernels.cuh`)**:
  * Adds `TkmDType` (`TKM_DTYPE_FP16`, `TKM_DTYPE_BF16`), DSL `dtype: bf16` / `dtype: fp16`, and C APIs `tkm_graph_set_dtype`, `tkm_graph_get_dtype`, and `tkm_runtime_get_dtype`.
  * Extends the standalone NVRTC prelude (`#ifdef TKM_USE_BF16` using `cvt.rn.bf16.f32` on `sm_80+`) and `tkm_gpu_compile_nvrtc_module_ex` so all 79 Plasma Fwd/Bwd kernels natively support `BF16` with automatic SHA-256 CUBIN disk cache isolation.
  * Propagates `CUDA_R_16BF` across `cublasGemmEx`, templates `k_gqa_flash_attn_tc_{fwd,bwd_dq,bwd_dkv}` for native `__nv_bfloat16` WMMA Tensor Core execution (with `TkmWmmaActTrait` guarding `< sm_80` compilation), and extends `k_v12_spatial_attn_*`, `k_v12_mse_loss_fwd_bwd_h`, Softmax/Loss, Embedding, Diffusion, Multi-Tensor SGD/AdamW, LoRA, Safetensors/GGUF weight I/O, and audit APIs. Explicitly rejects unsupported combinations (`BF16 + KV-cache`, `BF16 + Paged KV`, `BF16 + W4A16/W8A16/MoE_FFN`, and `BF16` on `< sm_80`).
* **`FP8` (`E4M3FN` / `E5M2`) Storage, Dequantization & `sm_89+` `cublasLt` (`src/tkm_quant_moe_kernels.cu`, `src/tkm_gpu.cu`, `build.bat`, `Makefile`)**:
  * Adds `TKM_QUANT_FP8_E4M3`, `TKM_QUANT_FP8_E5M2`, DSL `quant: fp8_e4m3` / `quant: fp8_e5m2`, and `tkm_runtime_has_native_fp8_tc`.
  * Implements CUDA Graph-safe two-stage multi-block dynamic E4M3 activation quantization (`k_fp8_amax_reduce_act` + `k_fp8_quantize_act_scaled` with NaN/Inf filtering), native `sm_89+` `cublasLtMatmul` FP8 Tensor Core GEMMs (`tkm_gpu_fp8_cublaslt_gemm` with `k_fp8_apply_row_scales` epilogue), and automatic `sm_80+` tiled dequantization fallback (`k_fp8_dequant_tile`) for both `FP16` and `BF16` activations.
* **Single-Node Multi-GPU Pipeline & Tensor Parallelism (`src/tkm_multigpu.cu`, `src/tkm_gpu.cu`)**:
  * Adds an 8th modular CUDA unit (`src/tkm_multigpu.cu`), device-bound runtime ignition (`tkm_runtime_ignite_on_device`, `tkm_runtime_get_device`), and `cudaSetDevice(rt->device_id)` guards across runtime entrypoints.
  * Implements `tkm_gpu_device_count`, `tkm_gpu_can_access_peer`, `TkmPipelineEngine` (`tkm_pipeline_{create,forward,forward_tokens,uses_p2p,free}` using NVLink/PCIe `cudaMemcpyPeerAsync`, same-GPU D2D + events, or `cudaHostAllocPortable` pinned-host staging), and Tensor Parallelism collectives (`tkm_tp_allreduce_sum_f32` Row-Parallel and `tkm_tp_gather_concat_f32` Column-Parallel).

## v12.3.0 highlights

Tokamak 12.3.0 delivers **Production `tkm_serve` Hardening, Chunked Prefill, Grammar-Constrained Speculative Decoding, and Non-Destructive LoRA Merge + `.safetensors` / `.gguf` Export**:

* **Production Serving Hardening (`examples/tkm_serve.c`)**:
  * Adds `--api-key` Bearer token authentication, SSE client disconnect cancellation, Prometheus `GET /metrics` instrumentation, bounded request timeouts/queue limits, and graceful shutdown.
* **Chunked Prefill & Grammar-Constrained Speculative Decoding (`src/tkm_paged_kv.cu`, `src/tkm_kv_infer.cu`, `src/tkm_grammar.c`)**:
  * Adds `tkm_runtime_paged_prefill_chunk` to interleave long prompt prefill chunks with active decode ticks in `tkm_serve`, reducing tail decode latency under mixed workloads.
  * Adds `tkm_runtime_spec_set_step_bitmasks` and per-step grammar bitmask verification inside `k_speculative_verify_f16` so JSON/CFG-constrained generation remains lossless under speculative decoding.
* **In-Place LoRA Merge & Quantized `.safetensors` / `.gguf` Exporters (`src/tkm_lora_moe_audit.cu`, `src/tkm_safetensors.c`, `src/tkm_gguf.c`)**:
  * Adds `tkm_runtime_merge_lora` (honoring dynamic `d_lora_scale`), `tkm_save_safetensors_ex` (with optional non-destructive LoRA merge and on-the-fly `W4A16`/`W8A16` quantization), and `tkm_save_gguf` (`F16` / `F32` / `Q8_0` / `Q4_0` export).

## v12.2.0 highlights

Tokamak 12.2.0 delivers **CUDA-Graph Activation Checkpointing (Gradient Checkpointing), Feathered Tiled VAE Encode/Decode with LRU Resolution Bucket Caching, and Complete `AutoencoderKL` Encoder + Img2Img + Inpainting (`/v1/images/edits`) + Prompt Emphasis + GPU Batch Generation**:

* **CUDA-Graph Activation Checkpointing & Shared Auxiliary Save Arena (`include/tkm.h`, `src/tkm_core.c`, `src/tkm_gpu.cu`)**:
  * Adds `.tkm` DSL `checkpoint: true` and block-level `layer x N checkpoint: { ... }` / `blk checkpoint: { ... }` syntax alongside `tkm_graph_set_checkpointing` and `tkm_graph_mark_checkpoint_range`.
  * Upgrades `tkm_plan_memory_ex` with two-interval liveness coloring (`[live_birth, live_death]` + `[recomp_birth, recomp_death]`) that pins cross-block boundary and `@skip` tensors while expiring interior block activations after forward and pooling `save_xhat`/`save_istd`/`save_mask` buffers into a single shared `d_ckpt_aux_arena` (**`-78.6%` Arena VRAM** on 6-layer Transformer blocks), with deterministic stateless RNG replay inside captured `cudaGraphExec_t` backward passes.
* **Feathered Tiled VAE & LRU Resolution Bucket Runtime Cache (`examples/hf_diffusion_common.h`, `examples/hf_diffusion.c`, `examples/tkm_serve.c`)**:
  * Adds 2D raised-cosine ($C^1$ Hann) feathered `64x64`-latent (`512x512`-pixel) tiled VAE decoding and encoding (`--tiled-vae`, `--vae-tile`, `--diffusion-tiled-vae`) to unlock `1024x1024`–`2048x2048` generation on 6 GB GPUs using a single constant-VRAM tile runtime, plus a 3-slot LRU Resolution Bucket Cache (`HfDiffBucketEntry`) eliminating runtime rebuilds across aspect-ratio switches.
* **Asymmetric `Conv` Padding, `AutoencoderKL` Encoder, Img2Img, Inpainting, Prompt Weighting & Batching (`src/tkm_diffusion.cu`, `examples/hf_diffusion_common.h`, `examples/tkm_serve.c`)**:
  * Extends `OP_CONV` with asymmetric right/bottom zero-padding (`pad_r`, `pad_b`, `pad_rb=1`) to match Diffusers `DownEncoderBlock2D` stride-2 convolutions and synthesizes the full `AutoencoderKL` **VAE Encoder** (`encoder.*` + `quant_conv` + scaled Gaussian posterior).
  * Adds `tkm_runtime_sample_diffusion_ex` supporting `strength` timestep truncation (`img2img`), per-step noise-matched latent mask blending (`inpainting`), and parallel multi-sample GPU batching (`--batch N`, `n > 1`), alongside A1111/Compel `(word:1.2)` / `[word]` mean-preserving prompt emphasis, `>77`-token multi-chunk CLIP conditioning, and OpenAI `POST /v1/images/edits` (multipart & base64 JSON).

## v12.1.0 highlights

Tokamak 12.1.0 delivers **Modular CUDA Backend Architecture, Persistent SHA-256 NVRTC `CUBIN`/PTX Disk Caching, Dynamically-Scaled IR & 64-Bit Optimizer Tables, and Zero-Sync CUDA-Graph Gradient Accumulation + Device-Side LR Scheduling**:

* **Modular Zero-RDC CUDA Execution Backend (`src/tkm_*.cu`, `src/tkm_gpu_internal.cuh`)**:
  * Splits the monolithic `tkm_gpu.cu` into **7** focused compilation units (`tkm_gpu.cu`, `tkm_nvrtc.cu`, `tkm_quant_moe_kernels.cu`, `tkm_kv_infer.cu`, `tkm_paged_kv.cu`, `tkm_diffusion.cu`, `tkm_lora_moe_audit.cu`) with object-level parallel `Makefile` rules (`build/*.o`) and zero Relocatable Device Code (`-rdc=false`) register overhead.
* **Persistent SHA-256 NVRTC `CUBIN`/PTX Disk Cache (`src/tkm_nvrtc.cu`, `tkm cache-clear`)**:
  * Compiles JIT modules directly to native SASS **`CUBIN`** (`--gpu-architecture=sm_XX` via `nvrtcGetCUBIN`, with automatic PTX forward-compatibility fallback) and caches verified binaries in `.tkm_cache/*.tkmjit` (keyed by SHA-256 over source, NVRTC/driver versions, `sm_XX`, and math flags, with payload SHA-256 verification and atomic temp-file rename). Controlled via `TKM_CACHE_DIR`, `TKM_NO_CACHE=1`, `tkm cache-clear`, and `tkm_nvrtc_cache_{get_stats,reset_stats,clear}`.
* **Dynamic IR & 64-Bit Multi-Tensor Optimizer Capacity (`include/tkm.h`, `src/tkm_core.c`, `src/tkm_gpu.cu`)**:
  * Replaces fixed `nodes[4096]`, `groups[1024]`, `nstate[4096]`, and `SgdTensorList[4096]` static arrays with heap-grown vectors (`tkm_graph_{init,free,clone,alloc_node,alloc_group}`) and 64-bit `int64_t` parameter offsets, shrinking `sizeof(TkmGraph)` from `~6.5 MB` to `~112 bytes` while lifting the 4,096-node and 2B-parameter limits.
* **Zero-Sync CUDA-Graph Gradient Accumulation & In-VRAM LR Scheduler (`include/tkm.h`, `src/tkm_gpu.cu`)**:
  * Extends `optimizer:` DSL (`accum_steps=K, sched=cosine|linear|warmup, warmup=W, total_steps=T, min_lr_ratio=R`) and C API (`tkm_runtime_set_grad_accum_steps`, `tkm_runtime_set_lr_schedule`, `tkm_runtime_get_current_lr`) with 3-phase captured `cudaGraphExec_t` micro-batch accumulation (`accum_first_exec`, `accum_mid_exec`, `step_exec`), register-level $1/K$ gradient scaling + exact averaged-gradient L2 clipping, and zero-sync GPU learning-rate updates.

## v12.0.0 highlights

Tokamak 12.0.0 introduces a **Generative Diffusion & Rectified Flow-Matching Engine (`DiT` + `UNet2DConditionModel` + `AutoencoderKL` VAE Decoder)** with single-`cudaGraphExec_t` flow/diffusion training (`FP16` / `W8A16` / `W4A16` QLoRA), 4-solver zero-sync sampling (`Rectified-Flow`, `DDIM`, `Euler`, `DPM-Solver++ 2M` + `CFG`), pure-C HuggingFace Diffusers Text-to-Image CLI (`hf_diffusion`), and OpenAI `POST /v1/images/generations` in `tkm_serve`, expanding the verified operator registry to **79** operators:

* **Dual-Architecture Diffusion & Flow-Matching DSL Primitives (`include/tkm.h`, `src/tkm_v12_kernels.cuh`, `src/tkm_core.c`)**:
  * Adds **7** first-class operators with analytical `+=` backward kernels (`< 1e-9` vs FP64 4th-order FD): sinusoidal timestep Fourier projection `TimeEmbed(d, max_period, flip=false)` (`OP_TIME_EMBED`), two-pass warp/CTA-reduced spatial `GroupNorm(groups=G, eps=1e-5)` (`OP_GROUPNORM`), conditional Adaptive LayerNorm-Zero `AdaLN(eps=1e-6)` (`OP_ADALN` reading shift/scale/gate $(\gamma, \beta, \alpha)$ from fixed-address `d_cond_vec` + `d_cond_grads`), `PixelUnshuffle(r)` (`OP_PIXEL_UNSHUFFLE`), nearest-neighbor `Upsample2D(scale=r)` (`OP_UPSAMPLE2D`), multi-scale channel `Concat` (`OP_CONCAT`), and continuous terminal sink `MSELoss` (`OP_MSE_LOSS` supporting even and odd `C=3` RGB targets).
  * Extends the `.tkm` DAG compiler with `@<scope>` named skip-connection references (resolving the terminal emitted node of `<scope>` with automatic backward liveness extension), spatial broadcast `[B,H,W,C] op [B,1,1,C]` on `Add`/`Mul`, odd-channel (`C=3`) `Conv`+`Bias` execution, arbitrary even `head_dim` (`8..512`) non-causal spatial `GQA`/`CrossGQA`, and scaled IR capacities (`TKM_MAX_NODES=4096`, `TKM_MAX_TENSORS=4096`).
* **Single-`cudaGraphExec_t` Diffusion/Flow Training & Zero-Sync Multi-Solver Sampling (`src/tkm_gpu.cu`)**:
  * Adds `tkm_runtime_set_timesteps`, `tkm_runtime_set_cond_vector`, `tkm_runtime_get_cond_grads`, `tkm_runtime_step_regression`, and `tkm_runtime_step_diffusion` (fusing in-VRAM Philox4x32 noise synthesis, cosine/linear/logit-normal `q_sample` forward diffusion or Rectified-Flow interpolation, forward, `MSELoss` backward, and AdamW / QLoRA updates into one captured `cudaGraphExec_t`: **`941.7 samples/s`** on `tiny_dit_flow.tkm` and **`796.9 samples/s`** on `tiny_unet_diffusion.tkm`).
  * Adds `tkm_runtime_sample_diffusion` capturing `diff_fwd_exec` once and stepping **`Rectified-Flow`**, **`DDIM`**, **`Euler Discrete`**, or multistep **`DPM-Solver++ 2M`** entirely in GPU VRAM with Classifier-Free Guidance (`CFG`, batched `[2*B]` or sequential `low_vram` passes) and zero host-device tensor transfers between denoising steps.
* **Pure-C Diffusers Pipeline (`CLIP` + `UNet`/`DiT` + `AutoencoderKL`), PNG Writer & `/v1/images/generations` (`examples/hf_diffusion.c`, `examples/tkm_serve.c`, `src/tkm_image.c`, `src/tkm_safetensors.c`)**:
  * Extends `tkm_image` (outside `libtkm` core) with a zero-dependency RFC 1950/1951 PNG encoder (`tkm_image_save_png[_memory]`, `tkm_image_from_float_nhwc`) and extends `tkm_safetensors` with 1D `.bias[r0:r1]` slicing, `4D [O,I,1,1] <-> 2D [O,I]` `proj_in`/`proj_out` bridging, and automatic Diffusers directory shard discovery (`diffusion_pytorch_model[.fp16].safetensors`, `model[.fp16].safetensors`, `*.index.json`).
  * `hf_diffusion` and `tkm_serve` (`--diffusion <dir>`) load multi-folder HuggingFace Diffusers pipelines (`CLIP` `vocab.json`+`merges.txt` `</w>` BPE + `UNet2DConditionModel` / `DiT` + `AutoencoderKL` VAE Decoder) in pure C, generating `512x512` `stable-diffusion-v1-5` images in `6 GB` VRAM and serving OpenAI `POST /v1/images/generations` (`b64_json` PNG).

## v11.0.0 highlights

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

## v10.0.0 highlights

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

## v9.0.0 highlights

Tokamak 9.0.0 accelerates **Inference & Structured Output** and upgrades **`tkm_serve` + Public C ABI** for production multi-session serving, tool calling, and embeddings—without adding any Python, PyTorch, or external runtime dependencies:

* **Vocabulary Byte-Trie, TCO Self-Loop Pruning & Shared `TkmVocabTrie` (`include/tkm_grammar.h`, `src/tkm_grammar.c`)**:
  * Builds a flat radix Byte-Trie (`tkm_vocab_trie_build` / `tkm_vocab_trie_free`) shareable across grammars (`tkm_grammar_{from_ebnf,from_json_schema,json_object}_with_trie`) with 64-slot LRU bitmask caching, zero per-step mallocs, tail-call optimization (`gram_expand_state` avoiding stack growth on `*`/`+`), and self-loop subtree pruning (`gram_trie_dfs`), boosting `152K`-vocab `--json-schema` decode on `Qwen3-0.6B` from `16.0 tok/s` to **`174.5 tok/s`** (`10.9x` speedup).
* **Multi-Row `W4A16`/`W8A16` GEMV, Static `spec_exec` CUDA Graph & Split-KV Flash-Decoding (`src/tkm_gpu.cu`)**:
  * Adds register-broadcast multi-row quantized GEMV kernels (`2 <= rows <= 8`, `k_w4a16_multirow_gemv_fwd_h`, `k_w8a16_multirow_gemv_fwd_h`), static `spec_exec` CUDA Graph verification (`num_draft <= 7`, `M <= 8`) with device-resident `d_spec_ctrl` (reaching **`253.3 tok/s`** at `1.79 tok/step` on `Qwen3-0.6B --spec-ngram 5`), and CUDA-Graph-safe Split-KV Flash-Decoding (`k_gqa_splitkv_part_{h,q8,q4}` + `k_gqa_splitkv_reduce_h`, up to 16 splits with 1-split fast exit for `kv_len <= 128`).
* **Multi-Slot LRU `TkmKvSnapshot`s, `POST /v1/embeddings` & OpenAI Function Calling (`include/tkm.h`, `examples/tkm_serve.c`)**:
  * Adds opaque host prefix KV-Cache snapshots (`tkm_kv_snapshot_{create,free,num_tokens}`, `tkm_runtime_{save,restore}_kv_snapshot`) powering `--kv-slots` (default 4, max 16) multi-session LRU caching in `tkm_serve` with `/health` `kv_slots_used`/`kv_slots_total` reporting.
  * Adds hidden-state pooled embeddings (`tkm_runtime_hidden_dim`, `tkm_runtime_embed_tokens`, `TKM_EMBED_POOL_{LAST,MEAN}`) and `POST /v1/embeddings` (`float`/`base64`, `dimensions`, `pooling`), plus OpenAI `tools`/`tool_choice` (`none`, `auto`, `required`, forced function) with `<tools>` injection, `anyOf` JSON Schema Byte-Trie constraint, and non-streaming/SSE `tool_calls` emission.

## v8.0.0 highlights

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

## v7.2.0 highlights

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

## v7.1.0 highlights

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

## v7.0.0 highlights

Tokamak 7.0.0 brings **Group-Wise `W4A16` 4-Bit Quantized Inference & DSL-Native `LoRA / QLoRA` Fine-Tuning** with zero Python dependencies:

* **Group-Wise `W4A16` Quantized Linear Engine**:
  * Add `quant: w4a16(group=128)` globally in `.tkm` DSLs or per-node `quant=w4a16, group=...` inline, automatically quantizing transformer trunk `FC` layers (skipping weight-tied and terminal head projections unless explicitly overridden).
  * Dual execution paths: warp-cooperative fused `k_w4a16_gemv_fwd_h` inside the static `Seq = 1` `decode_exec` CUDA Graph for memory-bandwidth-bound token generation (`rows <= 4`), and `k_w4a16_dequant_to_f16` + Tensor Core `cuBLAS` GEMM for prefill and backward `dX` (`rows > 4`).
* **Native, AutoAWQ, AutoGPTQ & On-the-Fly INT4 Checkpoints (`src/tkm_safetensors.c`)**:
  * `tkm_load_safetensors` natively imports **AutoAWQ** (`I32` un-shuffle `{0,2,4,6,1,3,5,7}`), **AutoGPTQ** (`I32` `qzeros + 1` + `g_idx` row permutation), **Native Tokamak `W4A16`** (`.qweight`/`.scales`/`.qzeros`), and quantizes standard `F16`/`BF16`/`F32` HuggingFace checkpoints on the fly during load (`--quant w4a16 --group-size 128`).
* **DSL-Native `LoRA / QLoRA` & HuggingFace PEFT Adapter Interop**:
  * Add `lora: r=16, alpha=32` (or per-node `lora_r=...`, `lora_alpha=...`) to attach fused 2-way (`FC_Twin2x`) and 3-way (`FC_QKV3x`) low-rank adapters while automatically engaging `freeze_base = 1` (zero gradients and zero AdamW optimizer states for frozen 4-bit base weights, norms, and embeddings; query exact trainable bytes via `tkm_runtime_trainable_bytes`).
  * Export and reload standard HuggingFace PEFT `adapter_model.safetensors` + `adapter_config.json` via `tkm_save_lora_safetensors` / `tkm_load_lora_safetensors` (`examples/qlora_finetune.c`, `models/tiny_qlora_lm.tkm`, and `--lora <dir>` in `examples/hf_llm_chat.c`).

## v6.1.0 highlights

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

## v6.0.0 highlights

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

## v5.0.0 highlights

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

## v4.2.0 highlights

Tokamak 4.2.0 refines direct, `1x1` GEMM, WMMA, and general `im2col` convolution
backends with automatic alignment-aware dispatch.

## v4.1.0 highlights

Tokamak 4.1.0 adds a dataset-backed epoch API with automatic VRAM-resident
FP16 batches and a pinned ping-pong CUDA Graph fallback. Dataset epochs keep
batch preparation, forward, backward, SGD, and loss accumulation on the GPU
graph path, with one loss readback per epoch. Sub-warp Plasma backward groups
also use grid-stride replay with a capped backward grid to reduce L2 atomic
contention.

## v4.0.1 highlights

Tokamak 4.0.1 improves the CIFAR-10 example with unbiased PCG32
Fisher-Yates epoch shuffling and tuned Nesterov SGD learning-rate warmup and
cosine decay. It also preserves full `32x32` stage-1 resolution in
`resnet_cifar10.tkm`, cleans NVRTC unused-variable codegen warnings, and
documents `AvgPool` as a `half2`-kernel operator requiring even channels.

## v4.0.0 highlights

Tokamak 4.0.0 is a breaking release that extends the fused zero-shared-memory
coordinate augmentation pipeline from grayscale MNIST inputs to RGB natural
images. It adds reflective borders, ordered RGB register augmentations, a
CIFAR-10 ResNet example, and exact `AvgPool` runtime dispatch. Existing model
DSLs remain source-compatible except where the new even-channel pooling and
three-channel color-augmentation constraints apply.

## v3.0.0 highlights

Tokamak 3.0.0 adds an explicit inference runtime alongside the existing training
runtime. The `run` command now selects a mode automatically based on whether
the graph contains a loss sink, while `--train`, `--inference`, and the `--infer`
alias let callers override that choice. Inference runs use the tensor-output
path without allocating training/backward state; embedding applications can use
`tkm_runtime_ignite_inference` for the same lower-level behavior. See
[docs/C_API.md](docs/C_API.md) for the runtime lifecycle and ABI details.
