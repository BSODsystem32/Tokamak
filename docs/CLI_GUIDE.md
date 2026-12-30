# Tokamak Command-Line & Application Guide

Complete reference for `tkm` / `tkm.exe`, `tkm_audit`, and the zero-Python C ABI example binaries (`hf_llm_chat`, `hf_vlm_chat`, `hf_whisper_asr`, `hf_diffusion`, `tkm_serve`, `tiny_llm_train`, `tiny_diffusion_train`, `qlora_finetune`, `align_finetune`, `mnist_idx`, `cifar10_bin`).

---

## 1. Verification & Inspection (`doctor`, `tkm_audit`, `numcheck`, `inspect`, `demo`, `studio`)

### Environment Diagnostics & Version (`doctor`, `--version`, `--help`)
Check GPU model, compute capability (`sm_XX`), SM count, VRAM, CUDA driver/runtime/NVRTC versions, and persistent CUBIN cache health before running workloads or filing issues:

```bash
tkm --version            # Print Tokamak version (e.g. Tokamak v14.6.0)
tkm --help               # Show CLI usage summary
tkm doctor               # Human-readable GPU / CUDA / NVRTC / cache diagnostic report
tkm doctor --json        # Machine-readable JSON output for CI & cluster health scripts
```

### Decoupled Two-Tier Audit (`tkm_audit`) & CR Safety Gate
Validates `.cu`/NVRTC kernel parallelization, shared-memory reductions, compiler fusion equivalence, `cuGraphKernelNodeGetParams` bindings, dynamic `sm_count` dispatch sweeps, multi-SM NVRTC SASS zero-spill, and KV/Paged-KV sub-graph parity independently of calculus (Layer 1), followed by GPU-vs-FP64 ground-truth comparisons, algebraic invariants, and extreme boundary stress tests (Layer 2):

```bash
tkm_audit.exe --verbose              # Run all tiers (-v is an alias for --verbose)
tkm_audit.exe --list                 # List available IDs and descriptions
tkm_audit.exe --plan --tag kv        # Inspect metadata without executing cases
tkm_audit.exe --case L1.2            # Run one exact ID
tkm_audit.exe --quick                # Run the short smoke suite
tkm_audit.exe --self-test            # Validate the registry and host controls without querying a GPU
tkm_audit.exe -f conv1d              # Filter cases by ID, name, or tag (case-insensitive)
tkm_audit.exe -f spill --all-archs   # Run NVRTC SASS zero-spill across all supported SM archs
tkm_audit.exe --sanitizer-fast       # Compact high-density GPU boundary target for compute-sanitizer
tkm_audit.exe --jobs 8               # Upper bound for PTX and spill workers (1-64)
tkm_audit.exe --layer1               # Run Layer 1 (engine/arena/NVRTC/Graph/CR guards) only
tkm_audit.exe --layer2               # Run Layer 2 (FP64/GPU math & codecs) only
tkm_audit.exe --strict-ieee          # Omit NVRTC --use_fast_math for audit compilations
tkm_audit.exe --benchmark            # Correctness + GPU timings (L1.23, L1.23b, L1.23c)
tkm_audit.exe --benchmark --case L1.23c
tkm_audit.exe --latest --verbose     # Run latest release feature audits only (requires GPU)
tkm_audit.exe --headless             # Force CPU/NVRTC headless CI mode
```

L1.0 prepares graph, arena, signature and source data serially. L1.0 and
L1.25 share a bounded compiler queue. Each job owns its NVRTC program.
Results are collected in descriptor order after joining the workers.
Use `--jobs 1` for serial execution. The default is at most eight workers.
`--compile-memory-mb N` limits admission using 256 MiB per worker (default
2048, range 256–16384). This is a scheduling estimate. Actual peak memory
depends on the compiler and the input. A failed thread start reduces the
worker count. The calling thread also consumes jobs. Use `--plan` for the
effective limit and `--verbose` for actual worker and job counts.
Run `python tests/test_audit_scheduler.py` to compare serial and parallel
coverage and check memory limits.

For a single GPU verification round, use
`tkm_audit --verify-round --verbose --json results`. The runner stops on the
first failing pass. It requires a GPU, runs the default suite, repeats Layer 1
with strict NVRTC math and ends with headless all-arch coverage. Each pass
starts with fresh fixtures and writes a separate new file
(`results.gpu.json`, `results.strict.json`, `results.headless.json`).
Use a new prefix. A failed round can leave earlier reports in place.
Check the process exit code and all three summaries. Existing single-suite
commands, static spill checks and Compute Sanitizer remain independent.

Only successful L1.0 PTX and L1.25 per-SM CUBIN checks can be reused.
The in-memory key compares the complete source including standalone prelude,
virtual file name, Toolkit and NVRTC versions, dtype, math, output kind and
ordered options including the architecture. Each new CUBIN requires the
normal verbose spill evidence. Controls, runtime compilation and GPU tests
always run. No proof survives process exit. The `nvrtc` case object reports
`requested`, freshly `verified` and `reused` counts. Standalone reproduction
commands check the case independently.

Use `--independent` with `--verify-round` to bypass reuse. The round accepts
`--jobs`, `--compile-memory-mb`, `--verbose`, `--fail-on-skip`, `--json PREFIX`
and optional `--case` for L1.0, L1.25 (including its children) or L1.27.
A selected case only verifies that subset. Run
`python tests/test_audit_round.py --gpu` for the paired regression.

Each execution gets a fresh fixture directory under the system temporary
directory. Set `TKM_AUDIT_TMPDIR` to an existing writable parent to override
the location. Relative report paths resolve in the original caller directory,
including on failed setup. Listing and planning do not create fixtures.
An unexpected leftover fails cleanup and prints the directory for inspection.
The command exits with a failure even if all cases passed. JSON and JSONL
set `passed` to false and add `cleanup_failed: true` to the summary.
JUnit adds one `audit.workspace_cleanup` error and preserves each case's
original result. If the original directory cannot be restored, the audit
refuses to write a report from the private directory.

The audit uses a private Tokamak JIT cache, ignoring the caller's
`TKM_CACHE_DIR`. L1.15 uses its own cold/warm pair even with `TKM_NO_CACHE=1`.
L1.40 isolates its target images from both caches and respects disabled
caching, as do other ordinary cases. The audit leaves the CUDA driver
cache settings and normal application behavior unchanged. Run `python tests/test_audit_workspace.py`
with optional `--gpu` to verify isolation and cleanup.

Choose at most one suite from `--layer1`, `--layer2`, `--latest`, `--quick`, `--benchmark`, `--sanitizer-fast` and `--sanitizer-profile NAME`.

A named profile selects exact GPU cases and requires complete coverage.
Use `--plan` to inspect it. Other suites, selectors, `--subcases`, `--auto`,
`--headless` and `--all-archs` are incompatible. Reports give an individual
replay command for each selected case. The default four-tool gate keeps
its fast L1.24 and L1.24b selection.

| Profile | Coverage |
| --- | --- |
| `attention` | L1.23c FA2 parity on SM80+ |
| `kv` | L1.38, L1.38b, L1.38c and L1.39 long, paged and unsupported layouts |
| `fusion` | L1.1b, L1.31 and L1.33 QKNorm and fused projection boundaries |
| `quant` | L1.23b W4A16 split-K |
| `moe` | L1.12.QuantMoE, L1.12.MoEKV and L1.12.GroupedMoE |

Run under Compute Sanitizer explicitly. For example, on Windows use
`compute-sanitizer --tool memcheck --error-exitcode 1 .\tkm_audit.exe --sanitizer-profile kv`.
On Linux replace the executable path with `./tkm_audit`. Repeat with
`initcheck`, `synccheck` and `racecheck` as appropriate. Invoking a profile
alone checks its cases without instrumentation.

Run `python tests/test_audit_controls.py` to verify deliberate failures
in isolated subprocesses, including `--self-test --inject NAME` probes.
Each probe must exit nonzero for the expected reason. L1.28 also checks
the stage and rule for each invalid DSL. Add `--gpu` to exercise the five
profiles and validate their reports. On older GPUs the test requires
`attention` to fail with an explicit unsupported SM skip.

`--verbose` prints diagnostics without adding timed iterations. Only
`--benchmark` requests CUDA event timings. This suite needs a GPU (sm_80+
for L1.23c). Ordinary runs still check Whisper outputs, GEMV and FA2 parity,
and exercise the Studio benchmark endpoint as an API contract.

The legacy Strict IEEE-754 banner means audit-controlled NVRTC compilations
omit `--use_fast_math`. Direct runtime checks include training, inference
and explicit device placement. Static kernels, library calls and tests of
public loader or Studio defaults keep their own math settings. This option
does not change test tolerances, disable FMA or guarantee IEEE conformance.

Use one selector. `--case` and `--tag` require an exact case-sensitive ID or tag
in the active suite. A missing exact match fails even during listing.
`-f` keeps its case-insensitive substring behavior and permits an empty listing.
Supply at most one worker count. Unknown options, invalid values and conflicting
modes exit with code 2 before CUDA initialization.
Executing zero cases fails.

Use `--subcases --case L2.math` to list child IDs in GPU mode, or add
`--headless` for host-only math. `--case L2.2` runs the identity group,
`--case L2.2.RMSNorm` runs just one identity and `--case L2.8.WeightedBwd`
runs the signed-gradient check. Other examples include `L1.18.Loader`,
`L1.31.QKNorm.PartialWarp` and `L1.25.QKNorm`. Each child uses its owner's
setup and counts as one selected case. A selected child that is never reached
is an error. Normal suites, tags, substring searches and `--list` retain
top-level counts. A spill subcase does not certify the complete matrix.

Use `--headless --case L2.Host.FD64 --verbose` for the operator inventory.
The rows count passing sampled graphs per registry entry. A standalone
case checks one live operator. Composite membership alone does not establish
individual gradient correctness. Metadata, coordinate transforms and entries
absent from the sampled graphs are counted separately. The inventory excludes
specialized endpoint tests. Run `python tests/test_audit_operators.py --table`
after building both executables to compare names with `tkm list-ops` and
print a Markdown table. The legacy headless `-f 98-Op` filter still selects
L2.math. The number in that filter does not measure coverage.

Use `--require-gpu --case L2.Coord --verbose` for a separate FP16 training
and evaluation check. A scalar CPU reference uses the same seeded integer
streams and evaluates the mappings, normalized bilinear sampling and pixel
operations in double. Fixtures exercise each registered coordinate operator
(including reflected shifts), RGB fusion, mono input and a group split.
They check replay, seed variation, evaluation bypass and the runtime's
gradient policy. Gradients stop at image input and pass through between
groups. This check does not estimate mathematical derivatives of random
transforms. Run `python tests/test_audit_operators.py --gpu` to compare
the exercised names with the registry.

Write a new results file with one of the following options. Existing files
are protected. Report creation or write errors fail the command. Use a
distinct path for each invocation and check the process exit code.

```powershell
tkm_audit.exe --headless --quick --jsonl quick.jsonl
tkm_audit.exe --require-gpu --case L1.31.QKNorm.PartialWarp --json qknorm.json
tkm_audit.exe --require-gpu --fail-on-skip --junit audit.xml
```

JSON has a `cases` array and a versioned `summary`. JSONL stores those case
objects followed by the summary object. Require the final summary and
`passed=true`. Results are emitted at process exit, including handled setup
failures. An abrupt crash can leave no usable file. The first diagnostic
and coverage notes are bounded ASCII previews. Keep the console log for
additional failures. JUnit maps incomplete coverage to skipped tests, or
failures when coverage is required or no cases executed.

Use `reproduce` with the same binary, driver and visible devices. It selects
the recorded mode and case, narrowed to a child when known. A non-null
`spill` object records JIT diagnostics. L1.27 deliberately spills in its
negative control. Its byte counts are expected, separate from L1.25.
`primary_sm` describes visible device 0. Input metadata covers the shared
fixed-seed forward/backward helper (batch x height x width x channels).
Unknown values and mixed successful inputs use null.

`stage_wall_ms` measures host wall time in instrumented paths. Compile
includes DSL initialization and parallel spill compilation. GPU includes
the synchronized forward/backward helper and transfers. CPU reference
covers forward/backward evaluations. I/O covers security fixture writes.
Untimed paths remain unattributed and unobserved stages are null. Use GPU
events for kernel timing. These intervals do not measure device occupancy.

`--plan` shows capabilities, tags and approximate cost classes for the selected
cases without running them. Cost classes use one RTX 3060 Laptop GPU baseline
(low below 100 ms, medium below 1 s, high otherwise). Headless execution and
cache state can change these costs. Use `--quick` only for smoke testing.
Add new descriptors in `tests/audit_cases.def` and extend the independent
inventory in `tests/audit_contract.py`.

The default `--auto` mode selects hardware when a device is available and
headless coverage when the device list is empty. A failed CUDA probe reports
the runtime error and stops. Use `--headless` on hosts without a usable
driver. Both hardware gates pass `--require-gpu` so a missing device cannot
silently reduce coverage.

`SKIP` means an entire case was unsupported. `PARTIAL` means the case
ran but missed a subcheck, such as a real cross-device collective on a
single GPU or a missing native or lower NVRTC target in `L1.40`.
Skipped cases do not count as executed. `--fail-on-skip` rejects both
statuses. An execution with no completed cases always fails.

On headless CI machines without a physical GPU, `tkm_audit` automatically runs static arena/ABI verification, real in-memory NVRTC PTX compilation, and 4th-order Richardson FP64 calculus self-verification (`< 1e-9` relative error).

`--latest` and `--sanitizer-fast` require a visible CUDA GPU, including with `--list`. Both return a nonzero status with `--headless` or when no GPU is available. An execution that runs zero cases fails.

For a single-command pre-PR verification (incremental core build, static 2D `__shared__` bank-conflict lint, `tkm verify-registry`, full `tkm_audit`, and 4-tool `compute-sanitizer --error-exitcode 1` on `--sanitizer-fast`), run:

```bash
# Linux (add MULTI_SM=1 to also run the cross-arch .cu PTXAS zero-spill sweep)
make gate
sh scripts/check_spills.sh           # Static SMEM lint + Multi-SM .cu zero-spill sweep (--strict for zero-exception)

# Windows (set $env:MULTI_SM="1" to also run the 7-SM .cu PTXAS zero-spill sweep)
.\build.bat gate
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\check_spills.ps1
```

### Finite-Difference Calculus Check (`numcheck`)
Mathematically audits analytical CUDA gradients against coherent directional finite-difference secant limits on exact FP16 steps:

```bash
tkm.exe numcheck
tkm.exe numcheck --headless      # CPU-only FP64 Richardson check (no GPU required)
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

### Local & Remote Web Studio (`studio`)
Start the embedded zero-dependency pure-C HTTP Web Studio (no Qt, no Electron, no Python/Node) to build visual DAGs bidirectionally with `.tkm`, open/drag-drop `.tkm` files, export `.tkm` / generated `.cu` / `arena.json`, plot custom `defop` formulas, run 4th-order Richardson gradchecks, and benchmark models live on GPU:

```bash
# Local workstation
tkm studio --port 8080 --open

# Headless remote GPU server (prints ready-to-copy SSH port-forwarding command)
tkm studio --host 127.0.0.1 --port 8080

# Shared node or LAN exposure (prefer TKM_STUDIO_TOKEN env var over --token to keep secret out of `ps`)
TKM_STUDIO_TOKEN="change-me" tkm studio --host 0.0.0.0 --port 8080
```

### Inspect, Export CUDA Source & Arena Map
```bash
# Inspect graph fusion, arena planning, and emit generated NVRTC CUDA C++ + Arena offset JSON
tkm.exe inspect models/exotic_llama.tkm --batch 32 --emit generated_llama.cu --emit-arena arena_map.json
tkm.exe inspect models/llama3_style.tkm --batch 1 --inference --emit-arena -

# Run training or inference (defaults: --batch 64, --steps 100, --lr 1e-3; mode auto-detects from loss sink)
tkm.exe run models/llama3_style.tkm --batch 1 --steps 1 --inference
tkm.exe run models/resnet_mnist.tkm --batch 64 --steps 100 --train --lr 1e-3 --save weights.bin
# Optional weight I/O flags for `run`: --load <w.bin>, --save <w.bin>, --load-st <w.safetensors>, --save-st <w.safetensors>

# End-to-end synthetic CNN+Twin-Branch training & checkpoint verification
tkm.exe demo

# Hardware benchmarks (single suite or full suite across reference models)
tkm.exe bench
tkm.exe bench-all

# Registry & persistent CUBIN/PTX cache utilities
tkm.exe verify-registry
tkm.exe list-ops                 # List all registered operators (add --cited for paper references)
tkm.exe list-ops --cited
tkm.exe cache-clear              # Clear default persistent NVRTC CUBIN cache (or pass [dir])
```

> **LLaMA 3 8B-Style Decoder (`models/llama3_style.tkm`)**: Describes 32 layers, 4096 hidden width, 32Q/8KV heads (`d=128`), 14336 SwiGLU FFN, and 128256 logits. For token inputs, use `input: tokens 1xSeq` + `Embedding(vocab, dim)` + `FC(vocab, tie=emb, bias=false)`, load `.safetensors` with `TKM_ST_TRANSPOSE_2D` and `TKM_ST_PERMUTE_ROPE_SPLIT_HALF`, and enable KV-cache generation via `tkm_runtime_enable_kv_cache`, `tkm_runtime_prefill_tokens`, and `tkm_runtime_decode_step_token`.

---

## 2. Pure-C LLM Inference, Quantization, Speculative Decoding & Structured JSON

Run any downloaded single-shard or multi-shard (`model.safetensors.index.json`) HuggingFace Llama / Qwen2.5 / Qwen3 / SmolLM2 / Gemma-2 / Phi-3 directory (`config.json`, `tokenizer.json`, `.safetensors`), pre-quantized **AutoAWQ** / **AutoGPTQ**, or single-file **`.gguf`** directly in pure C:

```bash
# Single-shot or interactive multi-turn REPL (omit --prompt; commands: /reset, /think, /nothink, /quit)
hf_llm_chat.exe --model-dir ./Qwen2.5-0.5B-Instruct --prompt "Explain CUDA Graphs briefly." --max-tokens 200

# On-the-fly W4A16 + INT8 KV-Cache + Draft-Target or N-gram speculative decoding
hf_llm_chat.exe --model-dir ./Qwen3-1.7B --quant w4a16 --kv-quant int8 --no-think --prompt "Explain CUDA Graphs."
hf_llm_chat.exe --model-dir ./Qwen3-1.7B --quant w4a16 --kv-quant int8 --draft-model ./Qwen3-0.6B --draft-quant w4a16 --spec-k 5 --no-think --prompt "Explain CUDA Graphs."
hf_llm_chat.exe --model-dir ./Qwen3-1.7B --quant w4a16 --kv-quant int8 --spec-ngram 5 --no-think --prompt "Rewrite struct Config..."

# Standalone Byte-Trie schema-constrained JSON / EBNF output
hf_llm_chat.exe --model-dir ./Qwen3-1.7B --quant w4a16 --kv-quant int8 --no-think --temp 0 --json-schema ./schema.json --prompt "Describe Tokamak."

# Single-file .gguf inference (zero conversion)
hf_llm_chat.exe --model ./Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --quant w4a16 --kv-quant int8 --prompt "Explain C pointers."
hf_llm_chat.exe --model ./Qwen3-0.6B-Q8_0.gguf --quant w8a16 --group-size 32 --kv-quant int8 --no-think --prompt "Explain Sparse MoE."

# Sparse MoE with 2-stream double-buffered Pinned Host RAM expert offloading
hf_llm_chat.exe --model ./Qwen2-MoE.gguf --quant w4a16 --moe-offload --prompt "Explain Expert Offloading."
```

---

## 3. Pre-Training, QLoRA Fine-Tuning & Single-Base Alignment (`DPO` / `SimPO` / `GRPO`)

```bash
# 4-layer Tiny-Llama pre-training, checkpointing (.safetensors), and live generation
tiny_llm_train.exe --steps 100 --batch 8 --save tiny_ckpt.safetensors --prompt "TOKAMAK "
tiny_llm_train.exe --resume tiny_ckpt.safetensors --eval-only --batch 1 --prompt "TOKAMAK "

# W4A16 + W8A16 Emb + LoRA fine-tuning (chunked SoftmaxCE) + PEFT export & reload
qlora_finetune.exe --model-dir ./Qwen3-0.6B --emb-quant w8a16 --seq 256 --steps 15 --out-dir ./qwen3_lora
hf_llm_chat.exe --model-dir ./Qwen3-0.6B --quant w4a16 --emb-quant w8a16 --kv-quant int8 --lora ./qwen3_lora --no-think --prompt "Explain CUDA Graphs."

# Single-base DPO, reference-free SimPO, and live online GRPO alignment (+ PEFT export)
align_finetune.exe --model ./Qwen3-0.6B --algo dpo --steps 12 --lr 5e-4 --out ./dpo_out
align_finetune.exe --model ./Qwen3-0.6B --algo simpo --steps 12 --lr 5e-4 --beta 2.0 --gamma 0.5 --out ./simpo_out
align_finetune.exe --model ./Qwen3-0.6B --algo grpo --data ./prompts.jsonl --group 4 --max-new 24 --out ./grpo_out
align_finetune.exe --model ./Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --algo dpo --steps 8 --seq 96 --out ./gguf_dpo_lora

# DSL-native Sparse MoE & Hybrid Conv1D + GatedDeltaNet + SharedMoE + GQA training
tkm.exe run models/tiny_moe_lm.tkm --batch 16 --steps 50
tkm.exe run models/tiny_hybrid_ssm.tkm --batch 16 --steps 50
```

---

## 4. Multimodal Vision (`VLM`), Speech (`Whisper ASR`) & Diffusion (`DiT` / `UNet` / `SD`)

### Multimodal Vision-Language Models (`hf_vlm_chat` & VLM Fine-Tuning)
```bash
# Pure-C Multimodal VLM inference (PNG, Baseline JPEG, BMP, PPM/PGM; HF or GGUF+mmproj)
hf_vlm_chat.exe --model ./SmolVLM-256M-Instruct --image ./scene.png --quant fp16 --prompt "Describe the colors in this image."
hf_vlm_chat.exe --model ./SmolVLM-256M-Instruct --image ./scene.jpg --quant w4a16 --json --prompt "Return JSON colors."
hf_vlm_chat.exe --model ./llava-llama3.gguf --mmproj ./mmproj-model-f16.gguf --image assets/logo.png --prompt "Describe this logo."

# Multimodal VLM SFT & VLM-DPO fine-tuning + PEFT adapter reload
align_finetune.exe --model ./SmolVLM-256M-Instruct --image assets/logo.png --algo sft --steps 8 --seq 192 --out ./vlm_sft_lora
align_finetune.exe --model ./SmolVLM-256M-Instruct --image assets/logo.png --algo dpo --steps 8 --seq 192 --out ./vlm_dpo_lora
hf_vlm_chat.exe --model ./SmolVLM-256M-Instruct --image assets/logo.png --quant w4a16 --lora ./vlm_dpo_lora --prompt "Describe this image."
```

### Pure-C OpenAI Whisper Speech-to-Text (`hf_whisper_asr`)
```bash
hf_whisper_asr.exe --model ./whisper-tiny --audio ./jfk.wav --lang en --quant w8a16 --kv-quant int8
```

### Generative Diffusion, Flow-Matching, Img2Img, Inpainting & Tiled VAE
```bash
# Class-conditioned Rectified-Flow DiT / UNet training + PNG grid sampling
tiny_diffusion_train.exe --arch dit --steps 600 --sample-steps 25 --cfg 2.5 --out dit_samples.png
tiny_diffusion_train.exe --arch unet --steps 600 --sample-steps 25 --cfg 2.5 --out unet_samples.png

# Pure-C HuggingFace Diffusers Text2Img, Img2Img, Inpainting, Prompt Weighting & Feathered Tiled VAE
hf_diffusion.exe --model ./tiny-sd --prompt "a (glowing:1.3) tokamak plasma torus" --steps 20 --cfg 7.5 --scheduler dpm++ --size 1024x1024 --tiled-vae --low-vram --out out.png
hf_diffusion.exe --model ./tiny-sd --init-image input.png --mask mask.png --strength 0.75 --batch 2 --prompt "futuristic reactor core" --out edit.png
```

---

## 5. Pure-C OpenAI-Compatible Server (`tkm_serve`) & Cluster Deployment

Supports unauthenticated Kubernetes probes (`/livez`, `/readyz`, `/health`), `/metrics`, `/v1/models`, `/v1/chat/completions` (SSE streaming, prefix KV reuse, hot LoRA swap, `tools`/`tool_choice`, `json_schema`, Vision Base64 `image_url`), `/v1/embeddings`, `/v1/audio/transcriptions`, `/v1/images/generations`, and `/v1/images/edits`:

```bash
# Print server version or help
tkm_serve --version

# Multi-slot LLM serving with hot LoRA & prefix cache
tkm_serve --model-dir ./Qwen3-0.6B --quant w4a16 --kv-quant int8 --no-think --lora-named custom=./qwen3_lora --kv-slots 4 --port 8080

# Continuous batching with Block-Table Paged KV-Cache & CoW prefix sharing (via env vars; CLI flags override)
TKM_MODEL_DIR=./SmolLM2-135M-Instruct-Q8_0.gguf TKM_HOST=0.0.0.0 TKM_PORT=8080 TKM_API_KEY="change-me" \
  tkm_serve --quant w8a16 --group-size 32 --kv-quant int8 --paged-kv --max-batch 8 --kv-blocks 256

# Security notes: image_url accepts only data: URLs by default; set TKM_ALLOW_LOCAL_IMAGES=1 to also allow
# local file:// or plain paths (UNC paths are always rejected). --host must be a valid IPv4 literal (no fallback
# to 0.0.0.0), --max-seq must be >= 16, and no CORS headers are emitted (same-origin / reverse-proxy only).

# Vision, Whisper ASR, and Diffusion endpoints
tkm_serve --model-dir ./SmolVLM-256M-Instruct --quant w4a16 --port 8080
tkm_serve --whisper ./whisper-tiny --port 18092
tkm_serve --diffusion ./tiny-sd --diffusion-tiled-vae --port 18093
```

**Container & systemd Deployment**:
```bash
# Build & run multi-stage CUDA 12.6.3 container (includes /livez HEALTHCHECK)
docker build -f deploy/Dockerfile -t tokamak:latest .
docker run --gpus all -p 8080:8080 -e TKM_API_KEY="change-me" \
  -v /path/to/model:/models/model:ro tokamak:latest --model-dir /models/model --paged-kv

# Systemd unit template for Linux GPU servers: see deploy/tokamak-serve.service
```

Example API calls:
```bash
# Pooled embeddings
curl http://127.0.0.1:8080/v1/embeddings -H "Content-Type: application/json" \
  -d '{"model":"qwen3","pooling":"mean","dimensions":256,"encoding_format":"base64","input":"Tokamak pure C embeddings"}'

# Whisper transcription
curl http://127.0.0.1:18092/v1/audio/transcriptions -F "file=@jfk.wav" -F "model=whisper-1" -F "response_format=verbose_json"

# Diffusion generation & inpainting edit
curl http://127.0.0.1:18093/v1/images/generations -H "Content-Type: application/json" \
  -d '{"prompt":"a (glowing:1.2) tokamak torus","size":"512x512","n":2,"steps":20}'
curl http://127.0.0.1:18093/v1/images/edits -F image=@input.png -F mask=@mask.png -F prompt="neon plasma rings" -F strength=0.8
```

---

## 6. External C ABI Caller Examples (`sdk_minimal`, `mnist_idx`) & SDK Install

`examples/sdk_minimal.c` demonstrates zero-runtime-lock-in AOT compilation (`.tkm` → standalone generated `.cu` + static Arena JSON) with only `#include "tkm.h"` (no CUDA headers):

```bash
# Install binaries, libtkm.so/libtkm.a, include/tkm.h, tokamak.pc, and TokamakConfig.cmake (Linux)
sudo make install PREFIX=/usr/local

# Link external Pure-C caller via pkg-config (or use CMake find_package(Tokamak REQUIRED))
cc examples/sdk_minimal.c $(pkg-config --cflags --libs tokamak) -o sdk_minimal
./sdk_minimal models/tiny_llama_lm.tkm --batch 2 --infer --out-cu out.cu --out-json arena.json
```

`examples/mnist_idx.c` is a standalone host application that includes only `include/tkm.h` (no CUDA headers) and trains `models/resnet_mnist.tkm` on uncompressed MNIST IDX files:

```bash
mnist_idx train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte [batch=64] [epochs=1]
```

With batch size 1024 and 30 epochs, one run reported train loss `0.1206` and test accuracy `9846/10000 (98.46%)` (observed result, not a guarantee). See [docs/C_API.md](C_API.md) for SDK linking and deployment details.
