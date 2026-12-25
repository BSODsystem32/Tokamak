# Tokamak Command-Line & Application Guide

Complete reference for `tkm` / `tkm.exe`, `tkm_audit`, and the zero-Python C ABI example binaries (`hf_llm_chat`, `hf_vlm_chat`, `hf_whisper_asr`, `hf_diffusion`, `tkm_serve`, `tiny_llm_train`, `tiny_diffusion_train`, `qlora_finetune`, `align_finetune`, `mnist_idx`, `cifar10_bin`).

---

## 1. Verification & Inspection (`tkm_audit`, `numcheck`, `inspect`, `demo`, `studio`)

### Decoupled Two-Tier Audit (`tkm_audit`) & CR Safety Gate
Validates `.cu`/NVRTC kernel parallelization, shared-memory reductions, compiler fusion equivalence, `cuGraphKernelNodeGetParams` bindings, dynamic `sm_count` dispatch sweeps, multi-SM NVRTC SASS zero-spill, and KV/Paged-KV sub-graph parity independently of calculus (Layer 1), followed by GPU-vs-FP64 ground-truth comparisons, algebraic invariants, and extreme boundary stress tests (Layer 2):

```bash
tkm_audit.exe --verbose              # Run all tiers (-v is an alias for --verbose)
tkm_audit.exe --list                 # List all audit case IDs and tags
tkm_audit.exe -f conv1d              # Filter cases by ID, name, or tag (case-insensitive)
tkm_audit.exe -f spill --all-archs   # Run NVRTC SASS zero-spill across all supported SM archs
tkm_audit.exe --sanitizer-fast       # Compact high-density GPU boundary target for compute-sanitizer
tkm_audit.exe --jobs 8               # Parallel Layer-2 CPU FP64 worker threads (auto-detected by default)
tkm_audit.exe --layer1               # Run Layer 1 (engine/arena/NVRTC/Graph/CR guards) only
tkm_audit.exe --layer2               # Run Layer 2 (FP64/GPU math & codecs) only
tkm_audit.exe --strict-ieee          # Strict IEEE-754 tolerances
tkm_audit.exe --latest --verbose     # Run latest release feature audits only
tkm_audit.exe --headless             # Force CPU/NVRTC headless CI mode
```

On headless CI machines without a physical GPU, `tkm_audit` automatically runs static arena/ABI verification, real in-memory NVRTC PTX compilation, and 4th-order Richardson FP64 calculus self-verification (`< 1e-9` relative error).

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

### Local Web Studio (`studio`)
Start the embedded zero-dependency pure-C HTTP Web Studio (no Qt, no Electron, no Python/Node) to build visual DAGs bidirectionally with `.tkm`, plot custom `defop` formulas, run 4th-order Richardson gradchecks, inspect `PlasmaGroup` fusion / deduplication / generated CUDA, and benchmark models live on GPU:

```bash
tkm.exe studio --port 8080 --open
# On a headless remote GPU server (bind 127.0.0.1 for SSH tunnel, or 0.0.0.0 for LAN):
./tkm studio --host 127.0.0.1 --port 8080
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

## 5. Pure-C OpenAI-Compatible Server (`tkm_serve`)

Supports `/health`, `/v1/models`, `/v1/chat/completions` (SSE streaming, prefix KV reuse, hot LoRA swap, `tools`/`tool_choice`, `json_schema`, Vision Base64 `image_url`), `/v1/embeddings`, `/v1/audio/transcriptions`, `/v1/images/generations`, and `/v1/images/edits`:

```bash
# Multi-slot LLM serving with hot LoRA & prefix cache
tkm_serve.exe --model-dir ./Qwen3-0.6B --quant w4a16 --kv-quant int8 --no-think --lora-named custom=./qwen3_lora --kv-slots 4 --port 8080

# Continuous batching with Block-Table Paged KV-Cache & CoW prefix sharing
tkm_serve.exe --model ./SmolLM2-135M-Instruct-Q8_0.gguf --quant w8a16 --group-size 32 --kv-quant int8 --paged-kv --max-batch 8 --kv-blocks 256 --port 18091

# Vision, Whisper ASR, and Diffusion endpoints
tkm_serve.exe --model-dir ./SmolVLM-256M-Instruct --quant w4a16 --port 8080
tkm_serve.exe --whisper ./whisper-tiny --port 18092
tkm_serve.exe --diffusion ./tiny-sd --diffusion-tiled-vae --port 18093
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

## 6. External C ABI Caller Example (`mnist_idx`)

`examples/mnist_idx.c` is a standalone host application that includes only `include/tkm.h` (no CUDA headers) and trains `models/resnet_mnist.tkm` on uncompressed MNIST IDX files:

```bash
mnist_idx train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte [batch=64] [epochs=1]
```

With batch size 1024 and 30 epochs, one run reported train loss `0.1206` and test accuracy `9846/10000 (98.46%)` (observed result, not a guarantee). See [docs/C_API.md](C_API.md) for SDK linking and deployment details.
