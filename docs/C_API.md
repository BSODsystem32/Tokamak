# Tokamak C ABI and Host Integration Guide

This document is the reference for embedding Tokamak from C, C++, or another
FFI-capable host language. The public declarations are in
[`include/tkm.h`](../include/tkm.h). `examples/mnist_idx.c` is a runnable
example, but it is not the API contract; the sections below define ownership,
buffer sizes, callback rules, return values, and lifecycle requirements.

## 1. ABI scope

Tokamak exposes two layers:

1. **Graph/compiler APIs** operate on the public `TkmGraph` IR and are useful
   for applications that build or inspect graphs themselves.
2. **Runtime APIs** expose the normal embedding path: load a `.tkm` DSL,
   provide host input buffers, run training or inference, and save/load
   weights.

The ABI uses C linkage when included from C++, and does not expose CUDA types
in `tkm.h`. Host applications pass ordinary CPU pointers. Device allocation,
NVRTC compilation, CUDA streams, cuBLAS handles, and generated kernels remain
private to `TkmRuntime`.

The ABI is currently a synchronous, single-runtime interface. Calls that
transfer data to or from the GPU return after the required CUDA work has
completed. A single `TkmRuntime` must not be used concurrently from multiple
host threads; however, multiple independent `TkmRuntime` instances may coexist
in the same process (each owns isolated device streams, workspaces, and `d_sgd`
optimizer state).

## 2. Deployment and linking

### Runtime packages and SDK packages

The executable/runtime bundles (`tkm-windows-x64.zip` and
`tkm-linux-x64.tar.gz`) include the CLI and model files. Static SDK bundles
(`tkm-sdk-windows-x64.zip` and `tkm-sdk-linux-x64.tar.gz`) contain the public
header, Tokamak static archive, CUDA runtime/NVRTC/cuBLAS libraries, and host
link libraries. The SDK does not include an NVIDIA driver.

| Platform | Tokamak library |
|---|---|
| Windows x64 | `lib/tkm_static.lib` or the shared `tkm.dll` + `tkm.lib` |
| Linux x64 | `lib/libtkm.a` or the shared `libtkm.so` |

### Building this repository

On Windows, run `build.bat` (auto-initializes MSVC x64 via `vswhere` if needed).
It performs parallel incremental builds into `build/obj/` and shares compiled
objects between `tkm_static.lib` and `tkm.dll` (via an auto-generated
`build/tkm.def`):

```cmd
build.bat          # Full incremental build (CLI, DLL/import lib, static lib, 22 examples, audit)
build.bat core     # Fast dev build (tkm_static.lib, tkm.exe, tkm_audit.exe)
build.bat dll      # Build tkm_static.lib and tkm.dll (+ tkm.lib) only
build.bat clean    # Remove build/ cache and generated binaries
```

Set `ARCH=-arch=sm_XX` or `JOBS=N` to override the target GPU architecture or
parallelism.

On Linux:

```sh
make -j
make mnist_idx
make mnist_idx_static
```

### Linking a host application

```sh
# Linux static SDK
gcc app.c -Iinclude lib/libtkm.a \
  -Llib -lcudart -lnvrtc -lcuda -lcublas -lcublasLt \
  -ldl -lpthread -lm -lstdc++ -Wl,-rpath,'$ORIGIN/lib' -o app
```

```cmd
rem Windows static SDK, from an x64 Native Tools Prompt
cl app.c /I include lib\tkm_static.lib lib\cudart.lib lib\nvrtc.lib ^
  lib\cuda.lib lib\cublas.lib lib\cublasLt.lib /Fe:app.exe
```

For a DLL build, compile the caller with `TKM_USE_DLL` and link against
`tkm.lib`; place `tkm.dll` and the CUDA runtime DLLs beside the executable or
on `PATH`. On Linux, keep the shared library and CUDA libraries discoverable
through the shown rpath or `LD_LIBRARY_PATH`.

The Linux SDK's `libcuda.so` is a link-time driver stub. The actual
`libcuda.so.1`/`nvcuda.dll` is supplied by the installed NVIDIA driver.

## 3. Runtime lifecycle

The normal lifecycle is:

```text
load DSL -> create TkmRuntime -> optionally load weights
         -> step/eval/forward or dataset helpers
         -> optionally save weights -> tkm_runtime_free
```

Use exactly one destroy call for every non-null runtime. The runtime owns all
GPU allocations and generated CUDA state. The caller owns:

- the DSL bytes passed to `tkm_load_buffer` or `tkm_load_string`;
- input, label, output, and checkpoint buffers;
- the `user` object passed to a `TkmDatasetNext` callback;
- strings and file paths passed to path-based APIs.

`tkm_dataset_create` creates a dataset view over caller-owned NHWC float images
and one `uint8_t` label per sample. Keep the image and label arrays alive until
`tkm_dataset_free`. Destroy datasets before destroying their runtime.

The caller may release or reuse input buffers after the API call returns.
Callbacks are invoked synchronously and must not retain Tokamak's temporary
input or label pointers after returning.

## 4. Tensor and batch conventions

### Input layout

For a graph whose input shape is `H x W x C` and runtime batch size `B`,
allocate at least:

```text
B * H * W * C floats
```

Input samples are contiguous host `float` values in NHWC order:

```c
input[((sample * H + y) * W + x) * C + channel]
```

Labels are `uint8_t` class indices: one `uint8_t` per loss row
(`B * H_loss * W_loss`). For standard flattened classifiers (`H_loss = W_loss = 1`),
pass `B` labels; for unflattened sequence classifiers (`1 x Seq x C`), pass
`B * Seq` labels.

### Fixed runtime batch size

`tkm_runtime_step` and `tkm_runtime_forward` always consume exactly `B`
samples. `tkm_runtime_eval` accepts any positive sample count and internally
processes complete batches plus a zero-padded final GPU batch; only the
requested samples contribute to the returned accuracy.

The dataset training callback must return exactly `B` samples. The dataset
evaluation callback may return `1..B` samples for its final batch.

### Output layout

For an output shape `H_out x W_out x C_out`, inference writes
`B * H_out * W_out * C_out` host floats in the same contiguous NHWC order.
For `models/llama3_style.tkm` with `B == 1`, the output is
`[sequence, vocabulary]`; the logits for the last token begin at
`(sequence - 1) * vocabulary`.

`tkm_runtime_forward` is only valid for graphs ending in a tensor output. A
graph ending in `SoftmaxCE`, `SoftmaxFocal`, or `SoftmaxMSE` is a training/loss
graph and has no inference output through this function.

### Training and inference runtimes

The normal `tkm_load_file`, `tkm_load_string`, and `tkm_load_buffer` helpers
create a training-capable runtime. Applications that only need forward
execution can use the one-shot inference loaders (`tkm_load_file_inference`,
`tkm_load_string_inference`, `tkm_load_buffer_inference`, added in `v13.0.1`)
to skip FP32 master weights, gradients, and optimizer states (~3x–4x lower VRAM),
or call the lower-level constructor after preparing a graph and CUDA source:

```c
TkmRuntime *rt = tkm_load_file_inference("model.tkm", 1);
/* or low-level: */
TkmRuntime *rt = tkm_runtime_ignite_inference(&graph, cuda_source);
```

An inference runtime exposes the tensor-output path through
`tkm_runtime_forward` and does not allocate the training/backward execution
state. Use `tkm_runtime_ignite` when the application needs
`tkm_runtime_step`, dataset training, or gradient diagnostics. The CLI's
`run` command uses this same distinction: it auto-selects training for graphs
with a loss sink and inference for tensor-output graphs, unless `--train`,
`--inference`, or `--infer` explicitly selects the mode.

## 5. Error and return-value contract

There is no thread-local error object or error-code query in the current ABI.
Use the return value of each API and treat diagnostics written to `stderr` as
informational details.

| API category | Failure result |
|---|---|
| Runtime creation | `NULL` |
| Size query | `0` |
| `tkm_runtime_step` | `0.0f` can mean failure or a valid zero loss |
| `tkm_runtime_eval` | `0` can mean failure or zero correct samples |
| `tkm_runtime_forward` | `0` |
| Weight buffer/file APIs | `0` |
| Dataset helpers | `0` |
| Successful integer/boolean operations | non-zero |

Because some CUDA and NVRTC failures are fatal backend errors, an application
must not assume every GPU failure can be recovered from by checking a return
code. Validate paths, sizes, model compatibility, and callback results before
entering the runtime.

## 6. API reference

All functions in this section are declared with `TKM_API`.

### 6.1 Runtime creation

#### `tkm_runtime_ignite`

```c
TkmRuntime *tkm_runtime_ignite(const TkmGraph *g, const char *cuda_src);
```

Creates a runtime from an already parsed, optimized, and memory-planned graph
plus the CUDA source generated for that graph. This is the lower-level
equivalent of `tkm_load_string`:

- `g`: fully prepared graph; it is copied during the call.
- `cuda_src`: NUL-terminated generated CUDA source.
- Returns: owned runtime, or `NULL` only for allocation-level failure. Invalid
  graph/source data can instead surface as an NVRTC/backend diagnostic.

The caller retains ownership of `g` and `cuda_src` and may release them after
the call returns. Most host applications should use `tkm_load_file`,
`tkm_load_string`, or `tkm_load_buffer`.

#### `tkm_runtime_ignite_inference`

```c
TkmRuntime *tkm_runtime_ignite_inference(const TkmGraph *g,
                                         const char *cuda_src);
```

Creates a runtime for forward-only inference from an already prepared graph and
its generated CUDA source. It shares the same graph compilation and tensor
layout as `tkm_runtime_ignite`, but omits training/backward execution state.
Use `tkm_runtime_forward` to obtain the final tensor output. The caller retains
ownership of `g` and `cuda_src` and may release them after the call returns.

#### `tkm_load_file`

```c
TkmRuntime *tkm_load_file(const char *tkm_path, int batch_size);
```

Loads a UTF-8/ASCII `.tkm` DSL file, parses and optimizes the graph, generates
CUDA source, compiles it with NVRTC, and allocates the runtime.

- `tkm_path`: readable model path.
- `batch_size`: positive fixed runtime batch size.
- Returns: owned runtime, or `NULL` on invalid arguments/file/model failure.

The file is read during the call; the caller may close or replace it after the
function returns.

#### `tkm_load_string`

```c
TkmRuntime *tkm_load_string(const char *dsl_text, int batch_size);
```

Equivalent to `tkm_load_buffer(dsl_text, strlen(dsl_text), batch_size)`.
The DSL must be NUL-terminated. Use `tkm_load_buffer` when the model is
received as a byte range or may contain embedded NUL bytes.

#### `tkm_load_buffer`

```c
TkmRuntime *tkm_load_buffer(const char *dsl_data, size_t dsl_size,
                            int batch_size);
```

Loads a model from an explicit byte range. Tokamak copies the range before
parsing, so the caller may release the source buffer after return.

- `dsl_data`: model bytes; must be non-null.
- `dsl_size`: non-zero byte count.
- `batch_size`: positive fixed runtime batch size.
- Returns: owned runtime, or `NULL`.

#### `tkm_load_file_inference`, `tkm_load_string_inference`, `tkm_load_buffer_inference` (`v13.0.1`)

```c
TkmRuntime *tkm_load_file_inference(const char *tkm_path, int batch_size);
TkmRuntime *tkm_load_string_inference(const char *dsl_text, int batch_size);
TkmRuntime *tkm_load_buffer_inference(const char *dsl_data, size_t dsl_size,
                                      int batch_size);
```

Inference-only counterparts to `tkm_load_file`, `tkm_load_string`, and
`tkm_load_buffer`. Internally calls `tkm_plan_memory_ex(g, 0)` and
`tkm_runtime_ignite_inference`, omitting FP32 master weights, gradient buffers,
optimizer moments, and the backward activation arena. Use these for pure
forward/autoregressive inference to reduce unquantized FP16/BF16 VRAM by ~3x–4x.

### 6.2 Direct execution

#### `tkm_runtime_step`

```c
float tkm_runtime_step(TkmRuntime *rt, const float *h_input,
                       const uint8_t *h_labels, float lr);
```

Runs one complete training step: host-to-device input/label transfer,
forward pass, backward pass, and SGD update.

- `h_input`: `B * H * W * C` host floats. May be `NULL` for internal/demo
  execution, but external callers should provide it.
- `h_labels`: `B` host labels. May be `NULL` only for graphs that do not read
  labels.
- `lr`: learning rate for this step.
- Returns: scalar loss copied back to host when input is supplied.

The call uses the runtime's fixed batch size. Do not pass a partial batch.

#### `tkm_runtime_eval`

```c
int tkm_runtime_eval(TkmRuntime *rt, const float *h_input,
                     const uint8_t *h_labels, int count);
```

Runs evaluation without applying an optimizer update and returns the number of
correct predictions.

- `h_input`: at least `count * H * W * C` host floats.
- `h_labels`: at least `count` labels.
- `count`: positive sample count, including a partial final batch.
- Returns: number correct, or `0` for invalid input/failure.

The result is an integer count, not a percentage. Compute the percentage in
the host application.

#### `tkm_runtime_forward`

```c
size_t tkm_runtime_forward(TkmRuntime *rt, const float *h_input,
                           float *h_output, size_t output_capacity);
```

Runs inference for exactly one runtime batch and converts the final GPU tensor
to host `float` values.

- `h_input`: `B * H * W * C` host floats.
- `h_output`: caller-owned output buffer.
- `output_capacity`: number of floats available in `h_output`, not bytes.
- Returns: number of floats written, or `0` if the graph is a loss graph,
  capacity is insufficient, or an argument/backend check fails.

Call `tkm_runtime_output_elements` before allocating the output buffer.

#### Token-ID & large-vocabulary (`int32_t`) execution (`v6.0.0+`)

```c
float  tkm_runtime_step_i32(TkmRuntime *rt, const float *h_input,
                            const int32_t *h_labels, float lr);
float  tkm_runtime_step_tokens(TkmRuntime *rt, const int32_t *h_tokens,
                               const int32_t *h_labels, float lr);
int    tkm_runtime_eval_tokens(TkmRuntime *rt, const int32_t *h_tokens,
                               const int32_t *h_labels, int count);
size_t tkm_runtime_forward_tokens(TkmRuntime *rt, const int32_t *h_tokens,
                                  float *h_output, size_t output_capacity);
float  tkm_runtime_get_loss_scale(const TkmRuntime *rt);
```

- `tkm_runtime_step_i32`: identical to `tkm_runtime_step`, except `h_labels` is
  an `int32_t` array (`B * H_loss * W_loss` elements) supporting arbitrary
  vocabulary/class counts (`> 256`) and `ignore_index < 0` masked positions.
- `tkm_runtime_step_tokens`: runs a captured full-step `cudaGraphExec_t`
  (`Forward + Backward + GradNorm/LossScale + SGD/AdamW`) on `B * Seq` `int32_t`
  input token IDs (`input: tokens 1xSeq` + `Embedding`) and `B * Seq` `int32_t`
  target labels (`< 0` positions are masked with zero gradient and excluded from
  the loss denominator).
- `tkm_runtime_eval_tokens` / `tkm_runtime_forward_tokens`: token-input
  counterparts of `tkm_runtime_eval` and `tkm_runtime_forward`.
- `tkm_runtime_get_loss_scale`: reads the current device-resident FP16 loss
  scale (`1.0f` unless `loss_scale=dynamic` or a custom `loss_scale` is set in
  `optimizer:`).

#### Stateful `KV-Cache` autoregressive inference (`v6.0.0+` / `v7.1.0+`)

```c
int    tkm_runtime_enable_kv_cache(TkmRuntime *rt, int max_seq_len);
int    tkm_runtime_enable_kv_cache_ex(TkmRuntime *rt, int max_seq_len,
                                      TkmKvQuantType kv_quant);
void   tkm_runtime_reset_kv_cache(TkmRuntime *rt);
int    tkm_runtime_get_kv_cache_pos(const TkmRuntime *rt);
size_t tkm_runtime_prefill(TkmRuntime *rt, const float *h_input,
                           int prompt_len, float *h_last_logits,
                           size_t output_capacity);
size_t tkm_runtime_prefill_tokens(TkmRuntime *rt, const int32_t *h_tokens,
                                  int prompt_len, float *h_last_logits,
                                  size_t output_capacity);
size_t tkm_runtime_decode_step(TkmRuntime *rt, const float *h_step_input,
                               float *h_logits, size_t output_capacity);
size_t tkm_runtime_decode_step_token(TkmRuntime *rt,
                                     const int32_t *h_step_tokens,
                                     float *h_logits, size_t output_capacity);
```

- `tkm_runtime_enable_kv_cache` allocates per-layer `K`/`V` caches using the
  graph's `default_kv_quant` (`TKM_KV_FP16` by default; `tkm_runtime_enable_kv_cache_ex`
  selects `TKM_KV_FP16`, `TKM_KV_INT8`, or outlier-protected `TKM_KV_INT4` explicitly),
  compiles a dedicated `Seq = 1` NVRTC module, and instantiates a static `cudaGraphExec_t`
  decode graph reading device-side `*d_kv_pos` (`0` host graph updates per generated token).
  Works on both tensor-output and loss-sink Transformer graphs. (`TKM_KV_INT8` /
  `TKM_KV_INT4` require `GQA` `head_dim` to be `64` or `128`.)
- `tkm_runtime_prefill` / `tkm_runtime_prefill_tokens` populate the KV cache
  with `prompt_len` tokens per batch item (chunked automatically if
  `prompt_len` exceeds the DSL compile-time sequence chunk, and appendable across
  multi-turn calls) and write the final prompt position's `[B, C_logits]`
  logits into `h_last_logits`.
- `tkm_runtime_decode_step` / `tkm_runtime_decode_step_token` launch the
  captured `Seq = 1` `cudaGraphExec_t` for `1` new step per batch item, write
  `[B, C_logits]` floats to `h_logits`, and advance the cached sequence cursor.
- `tkm_runtime_reset_kv_cache` resets the device & host position cursor to `0`
  without reallocating buffers or recapturing the CUDA Graph.

#### In-Graph Zero-Logits-Copy GPU Sampling (`v6.1.0+`)

```c
typedef struct {
    float    temperature;        /* <= 0.0f selects deterministic greedy argmax */
    int      top_k;              /* <= 0 disables top-k truncation */
    float    top_p;              /* (0, 1) nucleus cutoff; >= 1.0f disables top-p */
    float    repetition_penalty; /* 1.0f disables; > 1.0f penalizes recent tokens */
    int      repeat_last_n;      /* History window for repetition_penalty (default 64, max 256) */
    uint64_t seed;               /* Base RNG seed applied on set_sample_cfg */
} TkmSampleCfg;

TkmSampleCfg tkm_sample_cfg_default(void);
int          tkm_runtime_set_sample_cfg(TkmRuntime *rt, const TkmSampleCfg *cfg);
int          tkm_runtime_prefill_sample_tokens(TkmRuntime *rt, const int32_t *h_tokens,
                                               int prompt_len, int32_t *h_next_tokens);
int          tkm_runtime_decode_sample_token(TkmRuntime *rt, const int32_t *h_step_tokens,
                                             int32_t *h_next_tokens);
```

- `tkm_sample_cfg_default` returns `{ temperature=0.7f, top_k=40, top_p=0.9f, repetition_penalty=1.0f, repeat_last_n=64, seed=42 }`. Note that `tkm_runtime_enable_kv_cache` initializes device sampling to deterministic greedy (`temperature = 0.0f`) until `tkm_runtime_set_sample_cfg` is called.
- `tkm_runtime_set_sample_cfg` updates the device-resident `TkmSampleCfg` and RNG streams in VRAM **without rebuilding or recapturing** `decode_exec`.
- `tkm_runtime_prefill_sample_tokens` runs chunked token prefill, records prompt history for `repetition_penalty`, executes the GPU sampler on the final prompt position, and copies only `B * sizeof(int32_t)` (**4 bytes** for `B=1`) back to `h_next_tokens`.
- `tkm_runtime_decode_sample_token` launches the static `Seq = 1` `decode_exec` CUDA Graph (which includes `k_sample_logits_f32` at the tail) and copies `B * sizeof(int32_t)` back to `h_next_tokens`. Passing `h_step_tokens == NULL` chains the previously sampled GPU token directly on-device (`D2D`) with zero host-to-device copy.
- `repetition_penalty` operates on a dedicated workspace buffer (`d_sample_ws_f32`), leaving `d_decode_logits_f32` completely unmutated for `tkm_runtime_decode_step_token` callers.
- **KV-Cache Rollback, Speculative Decoding, Bitmask & Hot LoRA (`v7.2.0+`)**:
  ```c
  #define TKM_MAX_SPEC_DRAFT 16

  int tkm_runtime_set_kv_cache_pos(TkmRuntime *rt, int new_pos);
  int tkm_runtime_set_vocab_bitmask(TkmRuntime *rt, const uint32_t *h_bitmask, int vocab_size);
  int tkm_runtime_set_lora_scale(TkmRuntime *rt, float scale_multiplier);
  int tkm_runtime_verify_speculative_tokens(
      TkmRuntime    *target_rt,
      const int32_t *h_verify_tokens,
      int            num_draft,
      int32_t       *h_accepted_tokens,
      int           *out_num_emitted);
  int tkm_speculative_ngram_propose(
      const int32_t *history, int hist_len,
      int ngram_min, int ngram_max, int max_draft,
      int32_t *out_draft);
  ```
  * `tkm_runtime_set_kv_cache_pos`: Moves both host `cur_pos` and device `d_kv_pos` to `new_pos` (`0 <= new_pos <= max_seq_len`) in constant time for Prefix KV-Cache reuse and speculative rejection rollback.
  * `tkm_runtime_verify_speculative_tokens`: Evaluates `M = num_draft + 1` tokens in one parallel forward pass (`M <= S_cap` and `M <= chunk_rows` if chunked head active), runs deterministic greedy or Leviathan et al. stochastic rejection sampling + bonus token in `k_speculative_verify_f16`, updates `d_kv_pos`/`cur_pos`, and writes `1..num_draft+1` emitted tokens.
  * `tkm_runtime_set_vocab_bitmask`: Uploads a packed `(vocab_size + 31) / 32` `uint32_t` bitmask to VRAM (or pass `NULL` to disable) enforced inside both `k_sample_logits_f32` and `k_speculative_verify_f16`.
  * `tkm_runtime_set_lora_scale`: Dynamically scales `(lora_alpha / lora_r) * scale_multiplier` on device without recapturing `decode_exec` (e.g., `0.0f` disables active LoRA).
- **Single-Base Post-Training Alignment (`v8.0.0`: `DPO`, `SimPO`, Online `GRPO`)**:
  ```c
  typedef struct {
      float beta;
      float simpo_gamma;
      int   reference_free; /* 0 = DPO (single-base toggle), 1 = SimPO */
      float label_smoothing;
  } TkmDpoCfg;

  typedef float (*TkmRewardFn)(
      void *user_ctx, const int32_t *prompt_tokens, int prompt_len,
      const int32_t *completion_tokens, int completion_len, int rollout_idx);

  typedef struct {
      int          group_size;
      int          max_new_tokens;
      float        clip_eps;
      float        kl_beta;
      int          ppo_epochs;
      int32_t      eos_token_id;
      TkmSampleCfg rollout_sample;
  } TkmGrpoCfg;

  TkmDpoCfg  tkm_dpo_cfg_default(void);
  TkmGrpoCfg tkm_grpo_cfg_default(void);

  int tkm_runtime_eval_logprobs_tokens(
      TkmRuntime *rt, const int32_t *h_tokens, const int32_t *h_labels,
      float *out_seq_logprobs, int *out_valid_counts, float *out_token_logprobs);

  int tkm_runtime_backward_weighted_tokens(
      TkmRuntime *rt, const int32_t *h_tokens, const int32_t *h_labels,
      const float *h_token_weights, int zero_grads_first, int apply_optimizer, float lr);

  float tkm_runtime_step_dpo_tokens(
      TkmRuntime *rt, const int32_t *h_chosen_tokens, const int32_t *h_chosen_labels,
      const int32_t *h_rejected_tokens, const int32_t *h_rejected_labels,
      const TkmDpoCfg *cfg, float lr, float *out_reward_margin);

  float tkm_runtime_step_grpo_tokens(
      TkmRuntime *rt, const int32_t *h_prompt_tokens, int prompt_len,
      const TkmGrpoCfg *cfg, TkmRewardFn reward_fn, void *reward_ctx,
      float lr, float *out_mean_reward);
  ```
  * `tkm_runtime_eval_logprobs_tokens`: Computes per-token log-softmax scores (`labels < 0` masked to `0`) and sequence sums (`out_seq_logprobs[b]`) without modifying weights or optimizer state.
  * `tkm_runtime_backward_weighted_tokens`: Accumulates policy/weighted gradients `-w[r] * log p(y_r)` (`dA`/`dB` on LoRA nodes), supporting multi-pass gradient accumulation across chosen/rejected or group rollouts before calling AdamW when `apply_optimizer != 0`.
  * `tkm_runtime_step_dpo_tokens`: When `reference_free == 0`, switches `tkm_runtime_set_lora_scale(0.0f)` to evaluate frozen-base reference log-probabilities (`W4A16` / `W8A16` / `FP16`) in place without duplicating weights in VRAM, toggles back to `1.0f` for policy log-probs, and executes chosen/rejected weighted updates.
  * `tkm_runtime_step_grpo_tokens`: Requires `batch_size == 1`; runs `G` GPU-sampled completions (`rollout_sample`), invokes the pure-C `reward_fn` callback, normalizes group advantages, and executes clipped PPO + Schulman KL updates.
- **Multimodal `VLM` & 3D `M-RoPE` Primitives (`v8.0.0`)**:
  ```c
  int tkm_runtime_set_mrope_positions(
      TkmRuntime *rt, const int32_t *h_pos_thw, int seq_len);

  size_t tkm_runtime_prefill_multimodal(
      TkmRuntime *rt, const int32_t *h_tokens, int prompt_len,
      int32_t image_token_id, const float *h_vision_embeds,
      int num_vision_tokens, float *h_logits, size_t logits_cap);

  int tkm_runtime_prefill_multimodal_sample(
      TkmRuntime *rt, const int32_t *h_tokens, int prompt_len,
      int32_t image_token_id, const float *h_vision_embeds,
      int num_vision_tokens, int32_t *h_next_tokens);
  ```
  * `tkm_runtime_set_mrope_positions`: Uploads interleaved `[t, h, w]` 3D positions (`B * seq_len * 3` ints) into pre-allocated device VRAM (`d_mrope_pos`) consumed by `RoPE(mrope_t=..., mrope_h=..., mrope_w=...)`, preserving captured `decode_exec` CUDA Graphs across coordinate updates and monotonically advancing past `max(t, h, w)` during autoregressive generation. Pass `NULL` or `seq_len <= 0` to revert to standard 1D positions.
  * `tkm_runtime_prefill_multimodal[_sample]`: Runs chunked KV-Cache prefill while device-scattering `h_vision_embeds` (`num_vision_tokens * hidden_size` floats) into every `h_tokens[r] == image_token_id` slot between `OP_EMBEDDING` and downstream Transformer blocks.
  * `TKM_ST_PERMUTE_CONV_OIHW` / `TKM_ST_SUM_TEMPORAL_PAIR` / `TKM_ST_PERMUTE_CONV1D_OIK`: `TkmSafetensorMapEntry` flags decoding 4D `[C_out, C_in, kH, kW]` convolution filters, 5D `Conv3D(kt=2)` temporal-pair filters, and 3D `[C_out, C_in/groups, kW]` `Conv1D` filters into Tokamak's kernel layout (`tkm_safetensors.c` also supports 1D `.bias[r0:r1]` slicing and `4D [O, I, 1, 1] <-> 2D [O, I]` bridging).
- **Companion Standalone Modules (`tkm_tokenizer`, `tkm_grammar`, `tkm_image`, `tkm_audio`)**: Optional pure-C modules outside `libtkm`:
  * `include/tkm_tokenizer.h` / `src/tkm_tokenizer.c`: `tkm_tokenizer_load`, `tkm_tokenizer_load_buffer`, `tkm_tokenizer_from_arrays`, `tkm_tokenizer_load_gguf` (standalone GGUF `"gpt2"` ByteLevel & `"llama"` SentencePiece BPE reader), `tkm_tokenizer_free`, `tkm_tokenizer_vocab_size`, `tkm_tokenizer_bos_id`, `tkm_tokenizer_eos_id`, `tkm_tokenizer_token_to_id`, `tkm_tokenizer_is_special`, `tkm_tokenizer_encode`, `tkm_tokenizer_decode`, `tkm_tokenizer_decode_stream`, `tkm_utf8_stream_init`, `tkm_utf8_stream_flush`, `tkm_tokenizer_token_bytes`, `tkm_tokenizer_detect_chat_template` (`ChatML`, `Llama3`, `Idefics3`), and `tkm_chat_format_turn`.
  * `include/tkm_grammar.h` / `src/tkm_grammar.c`: `tkm_vocab_trie_build`, `tkm_vocab_trie_free`, `tkm_grammar_from_ebnf`, `tkm_grammar_from_json_schema`, `tkm_grammar_json_object`, `tkm_grammar_from_ebnf_with_trie`, `tkm_grammar_from_json_schema_with_trie`, `tkm_grammar_json_object_with_trie` (shared 256-ary Vocabulary Byte-Trie + self-loop subtree pruning), `tkm_grammar_compute_bitmask`, `tkm_grammar_accept_token`, `tkm_grammar_is_complete`, `tkm_grammar_reset`, and `tkm_grammar_free`.
  * `include/tkm_image.h` / `src/tkm_image.c`: `tkm_image_load_memory`, `tkm_image_load_file`, `tkm_image_load_base64`, `tkm_image_free`, `tkm_image_save_ppm`, `tkm_image_save_png`, `tkm_image_save_png_memory`, `tkm_image_resize_rgb`, `tkm_image_to_float_nhwc`, `tkm_image_from_float_nhwc`, `tkm_image_preprocess_smolvlm`, `tkm_image_preprocess_qwen2vl`, and `tkm_build_qwen2vl_mrope_positions`. See `examples/hf_vlm_chat.c`, `examples/hf_diffusion.c`, `examples/align_finetune.c`, and `examples/tkm_serve.c`.
  * `include/tkm_audio.h` / `src/tkm_audio.c` (`v11.0.0`): `tkm_audio_load_wav_memory`, `tkm_audio_load_wav_file`, `tkm_audio_load_wav_base64`, `tkm_audio_free`, `tkm_audio_save_wav_memory`, `tkm_audio_save_wav_file`, `tkm_audio_resample`, `tkm_audio_rfft400`, `tkm_audio_slaney_mel_filters`, and `tkm_audio_whisper_log_mel`. See `examples/hf_whisper_asr.c` and `examples/tkm_serve.c`.
- **Opaque Prefix KV-Cache Snapshots & Pooled Embeddings (`v9.0.0`)**:
  ```c
  typedef struct TkmKvSnapshot TkmKvSnapshot;

  typedef enum {
      TKM_EMBED_POOL_LAST = 0,
      TKM_EMBED_POOL_MEAN = 1
  } TkmEmbedPoolMode;

  TkmKvSnapshot *tkm_kv_snapshot_create(const TkmRuntime *rt, int max_tokens);
  void tkm_kv_snapshot_free(TkmKvSnapshot *snap);
  int tkm_kv_snapshot_num_tokens(const TkmKvSnapshot *snap);
  int tkm_runtime_save_kv_snapshot(TkmRuntime *rt, TkmKvSnapshot *snap, int num_tokens);
  int tkm_runtime_restore_kv_snapshot(TkmRuntime *rt, const TkmKvSnapshot *snap, int num_tokens);

  int tkm_runtime_hidden_dim(const TkmRuntime *rt);
  int tkm_runtime_embed_tokens(
      TkmRuntime *rt, const int32_t *h_tokens, int num_tokens,
      TkmEmbedPoolMode pool_mode, int l2_normalize,
      float *h_out_embedding, size_t out_capacity);
  ```
  * `tkm_kv_snapshot_*` / `tkm_runtime_{save,restore}_kv_snapshot`: Allocates host buffers sized for `max_tokens` across the runtime's KV format (`FP16`, `INT8`, or `INT4` plus `K` outlier tables) and performs layer-strided 2D device<->host prefix transfers (`cudaMemcpy2DAsync`) and synchronized device `kv_pos` restoration, enabling `O(1)` multi-session LRU context switching with 0-ULP parity.
  * `tkm_runtime_hidden_dim` / `tkm_runtime_embed_tokens`: Locates the pre-LM-head normalized hidden representation, runs chunked prefill passes over arbitrary prompt lengths (`num_tokens` > `chunk_seq`), pools the hidden activations via `TKM_EMBED_POOL_LAST` or `TKM_EMBED_POOL_MEAN` into FP32, and optionally applies L2 normalization without mutating host session KV snapshots.
- **Multimodal `VLM` Fine-Tuning (`SFT` / `VLM-DPO` / 2-Graph Backprop, `v10.0.0`)**:
  ```c
  int   tkm_runtime_set_multimodal_features(
      TkmRuntime *rt, const int32_t *h_tokens, int32_t image_token_id,
      const float *h_vision_embeds, int num_vision_tokens);
  void  tkm_runtime_clear_multimodal_features(TkmRuntime *rt);
  int   tkm_runtime_get_multimodal_grads(
      TkmRuntime *rt, float *h_out_vision_grads, size_t grad_capacity);

  float tkm_runtime_step_multimodal_tokens(
      TkmRuntime *rt, const int32_t *h_tokens, const int32_t *h_labels,
      int32_t image_token_id, const float *h_vision_embeds,
      int num_vision_tokens, float lr);

  float tkm_runtime_step_dpo_multimodal_tokens(
      TkmRuntime *rt,
      const int32_t *h_chosen_tokens, const int32_t *h_chosen_labels,
      const int32_t *h_rejected_tokens, const int32_t *h_rejected_labels,
      int32_t image_token_id, const float *h_vision_embeds,
      int num_vision_tokens, const TkmDpoCfg *cfg,
      float lr, float *out_reward_margin);

  int   tkm_runtime_step_with_dout(
      TkmRuntime *rt, const float *h_input, const float *h_ext_dout, float lr);
  ```
  * `tkm_runtime_set_multimodal_features` / `tkm_runtime_clear_multimodal_features`: Stages `[num_vision_tokens, emb_dim]` features into fixed device VRAM (`d_mm_train_*`) so captured `step_exec` CUDA Graphs remain pointer-invariant across text-only and multimodal batches while skipping `Embedding` `dW` updates on `image_token_id`.
  * `tkm_runtime_get_multimodal_grads`: Copies unscaled FP32 gradients (`num_vision_tokens * emb_dim` floats; `grad_capacity` is in `float` elements) out of VRAM, returning `num_vision_tokens` on success (`0` on error). Pair with `tkm_runtime_step_with_dout(vision_rt, h_pixels, h_vision_grads, lr)` to backpropagate end-to-end into a separate ViT/connector `TkmRuntime`.
- **Block-Table Paged KV-Cache, CoW Prefix Sharing & Continuous Batching (`v11.0.0`)**:
  ```c
  typedef struct {
      int            num_blocks;            /* Physical KV pages in VRAM pool (default 256) */
      int            block_size;            /* Tokens per KV page (default 16; must be 16) */
      int            max_sequences;         /* Max concurrent active sequences (default 16, max 64) */
      int            max_seq_len;           /* Max logical context length per sequence (default 4096) */
      TkmKvQuantType kv_quant;              /* TKM_KV_FP16 or TKM_KV_INT8 */
      int            enable_prefix_caching; /* 1 = automatic block-hash CoW prefix sharing */
  } TkmPagedKvCfg;

  typedef struct {
      int    num_blocks_total;
      int    num_blocks_used;
      int    num_blocks_free;
      int    active_sequences;
      size_t prefix_cache_hits;             /* Cumulative cached tokens matched via CoW prefix blocks */
      size_t cow_copies;                    /* Cumulative Copy-on-Write tail block splits */
  } TkmPagedKvStats;

  TkmPagedKvCfg tkm_paged_kv_cfg_default(void);
  int           tkm_runtime_enable_paged_kv(TkmRuntime *rt, const TkmPagedKvCfg *cfg);
  int           tkm_runtime_paged_alloc_seq(TkmRuntime *rt);
  int           tkm_runtime_paged_fork_seq(TkmRuntime *rt, int src_seq_id);
  void          tkm_runtime_paged_free_seq(TkmRuntime *rt, int seq_id);
  void          tkm_runtime_paged_reset_all(TkmRuntime *rt);
  int           tkm_runtime_paged_seq_len(const TkmRuntime *rt, int seq_id);
  int           tkm_runtime_paged_get_stats(const TkmRuntime *rt, TkmPagedKvStats *out_stats);
  int           tkm_runtime_paged_prefill_seq(
      TkmRuntime *rt, int seq_id, const int32_t *h_tokens, int prompt_len,
      int *out_cached_tokens, float *h_last_logits, size_t logits_capacity);
  int           tkm_runtime_paged_decode_batch(
      TkmRuntime *rt, const int *h_seq_ids, const int32_t *h_step_tokens,
      int batch_count, float *h_out_logits, size_t logits_capacity);
  int           tkm_runtime_paged_sample_batch(
      TkmRuntime *rt, const int *h_seq_ids, const int32_t *h_step_tokens,
      const TkmSampleCfg *h_sample_cfgs, const uint32_t *const *h_vocab_bitmasks,
      int batch_count, int32_t *h_out_next_tokens);
  ```
  * `tkm_runtime_enable_paged_kv`: Allocates a 16-token block pool across all `GQA` layers (and per-sequence recurrent slots for `GatedDeltaNet` and causal `Conv1D`). When `enable_prefix_caching != 0`, `tkm_runtime_paged_prefill_seq` automatically matches full 16-token prefix pages via 64-bit FNV-1a hashing + exact token verification and increments block `ref_count` (`*out_cached_tokens` reports matched prefix tokens).
  * `tkm_runtime_paged_fork_seq`: Clones an active sequence in $O(\text{blocks})$ via CoW reference counting (splitting any partially filled tail block on write, and copying recurrent `GatedDeltaNet`/`Conv1D` states when present).
  * `tkm_runtime_paged_decode_batch` / `tkm_runtime_paged_sample_batch`: Advance `batch_count` (`1..max_sequences`) ragged sequences by 1 decode token in a single batched pass, supporting distinct per-sequence `TkmSampleCfg`s and optional per-sequence grammar bitmasks (`h_vocab_bitmasks[b]` may be `NULL`).
- **MoE Pinned Host Offloading & Encoder-Decoder Cross-Attention Context (`v11.0.0`)**:
  ```c
  int  tkm_runtime_enable_moe_host_offload(TkmRuntime *rt, int enable);
  int  tkm_runtime_is_moe_host_offloaded(const TkmRuntime *rt);

  int  tkm_runtime_set_cross_context(TkmRuntime *rt, const float *h_encoder_hidden,
                                     int enc_seq_len, int enc_dim);
  void tkm_runtime_clear_cross_context(TkmRuntime *rt);
  int  tkm_runtime_get_cross_context_grads(TkmRuntime *rt, float *h_out_enc_grads,
                                           size_t grad_capacity);
  ```
  * `tkm_runtime_enable_moe_host_offload`: Moves routed `OP_MOE_FFN` expert weights (`FP16`, `W8A16`, or `W4A16`) on inference runtimes out of GPU VRAM into Pinned Host RAM (`cudaHostAlloc`) and streams only active experts through a 2-slot GPU staging buffer (`enable=0` restores full VRAM residency and recaptures `decode_exec`).
  * `tkm_runtime_set_cross_context` / `tkm_runtime_get_cross_context_grads`: Uploads `[B, enc_seq_len, enc_dim]` encoder hidden states (such as Whisper audio encoder outputs or CLIP text conditioning) for `CrossGQA` (`OP_CROSS_ATTN`) layers—caching projected encoder `K, V` across decode/denoise steps—and retrieves unscaled `B * enc_seq_len * enc_dim` input gradients after backward steps. Companion pure-C audio utilities live in standalone `include/tkm_audio.h` + `src/tkm_audio.c` outside `libtkm`.
- **Generative Diffusion, Rectified Flow-Matching & Continuous Regression (`v12.0.0`)**:
  ```c
  typedef enum {
      TKM_SCHED_RECTIFIED_FLOW = 0, /* Flux / SD3 / DiT velocity v = x_1 - x_0 */
      TKM_SCHED_DDIM           = 1, /* Deterministic DDIM (eta = 0) */
      TKM_SCHED_EULER_DISCRETE = 2, /* Karras / SD Euler ODE step */
      TKM_SCHED_DPMSOLVER_2M   = 3  /* 2nd-order multistep DPM-Solver++ (2M) */
  } TkmDiffusionSchedType;

  typedef enum {
      TKM_PRED_EPSILON    = 0,      /* Predict Gaussian noise eps (SD 1.5 / Tiny-SD) */
      TKM_PRED_V_PRED     = 1,      /* Predict velocity v = alpha_t * eps - sigma_t * x_0 (SD 2.1) */
      TKM_PRED_FLOW_MATCH = 2       /* Predict flow velocity v = noise - x_0 (Rectified Flow / DiT / SD3 / Flux) */
  } TkmDiffusionPredType;

  typedef struct {
      TkmDiffusionSchedType sched_type;
      TkmDiffusionPredType  pred_type;
      int                   num_train_timesteps;
      int                   num_infer_steps;
      float                 beta_start;
      float                 beta_end;
      int                   scaled_linear_betas; /* 1 = SD scaled_linear, 0 = linear */
      float                 guidance_scale;      /* <= 1.0 = unguided; > 1.0 = CFG on even B */
      float                 eta;                 /* DDIM stochasticity (0.0 deterministic) */
      float                 flow_shift;          /* Timestep shift s for Rectified Flow (default 1.0) */
      uint64_t              seed;
  } TkmDiffusionCfg;

  TkmDiffusionCfg tkm_diffusion_cfg_default(void);
  int   tkm_runtime_set_timesteps(TkmRuntime *rt, const float *h_timesteps, int count);
  int   tkm_runtime_set_cond_vector(TkmRuntime *rt, const float *h_cond, int cond_dim);
  int   tkm_runtime_get_cond_grads(TkmRuntime *rt, float *h_out_grads, size_t grad_capacity);
  float tkm_runtime_step_regression(TkmRuntime *rt, const float *h_input, const float *h_target, float lr);
  float tkm_runtime_step_diffusion(TkmRuntime *rt, const float *h_clean_latents, const TkmDiffusionCfg *cfg, float lr);
  int   tkm_runtime_sample_diffusion(TkmRuntime *rt, const TkmDiffusionCfg *cfg,
                                     const float *h_init_latents, float *h_out_latents, size_t latent_capacity);
  ```
  * `tkm_runtime_step_regression` / `tkm_runtime_step_diffusion`: Train graphs ending in `MSELoss` (`OP_MSE_LOSS`) inside the captured `step_exec` `cudaGraphExec_t` (including `W4A16`/`W8A16` LoRA/QLoRA); `step_diffusion` samples $\epsilon \sim \mathcal{N}(0, I)$ and $t_b$ via stateless Philox4x32 on GPU with zero extra H2D copies.
  * `tkm_runtime_sample_diffusion`: Captures the denoiser forward pass into `diff_fwd_exec` and steps all $N$ solver iterations (`Rectified-Flow`, `DDIM`, `Euler`, or `DPM-Solver++ 2M`, with optional 2-row Classifier-Free Guidance when `guidance_scale > 1.0` and `B >= 2`) completely in VRAM with a single final `cudaStreamSynchronize`. Companion `include/tkm_image.h` adds `tkm_image_save_png_memory` and `tkm_image_from_float_nhwc`.
* **Persistent JIT Cache, Dynamic IR, Gradient Accumulation & In-VRAM LR Schedule (`v12.1.0`)**:
  ```c
  typedef enum {
      TKM_LR_NONE            = 0,
      TKM_LR_COSINE          = 1,
      TKM_LR_LINEAR          = 2,
      TKM_LR_CONSTANT_WARMUP = 3
  } TkmLrSchedType;

  void  tkm_graph_init(TkmGraph *g);
  void  tkm_graph_free(TkmGraph *g);
  int   tkm_graph_alloc_node(TkmGraph *g);
  int   tkm_graph_alloc_group(TkmGraph *g);
  int   tkm_graph_clone(TkmGraph *dst, const TkmGraph *src);
  void  tkm_nvrtc_cache_get_stats(size_t *out_hits, size_t *out_misses);
  void  tkm_nvrtc_cache_reset_stats(void);
  int   tkm_nvrtc_cache_clear(const char *cache_dir);
  int   tkm_runtime_set_grad_accum_steps(TkmRuntime *rt, int accum_steps);
  int   tkm_runtime_get_grad_accum_index(const TkmRuntime *rt);
  int   tkm_runtime_set_lr_schedule(TkmRuntime *rt, TkmLrSchedType sched,
                                    int warmup_steps, int total_steps, float min_lr_ratio);
  float tkm_runtime_get_current_lr(TkmRuntime *rt);
  ```
* **Activation Checkpointing & Extended Diffusion Sampling (`v12.2.0`)**:
  ```c
  void  tkm_graph_set_checkpointing(TkmGraph *g, int enable);
  int   tkm_graph_mark_checkpoint_range(TkmGraph *g, int start_nid, int end_nid);
  int   tkm_runtime_sample_diffusion_ex(TkmRuntime *rt, const TkmDiffusionCfg *cfg,
                                        const float *h_init_latents, const float *h_latent_mask,
                                        float strength, float *h_out_latents, size_t latent_capacity);
  ```
* **Chunked Prefill, Grammar Speculative Verification & LoRA / Quantized Exporters (`v12.3.0`)**:
  ```c
  typedef struct {
      const char *arch;               /* e.g. "llama", "qwen2", "qwen3" (default "llama") */
      const char *name;               /* Optional model name */
      int         vocab_size;
      int         context_length;
      int         embedding_length;
      int         block_count;
      int         head_count;
      int         head_count_kv;
      int         feed_forward_length;
      float       rms_norm_eps;
      float       rope_freq_base;
  } TkmGgufExportMeta;

  int   tkm_runtime_paged_prefill_chunk(TkmRuntime *rt, int seq_id, const int32_t *h_full_prompt,
                                        int total_prefill_len, int max_chunk_tokens,
                                        int *out_cached_tokens, int *out_done);
  int   tkm_runtime_set_spec_vocab_bitmasks(TkmRuntime *rt, const uint32_t *h_bitmasks,
                                            int num_steps, int vocab_size);
  int   tkm_runtime_merge_lora(TkmRuntime *rt);
  int   tkm_save_safetensors_ex(TkmRuntime *rt, const char *path,
                                TkmQuantType export_quant, int group_size, int merge_lora);
  int   tkm_save_gguf(TkmRuntime *rt, const char *path, TkmQuantType export_quant,
                      int merge_lora, const TkmGgufExportMeta *meta);
  ```
* **GPU-Accelerated Whisper Log-Mel Frontend (`v14.3.0`)**:
  ```c
  int   tkm_gpu_whisper_log_mel(const float *pcm_16k, size_t num_samples,
                                int n_mels, int n_frames_target, float *out_mel_tm);
  ```
  * Runs fused Stockham 400-pt RFFT + Slaney Mel filterbank + `atomicMax` normalization on GPU (`src/tkm_audio_gpu.cu`) into caller-allocated row-major `[n_frames_target, n_mels]` `float32` output; returns `1` on success, `0` on failure (caller may fall back to CPU `tkm_audio_whisper_log_mel`).
* **Native `BF16`, `FP8` Tensor Core & Single-Node Multi-GPU Parallelism (`v13.0.0`)**:
  ```c
  typedef enum { TKM_DTYPE_FP16 = 0, TKM_DTYPE_BF16 = 1 } TkmDType;

  void               tkm_graph_set_dtype(TkmGraph *g, TkmDType dtype);
  TkmDType           tkm_graph_get_dtype(const TkmGraph *g);
  TkmDType           tkm_runtime_get_dtype(const TkmRuntime *rt);
  int                tkm_runtime_has_native_fp8_tc(const TkmRuntime *rt);

  int                tkm_gpu_device_count(void);
  int                tkm_gpu_can_access_peer(int src_dev, int dst_dev);
  TkmRuntime        *tkm_runtime_ignite_on_device(const TkmGraph *g, const char *cuda_src,
                                                  int device_id, int training_enabled);
  int                tkm_runtime_get_device(const TkmRuntime *rt);

  typedef struct TkmPipelineEngine TkmPipelineEngine;
  TkmPipelineEngine *tkm_pipeline_create(TkmRuntime **stages, int num_stages);
  size_t             tkm_pipeline_forward(TkmPipelineEngine *pipe, const float *h_input,
                                          float *h_output, size_t output_capacity);
  size_t             tkm_pipeline_forward_tokens(TkmPipelineEngine *pipe, const int32_t *h_tokens,
                                                 float *h_output, size_t output_capacity);
  int                tkm_pipeline_uses_p2p(const TkmPipelineEngine *pipe, int link_idx);
  void               tkm_pipeline_free(TkmPipelineEngine *pipe);

  int                tkm_tp_allreduce_sum_f32(TkmRuntime **shards, int num_shards,
                                              const float *const *h_inputs,
                                              float *h_out_sum, size_t elems);
  int                tkm_tp_gather_concat_f32(TkmRuntime **shards, int num_shards,
                                              const float *h_input, float *h_out_concat,
                                              int rows, const int *shard_cols, int total_cols);
  ```
  * `tkm_pipeline_forward` / `tkm_pipeline_forward_tokens` execute a single batch sequentially across pipeline stages (micro-batch 1F1B overlap is not yet implemented).
  * `TKM_DTYPE_BF16` requires an `sm_80+` GPU and explicitly rejects unsupported combinations (`W4A16`/`W8A16`, `OP_MOE_FFN`, dense KV-cache, and Paged KV-cache).

### 6.3 Runtime size queries

```c
size_t tkm_runtime_input_elements(const TkmRuntime *rt);
size_t tkm_runtime_output_elements(const TkmRuntime *rt);
size_t tkm_runtime_weight_bytes(const TkmRuntime *rt);
size_t tkm_runtime_trainable_bytes(const TkmRuntime *rt);
```

These queries return allocation sizes in **elements or bytes**, as named:

- `tkm_runtime_input_elements`: number of input `float` elements for one
  complete runtime batch.
- `tkm_runtime_output_elements`: number of output `float` elements for one
  complete runtime batch, or `0` for a loss graph.
- `tkm_runtime_weight_bytes`: exact size of the current opaque checkpoint
  representation, or `0` on invalid runtime/overflow.
- `tkm_runtime_trainable_bytes`: total FP32 master parameter bytes across
  currently trainable tensors (for QLoRA / `freeze_base == 1` runtimes, this
  counts only the active LoRA `A`/`B` adapter parameters).

The queries do not allocate memory and remain valid until the runtime is freed.

#### Quantization & KV-Cache IR enums (`v7.0.0` / `v7.1.0` / `v13.0.0`)

```c
typedef enum {
    TKM_QUANT_NONE     = 0,
    TKM_QUANT_FP16     = 0,
    TKM_QUANT_W4A16    = 1,
    TKM_QUANT_W8A16    = 2,
    TKM_QUANT_FP8_E4M3 = 3,
    TKM_QUANT_FP8_E5M2 = 4
} TkmQuantType;

typedef enum {
    TKM_KV_FP16 = 0,
    TKM_KV_INT8 = 1,
    TKM_KV_INT4 = 2
} TkmKvQuantType;
```

`TkmGraph` exposes `default_quant`, `default_kv_quant`, `default_quant_group`, `default_lora_r`, `default_lora_alpha`, and `freeze_base`; individual `TkmNode` entries carry `quant_type`, `quant_group_size`, `lora_r`, `lora_alpha`, `attn_softcap`, `sliding_window`, `chunk_rows`, and `chunk_explicit`.

### 6.4 Weight checkpoints

#### File APIs

```c
int tkm_save_weights(TkmRuntime *rt, const char *bin_path);
int tkm_load_weights(TkmRuntime *rt, const char *bin_path);
```

These APIs save or load all learnable tensors in the runtime. Loading requires
the same tensor count and tensor sizes as the destination runtime; a
checkpoint from an incompatible graph is rejected.

The checkpoint format is an opaque Tokamak binary. It is not a general model
format and should not be modified, parsed, or assumed portable across
incompatible Tokamak builds, architectures, or floating-point ABIs.

#### Memory APIs

```c
int tkm_save_weights_buffer(TkmRuntime *rt, void *buffer, size_t capacity,
                            size_t *out_size);
int tkm_load_weights_buffer(TkmRuntime *rt, const void *buffer, size_t size);
```

`tkm_save_weights_buffer` supports a two-call allocation pattern:

```c
size_t bytes = tkm_runtime_weight_bytes(rt);
void *checkpoint = malloc(bytes);
size_t written = 0;
int ok = checkpoint &&
         tkm_save_weights_buffer(rt, checkpoint, bytes, &written);
```

When `buffer` is `NULL` or `capacity` is too small, the function returns `0`
and still writes the required size to `out_size` when that pointer is
non-null. On success, `written` equals the exact checkpoint size.

`tkm_load_weights_buffer` validates the checkpoint header, tensor count, and
each tensor length before copying weights to the GPU. The caller retains
ownership of the input bytes and may release them after return.

#### Training and inference lifecycle

Weights are loaded **after** the model DSL creates a runtime and **before** the
first forward, evaluation, or training call. Saving is normally done after a
training step or epoch:

```c
TkmRuntime *rt = tkm_load_file("models/resnet_mnist.tkm", 64);
if (!rt) return 1;

/* Optional: resume from a previous checkpoint before consuming data. */
if (resume_path && !tkm_load_weights(rt, resume_path)) {
    tkm_runtime_free(rt);
    return 1;
}

for (int epoch = 0; epoch < epochs; ++epoch) {
    float average_loss = 0.0f;
    if (!tkm_runtime_train_dataset(rt, next_batch, &loader,
                                   batches_per_epoch, 1e-3f,
                                   &average_loss)) {
        tkm_runtime_free(rt);
        return 1;
    }

    /* Save only after the epoch has completed successfully. */
    if (checkpoint_path && !tkm_save_weights(rt, checkpoint_path)) {
        tkm_runtime_free(rt);
        return 1;
    }
}

tkm_runtime_free(rt);
```

For pure inference, create the runtime, load the checkpoint, then call
`tkm_runtime_forward` for a tensor-output graph or `tkm_runtime_eval` for a
loss/classification graph:

```c
TkmRuntime *rt = tkm_load_file_inference("models/llama3_style.tkm", 1);
if (!rt || !tkm_load_weights(rt, "llama3-trained.bin")) {
    tkm_runtime_free(rt);
    return 1;
}

size_t input_n = tkm_runtime_input_elements(rt);
size_t output_n = tkm_runtime_output_elements(rt);
float *input = calloc(input_n, sizeof(float));
float *logits = malloc(output_n * sizeof(float));
size_t written = tkm_runtime_forward(rt, input, logits, output_n);
if (written != output_n) {
    /* Report inference failure. */
}
free(logits);
free(input);
tkm_runtime_free(rt);
```

The current checkpoint contains the learnable master tensors and restores
their device copies. It does **not** contain optimizer velocity, random
generator state, or an epoch/data-loader cursor. Loading a checkpoint resumes
from the same model weights, but not from a bit-for-bit identical optimizer
trajectory. Store epoch, learning-rate schedule, RNG seed, and dataset cursor
in the host application's own metadata if exact job resumption is required.

Do not load a checkpoint from one graph into another graph with a different
learnable tensor count or shape. The runtime rejects those mismatches.

#### Zero-dependency `.safetensors` & PEFT LoRA file I/O (`v6.0.0+` / `v7.1.0+`)

```c
typedef enum {
    TKM_ST_NONE                    = 0,
    TKM_ST_TRANSPOSE_2D            = (1 << 0),
    TKM_ST_PERMUTE_ROPE_SPLIT_HALF = (1 << 1),
    TKM_ST_ADD_ONE                 = (1 << 2),
    TKM_ST_TILE_HEADS              = (1 << 3),
    TKM_ST_PERMUTE_CONV_OIHW       = (1 << 4),
    TKM_ST_SUM_TEMPORAL_PAIR       = (1 << 5),
    TKM_ST_PERMUTE_CONV1D_OIK      = (1 << 6)
} TkmSafetensorFlags;

typedef struct {
    const char *file_tensor_name;
    const char *target_param_name;
    uint32_t    flags;
} TkmSafetensorMapEntry;

int tkm_save_safetensors(TkmRuntime *rt, const char *path);
int tkm_load_safetensors(TkmRuntime *rt, const char *path,
                         const TkmSafetensorMapEntry *custom_map,
                         size_t num_map_entries);

/* v7.0.0 Quantization & PEFT LoRA / QLoRA APIs */
int tkm_save_lora_safetensors(TkmRuntime *rt, const char *path,
                              const TkmSafetensorMapEntry *custom_map,
                              size_t num_map_entries);
int tkm_load_lora_safetensors(TkmRuntime *rt, const char *path,
                              const TkmSafetensorMapEntry *custom_map,
                              size_t num_map_entries);
```

- `tkm_save_safetensors` exports all active parameters (in both training and
  inference runtimes) to a `.safetensors` file (`F32` for dense weights,
  Native `W4A16` `.qweight` `[U32]` / `.scales` `[F16]` / `.qzeros` `[F16]`, plus
  LoRA `.lora_A.weight` / `.lora_B.weight` when attached), automatically
  unpacking horizontally fused `FC_Twin2x`, `FC_QKV3x`, and `QKV-Prep` tensors
  back into their canonical `.tkm` hierarchical `<scope_name>.*` keys (and
  skipping weight-tied aliases).
- `tkm_load_safetensors` accepts either a single `.safetensors` file path **or** a checkpoint directory (opening `model.safetensors` directly or streaming multi-shard checkpoints sequentially via `model.safetensors.index.json` one shard `mmap` at a time). It validates each 8-byte header size, JSON schema, shapes, and `data_offsets`, decodes `F32`, `F16`, `BF16`, `I32`, `I8`, and `U8` tensors, supports `[row0:row1]` 2D projection slices in `file_tensor_name` (plus `TKM_ST_ADD_ONE` for `(1+w)` RMSNorms and `TKM_ST_TILE_HEADS` for QK-Norm head replication), and packs Q/K/V or Twin-GLU slices directly into GPU buffers. When loading into `W4A16` or `W8A16` layers (including `Embedding`), it transparently supports:
  - **Native Tokamak `W4A16` / `W8A16`**: `.qweight` + `.scales` + `.qzeros` (`I8` weight + `F16` scales for `W8A16`).
  - **AutoAWQ (`I32`)**: automatically un-shuffles AWQ's `{0, 2, 4, 6, 1, 3, 5, 7}` nibble order into Tokamak's sequential `[0..7]` nibble layout (`TKM_ST_PERMUTE_ROPE_SPLIT_HALF` supported on Q/K output rows).
  - **AutoGPTQ (`I32`)**: automatically applies GPTQ `qzeros + 1` offset correction and optional `g_idx` row permutation into group-wise sequential `[in/8, out]` INT4 layout.
  - **On-the-Fly `W4A16` / `W8A16` Quantization**: quantizes standard `F16`/`BF16`/`F32` weights (`FC` and `Embedding`) directly in streaming rows during load.
- `tkm_save_lora_safetensors` and `tkm_load_lora_safetensors` read and write
  PEFT-compatible `adapter_model.safetensors` files (`F32` `lora_A.weight`
  `[r, in]` and `lora_B.weight` `[out, r]`). When `custom_map` is supplied, keys
  with HuggingFace `.weight` suffixes map to HuggingFace PEFT names
  `base_model.model.<prefix>.lora_A.weight` / `.lora_B.weight` (splitting
  horizontally fused `FC_QKV3x` / `FC_Twin2x` slices transparently, and
  applying `TKM_ST_PERMUTE_ROPE_SPLIT_HALF` when present on the corresponding
  base Q/K map entry). When `custom_map == NULL`, native Tokamak `<scope>.lora_A.weight`
  and `<scope>.lora_B.weight` keys are used.

- **Single-File `.gguf` Inspector & Weight Loader (`v10.0.0`)**:
  ```c
  typedef struct TkmGgufFile TkmGgufFile;

  TkmGgufFile *tkm_gguf_open(const char *gguf_path);
  void         tkm_gguf_close(TkmGgufFile *gf);
  int          tkm_gguf_get_str(const TkmGgufFile *gf, const char *key, char *out_buf, size_t out_cap);
  int          tkm_gguf_get_i64(const TkmGgufFile *gf, const char *key, int64_t *out_val);
  int          tkm_gguf_get_f32(const TkmGgufFile *gf, const char *key, float *out_val);
  size_t       tkm_gguf_get_arr_len(const TkmGgufFile *gf, const char *key);
  const char  *tkm_gguf_get_arr_str(const TkmGgufFile *gf, const char *key, size_t index, size_t *out_len);
  int          tkm_gguf_get_arr_i32(const TkmGgufFile *gf, const char *key, size_t index, int32_t *out_val);
  int          tkm_gguf_get_arr_f32(const TkmGgufFile *gf, const char *key, size_t index, float *out_val);
  int          tkm_gguf_has_tensor(const TkmGgufFile *gf, const char *tensor_name);
  int          tkm_gguf_tensor_info(const TkmGgufFile *gf, const char *tensor_name,
                                    int64_t out_ne[4], int *out_ndims, int *out_ggml_type);
  int          tkm_load_gguf(TkmRuntime *rt, const char *gguf_path,
                             const TkmSafetensorMapEntry *custom_map, size_t num_map_entries);
  ```
  * Memory-maps `.gguf` v2/v3 files read-only, exposes zero-copy metadata/shape queries, decodes `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, and `Q6_K` tensors (including 3D-packed `[in, out, E]` Sparse MoE experts), and repacks `Q4_0 -> W4A16(group=32)` and `Q8_0 -> W8A16(group=32)` via a lossless `0-ULP` fast-path.

### 6.5 Dataset callbacks

```c
typedef int (*TkmDatasetNext)(void *user, float *h_input,
                              uint8_t *h_labels, size_t capacity,
                              size_t *out_count);
```

Tokamak allocates reusable host buffers and invokes the callback synchronously.
The callback must:

1. write no more than `capacity` samples;
2. write `*out_count` with the number of samples produced;
3. return a positive value when a batch was produced;
4. return `0` at end of dataset;
5. return a negative value on loader/I/O/decode error.

On a callback error, stop producing data and return failure from the dataset
helper. `user` is passed through unchanged and is owned by the caller.

#### `tkm_runtime_train_dataset`

```c
int tkm_runtime_train_dataset(TkmRuntime *rt, TkmDatasetNext next_batch,
                              void *user, size_t max_batches, float lr,
                              float *out_average_loss);
```

Consumes batches until end-of-dataset or `max_batches`. `max_batches == 0`
means no explicit batch limit. Every successful training callback invocation
must return exactly the runtime batch size. A short final training batch is an
error, not implicit padding.

Returns non-zero only if at least one batch was trained and no callback/runtime
error occurred. `out_average_loss` receives the arithmetic mean of the
returned per-batch losses when non-null.

#### `tkm_runtime_eval_dataset`

```c
int tkm_runtime_eval_dataset(TkmRuntime *rt, TkmDatasetNext next_batch,
                             void *user, size_t max_batches,
                             int *out_correct, size_t *out_samples);
```

Consumes evaluation batches until end-of-dataset or `max_batches`. Each
callback may return `1..B` samples, including a short final batch.

Returns non-zero only if at least one batch was evaluated and no callback/runtime
error occurred. `out_correct` receives the total number of correct predictions
and `out_samples` receives the total number of evaluated samples.

### 6.6 CUDA-graph dataset epochs

```c
typedef struct TkmDataset TkmDataset;

TkmDataset *tkm_dataset_create(TkmRuntime *rt,
                               const float *h_images,
                               const uint8_t *h_labels,
                               size_t num_samples);
void tkm_dataset_free(TkmDataset *dataset);
int tkm_dataset_is_resident(const TkmDataset *dataset);
int tkm_runtime_train_epoch(TkmRuntime *rt, TkmDataset *dataset,
                            const uint32_t *h_order, float peak_lr,
                            float min_lr_ratio, size_t global_step_start,
                            size_t total_steps, size_t warmup_steps,
                            float *out_average_loss);
```

The dataset is bound to the runtime input shape. If its FP16 image storage
fits within half of currently free VRAM, creation selects Resident mode and
uploads the dataset once. Otherwise it selects Streaming mode and captures
two pinned host staging graphs. `h_order` is optional; `NULL` uses sequential
sample order. Only complete runtime-sized batches are processed.

The epoch API computes a linear-warmup/cosine learning-rate schedule and
returns the average accumulated loss after one host synchronization at epoch
end. The image, label, and order buffers remain caller-owned; the dataset
must be freed before its runtime.

### 6.7 Runtime destruction

```c
void tkm_runtime_free(TkmRuntime *rt);
```

Synchronizes and releases the runtime, CUDA graph objects, generated module,
device buffers, optimizer state, and host bookkeeping. Passing `NULL` is safe.
Do not use any pointer or callback state associated with the runtime after this
call.

## 7. Graph/compiler APIs

The following exported APIs are available when an application wants to
construct and inspect a `TkmGraph` directly instead of using `tkm_load_*`:

```c
int   tkm_verify_registry(void);
void  tkm_parse_dsl(TkmGraph *g, const char *dsl_text, int batch_size);
int   tkm_parse_dsl_safe(TkmGraph *g, const char *dsl_text, int batch_size,
                         char *err_buf, size_t err_cap);
void  tkm_infer_shapes(TkmGraph *g);
void  tkm_optimize_and_bind(TkmGraph *g);
int   tkm_optimize_and_bind_safe(TkmGraph *g, char *err_buf, size_t err_cap);
void  tkm_optimize_and_bind_ex(TkmGraph *g, int enable_peephole,
                               int enable_vertical_fusion);
void  tkm_plan_memory(TkmGraph *g);
void  tkm_plan_memory_ex(TkmGraph *g, int training_enabled);
void  tkm_dump_summary(const TkmGraph *g, FILE *out);
char *tkm_graph_export_arena_json(const TkmGraph *g, int train_mode);
char *tkm_runtime_export_arena_json(const TkmRuntime *rt);
char *tkm_codegen_cuda_string(const TkmGraph *g);
char *tkm_codegen_cuda_string_ex(const TkmGraph *g, int include_backward);
void  tkm_free_string(char *s);
int   tkm_register_formula_op(const char *dsl_name, const char *fwd_expr,
                              const char *bwd_expr, const char *bwd_w_expr,
                              int has_weight, float default_fval,
                              const char *citation);
void  tkm_reset_custom_ops(void);
int   tkm_graph_register_formula_op(TkmGraph *g, const char *dsl_name,
                                    const char *fwd_expr, const char *bwd_expr,
                                    const char *bwd_w_expr, int has_weight,
                                    float default_fval, const char *citation);
int   tkm_graph_register_multivar_op(TkmGraph *g, const char *dsl_name,
                                     const char *const *param_names, int num_params,
                                     const char *fwd_expr, int has_weight,
                                     float default_fval, const char *citation);
int   tkm_register_multivar_op(const char *dsl_name,
                               const char *const *param_names, int num_params,
                               const char *fwd_expr, int has_weight,
                               float default_fval, const char *citation);
```

`tkm_graph_register_multivar_op` and `tkm_register_multivar_op` (`v14.0.0`) register multi-variable formula operators (up to 8 named parameters plus optional learnable `w`) used as 2–3 input FFN/GEMM epilogues, `GQA(score=, mask=, attn_norm=)` hooks, or `GatedDeltaNet(decay=, beta=, state_update=)` hooks, automatically computing all symbolic partial derivatives.

When `bwd_expr` (or `bwd_w_expr` when `has_weight != 0`) is `NULL`, Tokamak automatically derives the symbolic derivative from `fwd_expr` and optimizes both forward and backward kernels via DAG CSE and strength reduction. `dsl_name` must match `[A-Za-z_][A-Za-z0-9_]*` (max 63 characters). `tkm_graph_register_formula_op` registers a graph-scoped static operator owned by `g` (identical to `.tkm` `defop` declarations), whereas `tkm_register_formula_op` registers a process-wide operator reusable across graphs (up to a static cap of `TKM_MAX_CUSTOM_OPS = 128`). Global registration and `tkm_reset_custom_ops()` are not thread-safe and must be called from a single thread before building or compiling any graphs/runtimes; re-registering an existing name with an identical formula is idempotent, redefining it with a different formula is rejected, and `tkm_reset_custom_ops()` refuses to clear the registry while any active graph/runtime references global custom operators. For multi-threaded workloads or isolated per-model operators, prefer `.tkm` `defop` or `tkm_graph_register_formula_op`. `tkm_codegen_cuda_string_ex(g, 0)` omits backward kernels entirely; `tkm_codegen_cuda_string(g)` guards backward kernels with `#ifndef TKM_INFER_ONLY` so `tkm_runtime_ignite_inference` automatically skips compiling them.

The expected order is:

```text
tkm_graph_init(&g)
-> tkm_parse_dsl (or tkm_parse_dsl_safe for non-fatal error handling)
-> tkm_infer_shapes / tkm_optimize_and_bind (or tkm_optimize_and_bind_safe)
-> tkm_plan_memory (or tkm_plan_memory_ex)
-> tkm_codegen_cuda_string (or tkm_codegen_cuda_string_ex)
-> tkm_runtime_ignite or tkm_runtime_ignite_inference
-> tkm_free_string(cuda_src) + tkm_graph_free(&g)
```

`tkm_optimize_and_bind(g)` is equivalent to `tkm_optimize_and_bind_ex(g, 1, 1)`;
tooling and differential tests can disable horizontal peephole rules or vertical
`PlasmaGroup` fusion selectively via `tkm_optimize_and_bind_ex`.
`tkm_codegen_cuda_string` returns heap-allocated CUDA source; release it with
`tkm_free_string()` (safe across Windows DLL CRT / FFI boundaries). Both runtime constructors copy the graph and compile
the provided generated source, so the caller may release the source and graph
after the call returns. These lower-level APIs expose the internal graph
capacity limits in `tkm.h` and are more sensitive to malformed or manually
edited IR than the `tkm_load_*` helpers.

The registry inspection helpers (`tkm_find_spec_by_*`,
`tkm_get_spec_*`, `tkm_eval_math_expr`, `tkm_get_fusion_rules`, and RNG name
helpers) are intended for tooling and diagnostics. Their returned strings and
specification pointers are library-owned and must not be freed.

### 7.1 Arena Memory Map JSON Schema & Headless Export (`v14.1.0`)

To let systems engineers directly consume or hand-tune CUDA kernels generated from
a researcher's `.tkm` specification, Tokamak exports the static Liveness-Colored
Arena layout and `PlasmaGroup` fusion table in a single canonical JSON format
(`schema_version: 1`) across three entry points:

1. **C ABI (Graph or Ignited Runtime — no internal struct coupling):**
   ```c
   /* From a compiled TkmGraph (after tkm_optimize_and_bind + tkm_plan_memory_ex) */
   tkm_plan_memory_ex(&g, train_mode);
   char *cuda_src   = tkm_codegen_cuda_string_ex(&g, train_mode);
   char *arena_json = tkm_graph_export_arena_json(&g, train_mode); /* pass -1 to auto-match planned mode */
   /* ... write to disk or parse in host tooling ... */
   tkm_free_string(arena_json);
   tkm_free_string(cuda_src);

   /* Or directly from an already-ignited TkmRuntime */
   char *rt_json = tkm_runtime_export_arena_json(rt);
   /* ... */
   tkm_free_string(rt_json);
   ```
   Both functions return a heap-allocated NUL-terminated JSON string (release with
   `tkm_free_string()`, which is safe across Windows DLL CRT / FFI boundaries),
   or `NULL` on invalid input, allocation failure, or if `train_mode` disagrees
   with the mode last passed to `tkm_plan_memory_ex()`.

2. **Headless CLI (`tkm inspect`):**
   ```bash
   tkm inspect model.tkm --batch 32 --train --emit kernels.cu --emit-arena arena_map.json
   # Pass '-' to print JSON directly to stdout for piping (e.g. jq / Python scripts):
   tkm inspect model.tkm --batch 1 --inference --emit-arena -
   ```

3. **Tokamak Studio HTTP API & `Copy JSON` button:**
   - Clicking **Copy JSON** in the Arena Memory Map panel exports the same
     `schema_version: 1` document.
   - Programmatic HTTP request against a running `tkm studio` instance:
     ```bash
     curl -s -X POST http://127.0.0.1:8080/api/graph/compile \
       -H "Content-Type: application/json" \
       -H "X-Tokamak-Studio: 1" \
       -d '{"dsl":"input: 1x1x64\nflow:\n  h: FC(64) -> SiLU\n  out: FC(10) -> SoftmaxCE\n","batch":32,"mode":"train"}'
     ```

#### Canonical JSON Schema (`schema_version: 1`)

| Path | Type | Description |
| :--- | :--- | :--- |
| `schema_version` | `int` | Format version (`1`). |
| `batch_size` | `int` | Batch size used for Arena sizing. |
| `compute_dtype` | `string` | `"fp16"` or `"bf16"`. |
| `train_mode` | `bool` | `true` when gradient Arena and backward kernels are included. |
| `summary.arena_bytes` | `uint64` | Total activation Arena VRAM in bytes (256-byte aligned slots). |
| `summary.grad_arena_bytes` | `uint64` | Total gradient Arena VRAM in bytes (`0` when `train_mode == false`). |
| `summary.naive_arena_bytes` | `uint64` | Unfused, non-reused baseline activation VRAM in bytes. |
| `summary.arena_savings_pct` | `number` | Percentage VRAM saved vs. `naive_arena_bytes`. |
| `summary.num_groups` / `unique_kernels` / `vec4_groups` | `int` | Total `PlasmaGroup` count, deduplicated unique kernels, and 128-bit `uint4` vectorized groups. |
| `groups[].id` | `int` | `PlasmaGroup` index (`0..num_groups-1`). |
| `groups[].func` / `bwd_func` | `string` | Exact CUDA kernel symbol names in `--emit out.cu` (`bwd_func` is `""` in inference mode). |
| `groups[].anchor_id` / `out_node_id` | `int` | Feeding Anchor node ID and final output node ID of this fused group. |
| `groups[].node_ids` | `int[]` | Ordered list of IR node IDs fused inside this kernel. |
| `groups[].shape` | `[H,W,C]` | Output spatial/channel shape of the group. |
| `groups[].dup_of` | `int` | `-1` if canonical; `>= 0` index of the canonical group whose kernel binary is reused. |
| `groups[].has_norm` / `is_twin_epilogue` / `is_vec4` | `bool` | Fusion & codegen traits (CTA norm reduction, Twin-FC epilogue, 128-bit `uint4` path). |
| `nodes[].id` / `name` / `op` / `cat` | `int`/`string` | Live IR node ID, scope/tag name, operator DSL name, and category (`Anchor`/`Fluid`/`Norm`/`Spatial`/`Coord`/`Formula`/`Other`). |
| `nodes[].group_id` | `int` | Owning `PlasmaGroup` ID, or `-1` for standalone Anchor/Loss/Input nodes. |
| `nodes[].in` | `[in0,in1,in2]` | Upstream input node IDs (`-1` if unused). |
| `nodes[].shape` | `[H,W,C]` | Per-sample output tensor shape. |
| `nodes[].slot` | `int` | Physical Arena slot index (`>= 0`), or **`-1` for register-confined (`REG-FUSED`, 0 B VRAM)**. |
| `nodes[].out_offset` | `uint64` | Byte offset from `d_arena` base pointer (256-byte aligned; `0` when `slot == -1`). |
| `nodes[].out_bytes` | `uint64` | Tensor byte size in `d_arena` (`0` when `slot == -1`). |
| `nodes[].grad_offset` | `uint64` | Byte offset from `d_grad_arena` base pointer (`0` when `train_mode == false` or `slot == -1`). |
| `nodes[].live_birth` / `live_death` | `int` | Inclusive topological step interval `[birth, death]` during which this slot is live. |
| `nodes[].ckpt_id` / `is_custom` | `int`/`bool` | Activation checkpoint block ID (`0` if none; 1-based when checkpointing is enabled) and whether the op is a user `defop`. |

## 8. Numerical gradient probe APIs

```c
float tkm_get_grad_sample(TkmRuntime *rt, int node_id, int elem_idx);
void  tkm_perturb_tensor(TkmRuntime *rt, int node_id, int elem_idx,
                         float delta);
float tkm_eval_current_loss(TkmRuntime *rt);
```

These functions support Tokamak's finite-difference checks. `node_id` and
`elem_idx` refer to materialized internal graph tensor storage (`out_buf_id >= 0`),
not stable model parameter names; calling them on an unmaterialized
`Register-Only` node returns `0.0f` / no-ops safely. They are diagnostic APIs
and should not be used as a model-serving contract.

## 9. Complete minimal example

```c
#include "tkm.h"
#include <stdint.h>
#include <stdlib.h>

int main(void) {
    TkmRuntime *rt = tkm_load_file("models/resnet_mnist.tkm", 64);
    if (!rt) return 1;

    size_t input_count = tkm_runtime_input_elements(rt);
    float *images = (float *)calloc(input_count, sizeof(*images));
    uint8_t *labels = (uint8_t *)calloc(64, sizeof(*labels));
    if (!images || !labels) {
        free(images);
        free(labels);
        tkm_runtime_free(rt);
        return 1;
    }

    float loss = tkm_runtime_step(rt, images, labels, 1e-3f);
    (void)loss;

    free(images);
    free(labels);
    tkm_runtime_free(rt);
    return 0;
}
```

## 10. External loader example

```c
static int next_batch(void *user, float *input, uint8_t *labels,
                      size_t capacity, size_t *count) {
    MyLoader *loader = (MyLoader *)user;
    return my_loader_read(loader, input, labels, capacity, count);
}

TkmRuntime *rt = tkm_load_buffer(model_bytes, model_size, 64);
if (!rt) return 1;

size_t checkpoint_bytes = tkm_runtime_weight_bytes(rt);
void *checkpoint = external_checkpoint_bytes;
if (external_checkpoint_size != checkpoint_bytes ||
    !tkm_load_weights_buffer(rt, checkpoint, external_checkpoint_size)) {
    tkm_runtime_free(rt);
    return 1;
}

float average_loss = 0.0f;
if (!tkm_runtime_train_dataset(rt, next_batch, &loader, 0,
                               1e-3f, &average_loss)) {
    tkm_runtime_free(rt);
    return 1;
}

tkm_runtime_free(rt);
```

## 11. MNIST IDX example

`examples/mnist_idx.c` demonstrates a complete external C caller. It reads
standard uncompressed IDX images and labels, validates headers and dimensions,
converts image bytes from `[0, 255]` to host floats in `[0, 1]`, then calls
`tkm_load_file`, `tkm_runtime_step`, and `tkm_runtime_eval`.

```cmd
mnist_idx.exe <train-images-idx3> <train-labels-idx1> ^
  <t10k-images-idx3> <t10k-labels-idx1> [batch=64] [epochs=1]
```

Training requires complete fixed-size batches. Evaluation accepts a partial
final batch. Any reported accuracy depends on initialization, hardware, and
training settings and is not a guaranteed benchmark.

## 12. FFI examples in other host languages

The ABI is intentionally C-shaped: opaque runtime handles, fixed-width
integer types, `size_t` counts, and caller-owned flat buffers. The same
ownership rules apply to every language binding:

1. keep the native library loaded while the runtime exists;
2. allocate input/output buffers in host memory;
3. keep callback/user state alive for the entire dataset operation;
4. call `tkm_runtime_free` exactly once.

These snippets use the dynamic library name `tkm.dll` on Windows and
`libtkm.so` on Linux. Adjust the path and calling convention for the target
platform.

### C: inference and one backward/update step

```c
#include "tkm.h"
#include <stdlib.h>

int main(void) {
    TkmRuntime *rt = tkm_load_file("models/resnet_mnist.tkm", 1);
    if (!rt) return 1;

    size_t input_n = tkm_runtime_input_elements(rt);
    size_t output_n = tkm_runtime_output_elements(rt);
    float *input = (float *)calloc(input_n, sizeof(float));
    float *output = (float *)calloc(output_n ? output_n : 1, sizeof(float));
    uint8_t label = 0;
    if (!input || !output) return 1;

    /* Pure inference: only valid for a graph ending in a tensor output. */
    if (output_n != 0)
        tkm_runtime_forward(rt, input, output, output_n);

    /*
     * Training path: this performs forward + backward + SGD update.
     * The public ABI does not expose a backward-only/no-update call.
     */
    tkm_runtime_step(rt, input, &label, 1e-3f);
    if (!tkm_save_weights(rt, "resnet-after-step.bin")) return 1;

    free(output);
    free(input);
    tkm_runtime_free(rt);
    return 0;
}
```

### C++: RAII wrapper around the opaque handle

```cpp
#include "tkm.h"
#include <vector>

struct Runtime {
    TkmRuntime *p;
    explicit Runtime(const char *model, int batch)
        : p(tkm_load_file(model, batch)) {}
    ~Runtime() { tkm_runtime_free(p); }
    Runtime(const Runtime &) = delete;
    Runtime &operator=(const Runtime &) = delete;
};

int main() {
    Runtime model("models/llama3_style.tkm", 1);
    if (!model.p) return 1;
    if (!tkm_load_weights(model.p, "llama3-trained.bin")) return 1;

    const size_t input_n = tkm_runtime_input_elements(model.p);
    const size_t output_n = tkm_runtime_output_elements(model.p);
    std::vector<float> embeddings(input_n);
    std::vector<float> logits(output_n);

    const size_t written =
        tkm_runtime_forward(model.p, embeddings.data(), logits.data(),
                            logits.size());
    if (!tkm_save_weights(model.p, "llama3-after-inference.bin")) return 1;
    return written == output_n ? 0 : 1;
}
```

### Python: `ctypes` inference and training call

`ctypes` must use `c_size_t` for all `size_t` arguments and results. Do not
let Python's garbage collector move or release an array while a native call
is using it; keeping the array in a local variable for the call is sufficient
for these synchronous APIs.

```python
import ctypes as C

lib = C.CDLL("./tkm.dll")          # "./libtkm.so" on Linux
Runtime = C.c_void_p

lib.tkm_load_file.argtypes = [C.c_char_p, C.c_int]
lib.tkm_load_file.restype = Runtime
lib.tkm_runtime_input_elements.argtypes = [Runtime]
lib.tkm_runtime_input_elements.restype = C.c_size_t
lib.tkm_runtime_output_elements.argtypes = [Runtime]
lib.tkm_runtime_output_elements.restype = C.c_size_t
lib.tkm_runtime_forward.argtypes = [
    Runtime, C.POINTER(C.c_float), C.POINTER(C.c_float), C.c_size_t
]
lib.tkm_runtime_forward.restype = C.c_size_t
lib.tkm_runtime_step.argtypes = [
    Runtime, C.POINTER(C.c_float), C.POINTER(C.c_uint8), C.c_float
]
lib.tkm_runtime_step.restype = C.c_float
lib.tkm_load_weights.argtypes = [Runtime, C.c_char_p]
lib.tkm_load_weights.restype = C.c_int
lib.tkm_save_weights.argtypes = [Runtime, C.c_char_p]
lib.tkm_save_weights.restype = C.c_int
lib.tkm_runtime_free.argtypes = [Runtime]
lib.tkm_runtime_free.restype = None

rt = lib.tkm_load_file(b"models/resnet_mnist.tkm", 1)
if not rt:
    raise RuntimeError("Tokamak runtime creation failed")

try:
    if not lib.tkm_load_weights(rt, b"resnet-start.bin"):
        raise RuntimeError("checkpoint load failed")
    input_n = lib.tkm_runtime_input_elements(rt)
    output_n = lib.tkm_runtime_output_elements(rt)
    x = (C.c_float * input_n)()

    if output_n:
        y = (C.c_float * output_n)()
        written = lib.tkm_runtime_forward(rt, x, y, output_n)
        assert written == output_n

    labels = (C.c_uint8 * 1)(0)
    loss = lib.tkm_runtime_step(rt, x, labels, C.c_float(1e-3))
    if not lib.tkm_save_weights(rt, b"resnet-after-step.bin"):
        raise RuntimeError("checkpoint save failed")
finally:
    lib.tkm_runtime_free(rt)
```

### Rust: explicit FFI declarations

```rust
use std::{ffi::CString, os::raw::{c_char, c_float, c_int, c_uchar}, ptr};

#[repr(C)]
struct TkmRuntime { _private: [u8; 0] }

#[link(name = "tkm")]
extern "C" {
    fn tkm_load_file(path: *const c_char, batch: c_int) -> *mut TkmRuntime;
    fn tkm_runtime_input_elements(rt: *const TkmRuntime) -> usize;
    fn tkm_runtime_output_elements(rt: *const TkmRuntime) -> usize;
    fn tkm_runtime_forward(rt: *mut TkmRuntime, input: *const c_float,
                           output: *mut c_float, capacity: usize) -> usize;
    fn tkm_load_weights(rt: *mut TkmRuntime, path: *const c_char) -> c_int;
    fn tkm_save_weights(rt: *mut TkmRuntime, path: *const c_char) -> c_int;
    fn tkm_runtime_free(rt: *mut TkmRuntime);
}

fn main() {
    let path = CString::new("models/llama3_style.tkm").unwrap();
    unsafe {
        let rt = tkm_load_file(path.as_ptr(), 1);
        assert!(!rt.is_null());
        let checkpoint = CString::new("llama3-start.bin").unwrap();
        assert_eq!(tkm_load_weights(rt, checkpoint.as_ptr()), 1);
        let input = vec![0.0f32; tkm_runtime_input_elements(rt)];
        let mut output = vec![0.0f32; tkm_runtime_output_elements(rt)];
        let written = tkm_runtime_forward(
            rt, input.as_ptr(), output.as_mut_ptr(), output.len());
        assert_eq!(written, output.len());
        let saved = CString::new("llama3-after-forward.bin").unwrap();
        assert_eq!(tkm_save_weights(rt, saved.as_ptr()), 1);
        tkm_runtime_free(rt);
    }
}
```

For production Rust code, wrap the raw pointer in a `Drop` type and mark the
wrapper `!Send`/`!Sync` unless access is externally synchronized. The runtime
is not safe for concurrent calls.

### C#: P/Invoke declarations

```csharp
using System;
using System.Runtime.InteropServices;

static class Tokamak {
    [DllImport("tkm.dll", CallingConvention = CallingConvention.Cdecl)]
    internal static extern IntPtr tkm_load_file(
        [MarshalAs(UnmanagedType.LPStr)] string path, int batch);

    [DllImport("tkm.dll", CallingConvention = CallingConvention.Cdecl)]
    internal static extern nuint tkm_runtime_input_elements(IntPtr rt);

    [DllImport("tkm.dll", CallingConvention = CallingConvention.Cdecl)]
    internal static extern nuint tkm_runtime_output_elements(IntPtr rt);

    [DllImport("tkm.dll", CallingConvention = CallingConvention.Cdecl)]
    internal static extern nuint tkm_runtime_forward(
        IntPtr rt, float[] input, float[] output, nuint capacity);

    [DllImport("tkm.dll", CallingConvention = CallingConvention.Cdecl)]
    internal static extern int tkm_load_weights(
        IntPtr rt, [MarshalAs(UnmanagedType.LPStr)] string path);

    [DllImport("tkm.dll", CallingConvention = CallingConvention.Cdecl)]
    internal static extern int tkm_save_weights(
        IntPtr rt, [MarshalAs(UnmanagedType.LPStr)] string path);

    [DllImport("tkm.dll", CallingConvention = CallingConvention.Cdecl)]
    internal static extern void tkm_runtime_free(IntPtr rt);
}

using var model = new RuntimeHandle("models/resnet_mnist.tkm", 1);
if (Tokamak.tkm_load_weights(model.Ptr, "resnet-start.bin") == 0)
    throw new InvalidOperationException("checkpoint load failed");
float[] input = new float[(int)Tokamak.tkm_runtime_input_elements(model.Ptr)];
int outputCount = checked((int)Tokamak.tkm_runtime_output_elements(model.Ptr));
float[] output = new float[Math.Max(outputCount, 1)];
if (outputCount != 0)
    Tokamak.tkm_runtime_forward(model.Ptr, input, output, (nuint)outputCount);
if (Tokamak.tkm_save_weights(model.Ptr, "resnet-after-forward.bin") == 0)
    throw new InvalidOperationException("checkpoint save failed");
```

The `RuntimeHandle` in a real C# binding should implement `IDisposable` and
call `tkm_runtime_free` from `Dispose`; a finalizer is only a safety net.
`nuint` is available on modern .NET and matches native `size_t`.

## 13. Model patterns: inference versus backward/update

The three checked-in models intentionally cover different kernel families.
Use them as templates for how a host loader should shape its buffers:

| Model | Input graph shape | End of graph | Inference API | Training/backward API |
|---|---:|---|---|---|
| `resnet_mnist.tkm` | `28x28x1` | `FC(10) -> SoftmaxCE` | not a tensor-output graph; use `tkm_runtime_eval` | `tkm_runtime_step` with `B` images + `B` labels |
| `exotic_llama.tkm` | `1x256x512` | `FC(10) -> SoftmaxCE` | not a tensor-output graph; use `tkm_runtime_eval` | `tkm_runtime_step` with `B` embedding sequences + `B * 256` token labels |
| `llama3_style.tkm` | `1x128x4096` | `FC(128256)` logits | `tkm_runtime_forward` | no loss sink; add a host loss or a training graph before using `tkm_runtime_step` |

`tkm_runtime_step` is the public backward path: it executes the generated
forward and backward kernels and then applies SGD. Tokamak does not currently
export a backward-only function that returns gradients without updating
weights. For a numerical gradient probe, use
`tkm_get_grad_sample`, `tkm_perturb_tensor`, and `tkm_eval_current_loss`; those
are diagnostic tensor-index APIs, not stable named-parameter APIs.

The probe pattern is:

```c
/* rt must be a loss graph, such as resnet_mnist.tkm. */
float analytical = tkm_get_grad_sample(rt, node_id, element);
float epsilon = 1e-3f;
tkm_perturb_tensor(rt, node_id, element, +epsilon);
float plus = tkm_eval_current_loss(rt);
tkm_perturb_tensor(rt, node_id, element, -2.0f * epsilon);
float minus = tkm_eval_current_loss(rt);
tkm_perturb_tensor(rt, node_id, element, +epsilon); /* restore */
float numerical = (plus - minus) / (2.0f * epsilon);
```

This compares an analytical gradient already present in the runtime's
backward arena with a finite-difference estimate. The caller must establish
the same input/label state before each loss evaluation. `node_id` and
`element` are internal graph coordinates and should be discovered from
tooling/debug output rather than persisted as a long-term checkpoint ABI.

### 13.1 `resnet_mnist.tkm`: spatial CNN training and evaluation

The graph begins with augmentation, then two convolution/normalization/pooling
stages, a residual branch, and a gated fully connected head:

```text
NHWC [B,28,28,1]
  -> RandShift/RandRotate/RandScale/RandElastic/RandNoise
  -> Conv32 -> BN -> SiLU -> MixPool
  -> Conv64 -> BN -> SiLU -> MixPool
  -> residual Conv64 -> BN -> SiLU + skip
  -> Flatten -> (FC512 -> SiLU) * (FC512)
  -> LN -> SiLU -> Drop -> FC10 -> SoftmaxCE
```

```c
TkmRuntime *rt = tkm_load_file("models/resnet_mnist.tkm", 64);
size_t image_count = tkm_runtime_input_elements(rt); /* 64*28*28*1 */
float *images = calloc(image_count, sizeof(float));
uint8_t labels[64] = {0};

/* Forward + backward + SGD. */
float loss = tkm_runtime_step(rt, images, labels, 1e-3f);

/* Evaluation can consume a non-multiple-of-64 dataset. */
int correct = tkm_runtime_eval(rt, test_images, test_labels, test_count);

free(images);
tkm_runtime_free(rt);
```

The augmentation and dropout operators are runtime-aware and are bypassed or
adjusted during evaluation. This model therefore demonstrates why a host
should use `tkm_runtime_eval` rather than calling a training step with a zero
learning rate when it wants evaluation semantics.

### 13.2 `exotic_llama.tkm`: composable attention and FFN training

This model has four repeated transformer-like layers. Each layer combines
RMSNorm, Q/K/V projections, QK normalization, RoPE, GQA attention, residual
addition, a cosine-gated twin-branch FFN, DyT, and dropout:

```text
NHWC [B,1,256,512]
  -> repeat 4:
       RMSNorm -> { Q:FC512->QKNorm->RoPE,
                    K:FC128->QKNorm->RoPE,
                    V:FC128 }
       -> GQA(q=8,kv=2,d=64) -> FC512 -> SoftCap -> Drop
       -> + skip
       RMSNorm -> { gate:FC1024->SoftCap->CosGate->SiLU,
                    up:FC1024->ReLU2 }
       -> Mul -> FC512 -> DyT -> Drop
       -> + skip
  -> RMSNorm -> FC10 -> SoftmaxCE
```

It is a sequence-level classification/training graph whose terminal `FC(10) -> SoftmaxCE`
operates over `[B, 1, 256, 10]`. The host supplies precomputed `1x256x512`
embeddings (`B*1*256*512` floats) and `B*256` `uint8_t` labels per batch; the
tokenizer and embedding table remain outside Tokamak.

### 13.3 `llama3_style.tkm`: pure decoder inference

This graph is deliberately a tensor-output graph:

```text
NHWC [B,1,128,4096] precomputed embeddings
  -> repeat 32:
       RMSNorm -> Q/K/V FC -> RoPE -> causal GQA(q=32,kv=8,d=128)
       -> FC4096 -> + skip
       RMSNorm -> (FC14336 -> SiLU) * FC14336 -> FC4096 -> + skip
  -> RMSNorm -> FC128256 logits
```

The host owns tokenization, embedding lookup, sampling, and KV-cache policy.
For `B == 1`, the output contains `128 * 128256` floats. The final token's
logits begin at:

```c
size_t last = (128 - 1) * 128256;
```

```c
TkmRuntime *rt = tkm_load_file_inference("models/llama3_style.tkm", 1);
size_t input_n = tkm_runtime_input_elements(rt);   /* 1*128*4096 */
size_t logits_n = tkm_runtime_output_elements(rt); /* 128*128256 */
float *embeddings = calloc(input_n, sizeof(float));
float *logits = malloc(logits_n * sizeof(float));

size_t written = tkm_runtime_forward(rt, embeddings, logits, logits_n);
if (written == logits_n) {
    float *next_token_logits = logits + (127u * 128256u);
    sample_next_token(next_token_logits, 128256);
}

free(logits);
free(embeddings);
tkm_runtime_free(rt);
```

This model has no `SoftmaxCE` loss sink, so `tkm_runtime_step` is not a valid
language-model training entry point for it. To train it through the current
ABI, define a training DSL with a loss sink (or add a host-side training
integration that supplies the required loss/gradient graph); do not infer
backward support merely from the presence of backward kernels for individual
operators.
