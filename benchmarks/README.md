# Reproducing the benchmark inventory

Run `python scripts/bench/inventory.py` from the checkout. Add `--json` for
the expanded, versioned manifest. This check needs only the Python standard
library and local files. It never downloads models or launches a GPU workload.

## Two separate reference sets

* [Historical tables at dab739b](https://github.com/BSODsystem32/Tokamak/blob/dab739b175f1c22fd905a3c8d47b953eb1cfa974/docs/BENCHMARKS.md)
  contain 151 data rows and four console examples. `history.csv` assigns an
  inclusive line range, a primary reproduction requirement and benchmark
  work items to each group. The stable row key is `legacy-<line>` with
  three digits. Repeated citations keep separate keys. An entry identifies
  a nearby implementation, a recipe needs missing inputs or settings,
  external cases require assets, historical cases need old tools or traces,
  and functional cases supply no comparable speed.
* `coverage.csv` records the expected (family, workload) pairs for the
  PR09–19 comparison, from d86ed253ad to dab739b175. The original direct
  comparison recorded 802 clear, 66 uncertain and one over-limit point.
  Another 1,720 protected points lack a measurement. Status is frozen
  historical evidence. Only a matching raw observation can support a new
  timing. Never impute zero, drop unmeasured rows or count them as passes.

## Additional claims to reconcile

These sources refer to the same dab739b175 checkout. Keep them out of the
155-row denominator.

| Source | Claim to cross-check |
| --- | --- |
| README.MD L99–118 | 12 selected results. Verify version labels, especially Whisper and SmolLM2. |
| CHANGELOG.md L43–60 | v14.4.1 Conv1D, Im2Col and MoE ranges require the original shapes and implementations. |
| docs/CASE_STUDY_RESEARCH_TO_PROD.md L40–54 | Custom attention and Hybrid timings need their own batch and input definitions. |
| docs/BENCHMARKS.md L95, L125, L174, L232 | INT4 KV quality, staged SD loading, release labels and a different GDN timing hook. |

## Candidate inputs

`models.csv` pins selected **new** reproduction inputs from the named
Hugging Face publishers. Old rows did not preserve all weight revisions.
Each filename is relative to its exact repository revision. Sizes are in
bytes. LFS SHA-256 values come from publisher metadata. For files without
a published SHA-256, record the actual content hash at acquisition.
Keep assets outside the checkout. Verify all weight shards, their index,
configuration and tokenizer before use. Record the model identifier, revision,
file hashes, input and output expectations on both sides of a comparison.

Check available space before each batch, including temporary files and build
outputs. Leave at least 20% above the estimated peak. Report unavailable
assets or restricted models as blocked with a reason. A replacement format,
synthetic input, or a different device needs a separate recipe. In particular,
a SmolLM2 safetensors run cannot reproduce the old Q8_0 GGUF result.

Run `python -m unittest discover -s tests -p "test_bench*.py"` for offline checks.

## Timing the CLI

`bench` and `bench-all` select the same four cases. Each retains one unmeasured
training warmup. `run` executes exactly the requested steps, including the first
call, without an extra optimizer update. The GPU finishes outstanding work
before the host clock starts and again before it stops. The inference time
includes copies and conversions inside the public forward API.

Pass `--timing-json FILE` with a fresh output path to either command.
Check both the exit status and the complete `tokamak.timing.v1` document.
A requested weight load or save failure is fatal in this mode. A plain
`run` keeps its historical warning behavior for weight I/O. An incomplete
forward result, initialization failure or synchronization error invalidates
the timing. Ignore any partial output left by an I/O error.

Each case reports its ID, mode, optimizer, batch, measured steps, warmup count,
fusion groups, arena bytes and elapsed milliseconds. The rates derive only
from `elapsed_ms`. The CLI lists host setup through ignition and allocation
(`init_ms`), weight persistence (`save_ms`) and runtime teardown
(`release_ms`) separately. These host intervals exclude the warmup and
the pre-timing fence. The historical FusedK column is twice the fusion
group count. It is an estimate, not a count of executed kernels.

For hardware regression tests set `TKM_TEST_BENCH_GPU=1` and run
`python tests/test_bench_cli.py` after a core build.

## Paired CLI runs

Build both revisions in separate clean worktrees. Both executables must
support the same timing protocol. Start with a self-comparison by passing
one binary twice. The runner records the enclosing Git commit, installed
binary and available static-library hashes, device, driver, NVRTC, interpreter,
driver scripts, input hash, requested work and child process status. Retain
the original build command and toolchain log with the run. Git HEAD alone
cannot prove where a binary came from.

```sh
python scripts/bench/preflight.py /data/models --scratch-bytes 2147483648 --model Qwen/Qwen2.5-0.5B-Instruct
python scripts/bench/pairs.py collect --a ../old/tkm --b ./tkm --out ../sample --scratch-bytes 2147483648
python scripts/bench/pairs.py summary ../sample
```

Choose the additional disk estimate for your batch, in bytes. The sample
value is illustrative. The offline preflight expects one directory per
model basename under the supplied root. It exits 0 for ready, 2 when
blocked and 1 on integrity errors. It cannot authorize or download assets.

The default suite runs six pairs, alternating AB and BA. For a single DSL,
add `--model models/resnet_mnist.tkm --batch 4 --steps 10 --mode train`
or supply a tensor-output graph with `--mode infer`. Both use the same file.
Each invocation starts a fresh process with private, empty Tokamak and
driver cache directories. `--cache disabled` disables both. This controls
the process cache namespace. It does not flush the OS file cache.

The output path must be new. Each side records the command, UTC and
monotonic boundaries, exit code, stdout, stderr and timing document.
Only completed pairs with matching plan and file hashes can be imported
by passing `--resume-from ../interrupted` with a new output directory.
An incomplete pair restarts on both sides. Preserve the failed directory.
Hashes detect accidental drift, not a malicious rewrite of every file.
Use only your own trusted output directories.

Summary percentages are medians of paired elapsed-time changes, with
negative values indicating less time. The separate order medians expose
order bias. These are descriptive observations. Check thermal conditions,
output quality, version comparability and statistical uncertainty before
claiming a speedup. A new timer applied only on one side invalidates the
comparison. Keep private logs outside the repository.

## Community reports

After a core build, run `./scripts/bench_report.sh ./tkm` on Linux or
`.\scripts\bench_report.ps1 -TkmPath .\tkm.exe` on Windows. Both wrappers
use a shared Python 3.10+ standard-library reader. An explicit file must exist.
With no path, both wrappers first check the local file and then PATH.
A bare executable name can resolve on PATH. Choose the binary deliberately.

For a private record, append `--evidence ../evidence` or
`-Evidence ..\evidence` with a new directory. This keeps the resolved path,
commands, exit codes, executable hash, doctor result, timing JSON and logs.
Only share the Markdown output. The raw files contain machine-specific paths.
The report uses isolated caches, defaults CUDA_CACHE_DISABLE to 1 when unset
and leaves the caller's environment unchanged. A failure or missing case
prevents the report from being printed.

## Optional sensor trace

Run `python scripts/bench/telemetry.py --out ../trace --gpu-index 0 -- ./tkm bench`
from a trusted worktree. Use `tkm.exe` on Windows. Select the **physical
NVML index**, which can differ from a remapped CUDA ordinal. Keep the trace
private. It includes the command line and processor mask.

The sampler uses the installed NVIDIA driver and standard-library bindings.
It does not change the power mode, clocks, affinity or fan curve. It labels
missing values explicitly. On Windows, it reads available PDH counters and
an existing HWiNFO v2 sensor mapping. No mapping or elevated privileges
are required. On Linux, it reads accessible package sensors, RAPL energy
and CPU0 scaling frequency. Scaling frequency is not an effective core
clock. Check the actual SMT topology before associating P-core labels with
logical processors. An allowed processor mask does not establish residency.

* `telemetry.json` holds the process exit status, UTC and monotonic
  boundaries, sampling period, reader CPU time and trace hash.
* `samples.jsonl` contains NVML samples, read duration and optional CPU
  values. A hardware poll is usable once. Repeated, stale (>4 s), invalid or
  backward HWiNFO samples have no attributable temperature. Sub-poll work
  can only be interpreted over time windows.
* Compare changes of cumulative throttle counters within the same device
  session. A missing or decreasing counter has no valid delta. Report CPU
  thermal flags separately from PL1/PL2 and GPU thermal slowdown separately
  from a power cap. Align power-mode observations to UTC independently of
  dynamic power limits. Exclude mixed and unknown modes from formal pairs.

Use `python scripts/bench/overhead.py ../cost --exe ./tkm --period 0.25`
to collect six paired trials of the four built-ins. The control runs with
sampling off. The suite comparison uses the sum of completed timed windows.
Omit `--exe` for offline replay. On Windows the receipt records CPU groups
and physical core masks. Power-mode classification needs direct observations
bracketing the entire interval with no gap longer than eight seconds.

First run the same executable and workload in alternating order with and
without `--control`. That switch disables sampling but keeps the wrapper.
Use identical warmup and cache policy. Check sampling cost on the measured
interval rather than including reader initialization. If the conservative
upper bound exceeds 1%, try a longer period once. If the cost is still
uncertain, keep high-rate diagnostics separate from formal results.

## Studio timing

POST to `/api/graph/bench` with a DSL string, batch (1–512), steps
(1–200), warmup (0–20), and mode (`train`, `infer`, or `auto`).
The API defaults are 32, 20, 3 and auto. The UI and static generator request
25 steps by default. Inference needs a tensor output. Training requires a
loss sink. Auto chooses according to the graph. Training updates resident weights during warmup.

Version 1 times completed steps, including host calls and the final device
fence. Each inference call includes its input and output copies. The inputs
are synthetic. A null loss means the benchmark did not read a scalar loss.
`codegen_ignite_ms` includes source generation and runtime initialization.
`compile_ms` remains an alias. Failed runs have no timing fields.

Live responses use `source=live`. The static site requires an exact recorded
recipe, including mode, normalized DSL, batch, steps, warmup and learning
rate. Each new snapshot carries the binary digest, checkout revision, precision
and cache policy. Use a fresh build in the checkout being recorded. The
generator uses a private Tokamak cache and disables the CUDA driver cache.
Old snapshots without timing metadata are historical examples only.

## Audit event timings

Run `python scripts/bench/audit.py new-directory --exe ./tkm_audit`
(use `.\tkm_audit.exe` on Windows). Omit `--exe` to verify the saved
receipt and replay the log. The driver requires three passing hardware
cases and nine distinct `TKM_BENCH` rows. Run on SM 80 or newer.
A filtered CLI run is useful for debugging and cannot supply the full set.

Each version 1 row records CUDA event milliseconds per iteration, warmup
count per path, timed iterations, inputs and maximum absolute control error.
All rows are provisional until the process exits successfully. Column order
in `event_ms` follows the actual comparisons.

| Case | Shapes | Event columns | Correctness check |
| --- | ---: | --- | --- |
| L1.23 | 1 | Full GPU Mel call for a synthetic 30 s chirp | CPU reference, 128 bins |
| L1.23b | 2 + 3 | Baseline and W128 or HW and quarter-warp GEMV | Nonzero activation and packed weights |
| L1.23c | 3 | WMMA forward, MMA64 forward, WMMA backward, MMA64 backward | Nonzero O, LSE, dQ, dK and dV comparison at each timed shape |

FA2 event loops retain zero input for continuity. The separate nonzero
controls run outside those loops. Their LSE tolerance is 0.005 and tensor
limits are 0.005 for FP16 and 0.025 for BF16. The Mel measurement includes
the interval around the entire API. None of these timings is model throughput.

## Full steps and tensor inference

After building core in a clean checkout, build the host driver once per
engine. Use the same driver source for both engines. Record the actual core
build flags as well as the linked program's build receipt. Use fresh output
directories and a supported SM. Windows executables have an `.exe` suffix.

```sh
python scripts/bench/native.py train --engine . --sm 86 --out ../link-a
python scripts/bench/train.py ../moe-a --exe ../link-a/train --case moe16
python scripts/bench/train.py ../moe-a
python scripts/bench/train.py --help
```

The case list covers the four CLI DSL strings and all eleven shipped models.
The CLI names refer to the same graph definitions, with a separate workload
that supplies data and reads back loss. Add `--smoke` for three timed steps.
Each recipe calls two warmups first. Warmups advance the optimizer. The
training protocol checks those updates separately from the timed updates,
the loss series, final scaled gradient sum of squares, absolute weight
change, and exact weight-buffer restoration. These weight buffers do not
include optimizer state. Activation checkpointing is a different feature.

* The call timer includes a forward pass, backward pass, optimizer and loss
  readback for training. The pipeline timer adds batch preparation and final
  synchronization. Initialization, warmup, weight save and reload are separate.
* The language recipes time every input and next-byte label. `llama-corpus`
  reads the embedded corpus from the example. Other token rows use synthetic
  data. DiT and UNet use synthetic regression targets. Their step timings
  do not measure full image generation.
* The built-in, CIFAR and MNIST synthetic cases use fixed nonzero inputs.
  Real `cifar` needs `--data data_batch_1.bin`. Real `mnist` needs
  `--data train-images-idx3-ubyte --data train-labels-idx1-ubyte`.
  Both use sequential full batches, convert pixels to floats in [0,1],
  and report unused rows. No dataset files are downloaded by this driver.
* `encoder` and `llama3-8b` return full tensors. The 32-layer graph's
  main FP16 matrices alone require 15,009,316,864 bytes. Pass the measured
  `--free-vram-bytes` only with room for the model and its workspace.
* Build examples and use `python scripts/bench/tiny.py --exe
  ./tiny_llm_train_static --out ../tiny` for the actual byte trainer. Its
  opt-in `--bench-train` omits generation, reports the full loop and the
  loop after step one, and times neither checkpoint I/O nor console output.
  Learning-rate warmup stays in the timed workload. The adapter also starts
  a second process to load the trained safetensors. Add `--data corpus.txt`
  to use a private byte corpus. Treat all checkpoints and raw logs as private.
  Replay the two processes and verify the saved checkpoint with
  `python scripts/bench/tiny.py --out ../tiny`.
  Run `python tests/test_bench_train.py --check-tiny ./tiny_llm_train_static`
  to verify missing files, byte vocabulary and label shapes fail before timing.

## Language model runs

Build the core and the example support objects first. Use a new output directory
per binary and per trial. On Linux omit `.exe`. Select the actual SM on the
machine. The asset root contains publisher model basenames as in `models.csv`.

```sh
python scripts/bench/native.py llm --engine . --sm 86 --out artifacts/lm
python scripts/bench/llm.py artifacts/greedy --exe artifacts/lm/llm.exe --assets assets --model Qwen/Qwen2.5-0.5B-Instruct --mode natural --quant w4a16 --kv int4 --steps 48
python scripts/bench/llm.py artifacts/lookup --exe artifacts/lm/llm.exe --assets assets --model Qwen/Qwen2.5-0.5B-Instruct --mode ngram --quant w4a16 --kv int4 --steps 48 --control artifacts/greedy
python scripts/bench/llm.py artifacts/lookup --control artifacts/greedy
```

* For a fixed-length run use `--mode fixed --steps 128`. The first decision
  is in prefill. Subsequent inputs replay a fixed 128-ID tape, independent of
  predictions. Decode throughput uses `decisions - 1` including any terminal
  decision in a natural run. Visible output excludes EOS. JSON runs include
  mask construction and require a complete, parseable object. Text rendering
  and saving fall outside the measured interval.
* `natural` uses a repetitive English prefix for an explicit greedy control.
  `ngram` and `draft` require actual proposals. Use `--draft Qwen/Qwen2.5-0.5B-Instruct`
  with a vocabulary-compatible target for the latter. Draft prefill counts in
  total prefill. Compare token IDs with `--control` before making lossless claims.
* With a pinned HF or GGUF entry, use FP16, W8 or W4 storage as supported by
  the actual asset. AWQ and GPTQ imports use `--quant w4a16`. The live weight
  counts distinguish storage types, not instruction mix. Free memory before
  and after initialization is a pair of global snapshots, not peak allocation.
* `--model scale787 --mode fixed` uses 16 blocks (D=2048, 32/8 heads, FF=5632,
  32K vocabulary). `--model scale91 --mode forward` uses 8 blocks (D=1024,
  16/4 heads, FF=2688, vocabulary 4096). These are synthetic series with tied
  embeddings. Full forward uses 128 input tokens and no KV cache (`kv=-1`),
  copies the complete logits and includes two untimed warmups. Use
  `--quant bf16` for BF16 or `fp8_e4m3` / `fp8_e5m2` to probe FP8 storage.
  SM86 dequantizes FP8. A newer SM needs a separate dispatch trace.
  With the **train** binary, scale91 also supports `--mode train` with FP16 or
  BF16, B8 AdamW and two warmup updates.
* The fixed 16-label mean negative log likelihood checks the actual logits
  before sampling. It is a smoke check, not a corpus quality score. Keep
  different cache formats, precisions, prompt IDs, model sources, and decoding
  strategies separate. Do not infer equal quality from matching lengths.

## Fine-tuning and alignment

Build `align` with the same core, example objects and SM as the language
runner. Use a new folder for every trial. For example, on Windows:

```sh
python scripts/bench/native.py align --engine . --sm 86 --out artifacts/fit
python scripts/bench/align.py artifacts/small --exe artifacts/fit/align.exe --algo synthetic --model synthetic
python scripts/bench/align.py artifacts/pref --exe artifacts/fit/align.exe --algo dpo --model Qwen/Qwen3-0.6B --assets assets --data benchmarks/preferences.tsv
python scripts/bench/align.py artifacts/pref
```

The synthetic graph is an explicit B2, S16, W4A16 QLoRA control. The
other modes require a pinned model and a UTF-8 file with prompt, chosen
and rejected fields separated by tabs. They cycle through the specified
rows. `qlora` runs rank 16, alpha 32, S64. `sft`, `dpo` and `simpo` use
rank 8, alpha 16, S96 with either an HF asset or supported GGUF. For
multimodal SFT and DPO use SmolVLM-256M-Instruct, an explicit `--image`
matching the data, and S192. The separate encoder measurement prepares
64 image embeddings once. `benchmarks/colors.tsv` expects a red image.
The small examples exercise the code path and do not measure model quality.

`grpo` takes `benchmarks/rollout.tsv` with the arithmetic reward, S128,
four completions per update and a limit of 24 tokens each. Its rollout
time extends through the last reward callback, inside the call time.
The first call includes any lazy KV setup. Record EOS and length for each
completion. DPO and SimPO record the reward margin. GRPO records the
mean reward and surrogate objective.

All modes exclude one real warmup update from the timed pipeline, run
AdamW with LR 0.0002, count supervised labels separately from padded
positions and require the expected optimizer advance. The untimed check
saves the adapter, clears its FP32 master buffers, reloads from disk and
compares every element. Preserve the file locally for checked replay.
Never substitute demo data for missing model inputs.

## Paged KV and loopback serving

Use the synchronous microbenchmark to time the public API on a small
one-layer, 64-channel graph. It checks the output capacity, sequence,
context and page limits before the trial, then compares greedy results
against full logits on identical input IDs outside the measured window.
The four warmup calls extend the starting history. Run batches 1, 4 and
8. Options include `--cap`, `--history`, `--pages`, `--int8`, `--prefix`
for shared blocks and `--sample` for decoding with sampling.

```sh
python scripts/bench/native.py paged --engine . --sm 86 --out artifacts/kv
python scripts/bench/paged.py artifacts/kv8 --exe artifacts/kv/paged.exe --batch 8 --sample --prefix
python scripts/bench/service.py artifacts/serve4 --exe ./tkm_serve_static.exe --assets assets --batch 4 --clients 4 --requests 24 --shared
python scripts/bench/service.py artifacts/serve4
```

The service test uses a fresh loopback server, a generated process-local
API key, one new connection per request and closed-loop clients. Use
`--model` to select another pinned HF or GGUF asset. The default is
SmolLM2-135M with W8A16 storage, INT8 KV, 256 sixteen-token pages, a
512-token context, prefill chunk 64, and four prompt repetitions.
`--shared` repeats the same prompt. Distinct prompts may still share
template tokens. Inspect actual prompt lengths, cached tokens and peak
decode batch before comparing. Concurrency is separate from batch size.

The local opt-in `TKM_BENCH_TRACE=1` prints a server-generated response ID,
queue delay, time from enqueue to first sampled token, batch and token
counts, and completion status for paged chat requests. It leaves the HTTP
schema unchanged. The benchmark records client wall time through the
response body, reconciles traces with usage and counter deltas, and checks
a stream cancellation outside the timed group. The worker clears the
active-slot gauges under the queue lock before it sleeps after the last
decode. The client requires a drained queue and both gauges at zero before
and after the workload. The server's cumulative
TTFT gauge has a different origin. Recompute throughput from the whole
client interval. Display nearest-rank p95 from 20 successful requests and
p99 from 100. The paired unit is a complete request group.

Add `--stream` for a separate SSE series. Client times run from before the
HTTP call to the first and last nonempty content lines and to `[DONE]`.
The initial role frame carries no text. UTF-8 buffering can group tokens.
SSE does not carry usage, so the client checks IDs, text and terminal
frames, and reconciles the server's token traces against its metric deltas.
Nonstreaming HTTP responses include their own usage fields and expose
only complete-response latency to the client.

## Audio, vision and diffusion

Build the core and example objects, then build `media`. Keep raw text,
images and exact input files in the private evidence directory. An input
must match its explicit reference after case and punctuation normalization.

```sh
python scripts/bench/native.py media --engine . --sm 86 --out artifacts/media
python scripts/bench/media.py artifacts/asr --mode speech --exe artifacts/media/media.exe --assets assets --input inputs/jfk.wav --reference inputs/jfk.txt --gpu-mel
python scripts/bench/media.py artifacts/vlm --mode vision --exe artifacts/media/media.exe --assets assets --input inputs/red.ppm --reference inputs/red.txt
python scripts/bench/media.py artifacts/flow --mode tiny --exe artifacts/media/media.exe --arch dit --updates 300
python scripts/bench/media.py artifacts/sd --mode sd --exe artifacts/media/media.exe --assets assets --staged --width 768 --tile 512
python scripts/bench/media.py artifacts/asr
```

* Run `train.py` with `--case dit32` or `--case unet32` for the
  B32 versions of the B16 regression training workloads. Both use
  100 updates after two warmups. This tests the repository graphs and
  synthetic targets, separately from conditional image sampling.
* Speech uses Whisper Tiny on one English mono PCM16 segment at 16 kHz
  (up to 30 seconds). The explicit CPU and GPU Mel paths are separate.
  An unavailable GPU frontend invalidates a GPU trial. The timed interval
  includes Mel, encoder, cross context, and greedy decoding through EOS.
  RTF divides that interval by actual audio duration. The
  [upstream test clip](https://github.com/openai/whisper/blob/86098128c0b4f24f0e2aa2994de830614b474227/tests/jfk.flac)
  can be converted with `ffmpeg -i jfk.flac -ar 16000 -ac 1 -c:a pcm_s16le -map_metadata -1 -bitexact jfk.wav`.
  Pin the reference transcript independently of model output. Record word
  edits over case-folded word sequences, with reference length as the WER
  denominator. A nonzero edit count rejects the run. The single-clip result
  has no corpus-wide accuracy interpretation.
* SmolVLM asks for the dominant color in one word. A red raster pairs
  with a reference file containing `red`. Add `--split` to require actual
  extra crops. Vision, formatting, prefill and decode share a wall clock.
  The first decision belongs to prefill. Text rendering is outside it.
* The tiny DiT and UNet fixtures use the example's 16x16 RGB graphs
  with deterministic class stripes, one warmup and B8 conditional
  flow training. Sampling generates four 25-step CFG 2.5 images together.
  Use `--arch unet` to select the second graph.
* SD 1.5 uses 20 DPM-Solver++ steps, CFG 7.5 and seed 7777. Separate
  resident from `--staged`, 512 from 768, and whole-frame from tiled
  decoding. Validate each PNG by decoding back to exact pixel values.
  Divide the batch count by one generation interval. PNG checks and
  loading are separate. A valid file does not establish perceptual quality.
* `--warm` executes one additional untimed pass on the same loaded
  external model. Record process startup and cold or reused JIT caches
  independently. An absent reference, changed output or partial decode
  invalidates the sample. These compact checks do not replace a corpus.

### Compare saved images

Run `python scripts/bench/pixels.py artifacts/sd-fp16 artifacts/sd-w4`
after collecting matching SD runs. Both folders must use the same driver,
model revision, input assets, geometry, seed and denoising schedule. The
reference must use FP16. Choose whether to vary staging, tiling, warmup
or storage. The reader also supports repeated runs of the same tiny graph.
For each image it returns the maximum absolute difference, the sum of
absolute differences, the sum of squared differences and the RGB channel
count. Divide each sum by that count for MAE or MSE in 8-bit channel
units. These are consistency measurements. They cannot certify perceptual
quality or the cause of a difference.

## Attention coverage and resident pairs

`attention.csv` maps 1,146 keys to the original per-group iteration counts
and source identities in `attention-sources.csv`. Of these, 402 have an
integrated baseline and 744 were missing. The archive digests identify the
historical harnesses. The portable worker preserves the graph, dimensions,
directions, input formulas, seed and timing units and adds checked controls.
It is a new protocol. Do not pool observations with historical pairs.

Build each core first and use **one copy** of the following driver for both.
For example, run these commands from the newer checkout with Python 3.10+
and set the SM to match the device. On Windows use the .exe suffix.

```sh
python scripts/bench/native.py kernel --engine ../base --sm 86 --out ../kernel-a
python scripts/bench/native.py kernel --engine . --sm 86 --out ../kernel-b
python scripts/bench/kernels.py ../control --a ../kernel-a/kernel --case PR10:D64T64W0
python scripts/bench/kernels.py ../ab --a ../kernel-a/kernel --b ../kernel-b/kernel --case PR10:D64T64W0
python scripts/bench/kernels.py ../ab
```

Use a new directory for each run. Specify `--family PR12 --gaps` for that
family's missing points, or repeat `--case`. The combined score-hook family
is named `PR19 + PR11b`. Workers retain distinct device contexts and cache
directories, execute serially and can pin just their host caller with
`--cpu N` (Windows group 0 or Linux). Record topology before using this.
A/A runs use the same binary on both sides. There are six alternating pairs
by default. One pair is a smoke check, and three pairs are descriptive.
A single process executing nine timing groups is one observation per turn.

- A bare PR10 name measures one CPU submission of forward plus backward,
  including separate device-completion times. The six excluded warmups
  precede 19 single submissions. Other network points report the median
  of nine CUDA event intervals on the engine stream, in microseconds per
  direction. Each graph replay performs **four** directions. Both launch
  count and graph multiplier are recorded.
- The driver checks the live operator, score hooks, dtype, window, capture
  node count, nonzero input, output and input-gradient norms. Their squared
  L2 norms must agree within 0.5% across workers and after the run. This
  is a smoke check in addition to the separate numerical audit. Static
  dispatch identifies a family. Establish the exact kernel with a separate
  trace before attributing a change to an instruction or specialization.
- Use the language driver and its FP16 controls for W4 prefill and decode.
  The audit's projection rows and resident graphs have different scopes.

Keep the two build receipts, process and cache records, both transcripts
and every raw interval. Replay checks order, totals, denominators, controls
and file digests. Timing quality, power-mode eligibility and release
decisions require a separate analysis.

## Other operator controls

The same worker and replay command support `operators.csv` and
`operators-sources.csv` for 1,443 keys (467 integrated, 976 missing).
Rebuild both workers from the same driver version. Examples include
`--case PR16:QF2T16H1B`, `--case PR18:GF98T1H1F` and
`--case PR15:M16decode4096B1`. Keep these scopes separate.

| Family | Unit and checks |
| --- | --- |
| PR13 | Microseconds per synchronous local sum or concat API. Fresh buffers have their own first-call samples. Compare every element with per-shard forwards and check sentinels. This covers **one GPU** only. |
| PR15 | Microseconds per completed API batch, five groups after reset and five warmups. Fixed tokens, vocabulary 64 and a small embedding plus GQA graph. M-prefixed IDs use default prefix policy, the others disable it. Validate sequence lengths and outputs. Use the service driver for end-to-end latency. |
| PR16 | QKNorm forward or backward. Keep the historical over-limit point and compare actual cached image payloads when available. Identical images alone do not establish the cause of latency differences. |
| PR17 | Single 256-thread sampling launch with recorded vocabulary, distribution, top-k and top-p. Pattern 1 is the deliberate flat control. Check token, RNG state and greedy maximum. The random input sequence depends on the platform C runtime. |
| PR18 | GatedDeltaNet custom state, decay or chunked WY with generated gates. Verify live hook availability and dispatch conditions. |

The training and audit commands provide current controls for MoE, Plasma,
convolution, AdaLN, gradient norm, softmax cross-entropy and offload when
supported. Historical kernels without an independently recoverable source
and recipe stay unpaired. Do not infer a model gain from those controls.

## Startup and build timing

Build `startup` with the native builder. This diagnostic includes the
engine's NVRTC translation unit with two host-side API timers. Regular
Tokamak binaries have no added instrumentation. Use a clean trusted
checkout, a new output path and the device's SM.

```sh
python scripts/bench/native.py startup --engine . --sm 86 --out ../start-driver
python scripts/bench/startup.py ../starts --exe ../start-driver/startup --program gdn
python scripts/bench/startup.py ../starts
python scripts/bench/build_time.py ../build-study --source . --jobs 4
python scripts/bench/build_time.py ../build-study
```

On Windows use `startup.exe`. Each program runs ten processes covering
a cold start, unchanged restart, expression edit, edited restart, disabled
Tokamak cache with and without CUDA cache reuse, both disabled, and
Tokamak-only cold/restart. The tenth process performs eleven consecutive
ignitions in one process. Program choices include GDN, score, mixed and
simple graphs. The first two resident ignitions use different expressions.

`ready_ms` spans parsing through synchronized ignition. The calls to
`nvrtcCompileProgram` and `cuModuleLoadDataEx` are **inside** ignition.
Do not add them to the total. Driver loading can defer work. Record the
first synchronized forward separately and divide steady time by completed
forwards. Each version needs identical output and input-gradient bytes
across cache states. Every worker checks Tokamak hit and miss deltas
against the compile and load calls. The CUDA cache path or disable flag
is a policy, never evidence of a CUDA cache hit. See the
[NVRTC guide](https://docs.nvidia.com/cuda/archive/13.3.0/nvrtc/index.html)
and [module API](https://docs.nvidia.com/cuda/archive/13.3.0/cuda-driver-api/group__CUDA__MODULE.html).

Build timing makes a fresh copy of tracked files outside the checkout and
runs the platform build (Windows core or Linux all) four times. Check
object times, lengths and digests after a clean build, an unchanged build,
a C edit and a CUDA edit. Only the scratch copy receives the edits.
Archive logs and receipts separately from CI job durations, which also
include runner setup, cache extraction, scan and audit steps.

For a CI snapshot, save the GitHub Actions run object and the jobs pages
for that run attempt. Use the API responses for `actions/runs/{run_id}`
and `actions/runs/{run_id}/attempts/{attempt}/jobs`, without dropping
pagination fields. Then run the offline report once for each workflow.

```sh
python scripts/bench/ci_time.py run.json jobs-1.json jobs-2.json --out cost.json
```

Use only the actual pages. The report checks for missing jobs, duplicates
and mixed SHAs or attempts. It preserves conclusions, excludes skipped
jobs from the sum, and reports elapsed time from run creation to the last
active job's end. Reruns use the attempt start. Sum job seconds to compare
runner usage. Concurrent durations overlap and do not measure billed
minutes or total PR latency. Keep event, runner, cache state and workflow
configuration with each comparison.

## Decide what the evidence supports

```sh
python scripts/bench/decision.py ../ab --control ../control --modes ../modes.csv --telemetry ../ab-sensors --out ../report.json
python scripts/bench/legacy.py ../private-archive --out ../integration.json
```

The first command replays CLI, full or resident pairs, checks all available
process receipts and compares the exact workload with an earlier A/A
series. Use the same equipment, adapter, baseline executable, environment
and cache policy. The optional direct-mode CSV has ascending UTC
nanoseconds and a `mode` of `balanced`, `performance` or `unknown` in
columns `utc_ns,mode`. Each pair needs bracketing observations with no
gap over eight seconds. Mixed modes are never pooled. An unknown mode,
unstable control, invalid data or missing evidence cannot authorize a
performance claim. Read the per-workload decision, even when replay
succeeds.

Use separately timestamped `telemetry.py` captures for diagnostic windows
after qualifying sampling overhead on the same machine. Blank fields
stay null. An HWiNFO poll must be new, within four seconds and inside the
window. Short calls may have no sensor observation. Frequency, package
limits and throttling flags are distinct evidence. CPU frequency and
utilization from Windows PDH are machine-wide. Its optional RAPL package
reading is in milliwatts and stays separate from HWiNFO watts. Unavailable
temperature or throttling data remains unknown. GPU limit counters require
two observations inside the window and no missing value or reset in between.
Associations alone
cannot identify a cause. Raw traces, absolute paths and device identities
belong in the private archive.

Compute median paired time change as `100 * (B/A - 1)` and report the
absolute difference, median of A/B, MAD in percentage points and both
orders. Use six alternating pairs by default. The two-sided sign interval
uses the narrowest symmetric order statistic with nominal coverage of at
least 95% (full range for six). Its upper end must be at most -3% for a
target or +2% for a protected workload. A lower end above +2% is over the
limit. An A/A control must be entirely inside ±2%. Three pairs are only
descriptive. A preselected unresolved point can have one independent
12-pair confirmation. Publish both rounds and keep conflicting decisions
unresolved. These are per-point checks. No independence across the entire
matrix is assumed.

### Whole-workload pairs

Build a train or llm driver per engine with the same checkout of these
tools. Use the same probe executable on the same machine for both series.
It supplies device metadata. Each linked driver has its own build receipt
and each measured process gets a fresh cache.

```sh
python scripts/bench/full.py ../control --doctor ./tkm --case hybrid16 --a ../link-a/train
python scripts/bench/full.py ../ab --doctor ./tkm --case hybrid16 --a ../link-a/train --b ../link-b/train
python scripts/bench/full.py ../ab
```

Use `--model Qwen/Qwen2.5-0.5B-Instruct --quant w4a16 --kv fp16
--assets assets --steps 128` with the llm binaries for fixed-token
generation. Compare the resulting directory pair using `decision.py`.
Training clocks are microseconds per step. Prefill and generation are
microseconds per request. Decode is per decision after the first. The
launcher records its allowed CPU set. It cannot certify core residency.

Before comparing times require the same inputs, SM, math mode and
precision. Each loss or fixed-input control NLL must differ from the
first A result by at most 0.001. Require aggregate gradient sum of squares,
parameter change or inference output sum of squares within 1% of the
reference. Fixed prediction IDs, prompt, stop condition, model storage
counts and vocabulary must agree exactly. These are local comparison
checks. Continue to validate numerical accuracy with the hardware audit.
Compare every run within its own series and against the first A of the
control series. The report retains the maximum absolute loss difference,
the first affected step (one-based) and any other failed checks. A failed
comparison records `incomparable` and preserves the observations. A failure
in the same-binary control prevents attribution to a change in code.

### Decision rules

`legacy.py` is specific to the original private PR09–19 archive. It
verifies 51 receipt and raw file pairs, 9,368 paired intervals, 181 pairs
of cached QKNorm images and the original coverage join. Historical
binary64 division is preserved, including the upper endpoint just above
+2% at `QF2T16H1B`. Current comparisons form ratios from serialized
decimal inputs before display rounding. An identical cubin payload alone
does not prove the absence or cause of a timing regression. The archive
is optional for the ordinary offline tests.

## Reproduce a published measurement

Start with [the report](../docs/BENCHMARKS.md) and [the detailed tables](RESULTS.md).
Run these commands from
the checkout containing the report to verify it without a GPU. The final
command retrieves the older observations for one particular shape.

```sh
python -B scripts/bench/publish.py
python -B scripts/bench/publish.py --list
python -B scripts/bench/publish.py --job train-1-moe16
python -B scripts/bench/publish.py --job fAB-hybrid16 --key hybrid16:pipeline
python -B scripts/bench/publish.py --job legacy --key PR16:QF64T8192H1B
```

### Inputs

Use a private scratch directory outside Git. In the following example,
`/scratch` is a placeholder for that directory. The
[public Whisper test clip](https://github.com/openai/whisper/blob/86098128c0b4f24f0e2aa2994de830614b474227/tests/jfk.flac)
has SHA-256 `63a4b1e4c1dc655ac70961ffbf518acd249df237e5a0152faae9a4a836949715`.
Supply that file yourself. The optional external decoder is only needed
to reconstruct the ASR fixture.

```sh
ffmpeg -v error -n -i /scratch/jfk.flac -ar 16000 -ac 1 -f s16le /scratch/jfk.pcm
python -B scripts/bench/fixtures.py /scratch/inputs --create --pcm /scratch/jfk.pcm
```

Creation requires a new folder. Omitting `--pcm` still creates two
deterministic red-dominant PPM images, a color label and the 22-word
reference transcript. The transcript is also the short repeated training
sample for the text variant of `tiny`. That variant tests the byte
reader and training loop. It cannot measure generalization.

Place the following **uncompressed** files under `/scratch/inputs/vision`.
The last column identifies the downloaded archive before extraction.

| Source | File to keep | Archive MD5 |
| --- | --- | --- |
| [MNIST training images](https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz) | `train-images-idx3-ubyte` | `f68b3c2dcbeaaa9fbdd348bbdeb94873` |
| [MNIST training labels](https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz) | `train-labels-idx1-ubyte` | `d53e105ee54ea40749a09fcbcd1e9432` |
| [CIFAR-10 binary training batch](https://www.cs.toronto.edu/~kriz/cifar.html) | `data_batch_1.bin` | `c32a1d4ab5d03f1284b67883e8d87530` |

Run `python -B scripts/bench/fixtures.py /scratch/inputs` to check each
of the eight SHA-256 digests in the manifest. This command fails on a
missing file even if other fixtures match. A single recipe needs only its
own inputs. Model assets are separate. Use the [pinned model list](models.csv)
and the asset instructions above. Keep weights out of the repository.

### Interpret a saved recipe

1. Read `benchmarks/baseline.json` and the manifest under
   `benchmarks/runs/<first 12 characters of sha>/`. Check out each listed
   source revision in its own directory. Build core for each required engine
   and the examples for C. Use C's `native.py` to build the same benchmark
   driver against each matching `--engine` with `--sm 86` and a fresh
   `--out`. Compare the environment and binary hashes before reusing results.
   Different compilers or paths can produce different binaries.
2. Inspect a job with `python -B scripts/bench/publish.py --job NAME`. For
   collected jobs, `commands` gives collection and replay argument arrays.
   Treat them as data and review the paths. Use a new directory for `@out`.
   Resolve `@work` and `@code` to C's checkout and `@bm` to your
   private scratch root. Resolve each `@prior:NAME` to the corresponding
   output directory, after running the declared dependencies in order.
   Use the first letter of `@exe:KEY` to select engine A, B or C. The
   remaining letters are the native driver name, except for `cli` (`tkm`),
   `audit` (`tkm_audit`), `serve` (`tkm_serve_static`) and
   `tiny` (`tiny_llm_train_static`) on the measured Windows build.
3. Run the named adapter in C's checkout with a fresh output directory,
   once per job. For example, for `train-1-moe16` use the train executable
   from C. Set separate empty `TKM_CACHE_DIR` and `CUDA_CACHE_PATH`
   directories for the job. Cache-sensitive adapters also manage their own
   inner directories. Retain the exact arguments, status, stdout and stderr.

   ```sh
   python -B scripts/bench/train.py /scratch/run1 --exe /scratch/Ctrain/train.exe --case moe16
   python -B scripts/bench/train.py /scratch/run1
   ```

4. For other adapters the pattern is `python -B scripts/bench/SCRIPT.py OUT ARGS...`.
   Use `pairs.py collect --out OUT` or `tiny.py --out OUT` as appropriate.
   Replay with the same script and output path but no executable or workload
   arguments. Use `pairs.py summary OUT` for pairs and retain `--control`
   for language jobs that depend on a greedy reference. Offline replay checks
   the saved evidence. It does not issue a second GPU measurement.
5. To compare runs, keep device, power mode, affinity, precision, cache policy,
   observer period and validation checks consistent. This study used Windows
   logical processor 4 for the workload process and its children. Build jobs
   and the observer calibration have separate policies. Run controls before
   comparisons and keep alternating pair order. A failed replay, missing
   control, inadequate measurement stability or quality mismatch cannot
   substantiate a performance claim.

### Evidence boundaries

`series.jsonl` records one row per declared job, including exclusions and
failed runs. Each timing array stores **milliseconds, denominator, unit**.
Divide only by that denominator. A stored percentile already represents
one point in the distribution and uses a denominator of one. Auxiliary numbers in `values`
are counts, diagnostics and quality results. `pairs.jsonl` preserves the
order and the two values for each pair in its own clock units. The
historical observations in `legacy.jsonl` use their original protocol.
All four data files can be verified without downloading checkpoints.

For GRPO, `values` also contains one `rollout.I.length` and
`rollout.I.eos` pair per completion. Indices start at zero in step and
group order. Four completions make one update. Sum lengths for
`generated` and EOS flags for `ended_eos`. Length excludes the prompt
and includes a sampled EOS. A zero flag requires all 24 decisions.
The warmup is excluded. Token identities and model outputs stay private.

Each `requests.jsonl` row identifies a timed HTTP request by job and
zero-based index. Client nanosecond timestamps are offsets from the
start of that job's measured window. The client latency ends when the
body has been read. The first and last nonempty SSE content have separate
offsets. The server records queue, first token and elapsed times in
milliseconds. `cached` counts matched tokens. The aggregate generation
rate uses `window_ns` in the job, including concurrent requests only once.
Percentiles select the nearest rank within each job. p95 requires 20
completed requests and p99 requires 100. The warmup, cancellation check
and shutdown request are outside the timed population.

The catalog and receipt hashes identify private records. The public copy
omits host paths, full logs, weights, sensor traces and request bodies.
It supports recalculating the reported numbers and checking coverage.
It does not independently attest to the machine, authenticate the operator
or recover the private artifacts.

## Static Studio examples

The [demo](../docs/studio/index.html) serves seven saved measurements
from the revision in [baseline.json](baseline.json). Each includes its
binary and graph hashes. Six examples train and one runs inference. They
share neither the CLI warmup nor its timing contract. Running the static
page does not perform a CUDA measurement. Launch the local Studio with
`tkm studio` for a live device.

To regenerate a private preview, build at the desired clean revision,
use a fresh cache directory, and run
`python scripts/build_studio_demo.py --tkm ./tkm --out ../preview.html`
(on Windows use `./tkm.exe`). Verify that all graph hashes, the binary
and measured commit agree, then review the data before updating the demo.

## Checking and proposing a baseline

1. Run `python -B -m unittest discover -s tests -p "test_bench*.py"` and
   `python -B scripts/bench/publish.py`. Hosted CI validates the archived
   evidence and negative controls. Linux also links the drivers with the
   selected CUDA toolkit. None of those steps certifies GPU performance.
2. For an optional hardware sample dispatch **Trusted benchmark sample**
   on main from the upstream repository with a trusted, isolated Linux GPU
   runner. Never run a PR or an artifact from a fork on this machine. Use
   a fresh checkout and a supported architecture. Local equivalent after
   building is `python scripts/bench/hardware.py ../sample --tkm ./tkm
   --exe ./tkm_audit`. On Windows add the executable suffixes.
3. The resulting sample records a build, hardware identity and all nine
   timing rows. No speed threshold is applied. Each rerun gets a new
   attempt path. Only the allowlisted JSON and Markdown summary are sent
   as the workflow artifact. Keep local logs private.
4. To propose a change, freeze a candidate revision in a **new** directory.
   Collect the same workloads and controls again, documenting exclusions
   and input or protocol changes. Replay the recorded commands offline,
   inspect checksums, units, counts, power-mode coverage, measurement
   costs and per-case decisions. Bring the new dataset, regenerated tables
   and limitations to review in a PR. Retain the old evidence unmodified.
   Neither this workflow nor the release workflow replaces a baseline.
