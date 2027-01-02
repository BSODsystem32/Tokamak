# Tokamak benchmarks

[Measured revision `6344a85ec1a3`](https://github.com/BSODsystem32/Tokamak/commit/6344a85ec1a3ebd65172c7b5c5202b5b7e3c84ae) · RTX 3060 Laptop GPU · 6 GiB · SM86

**The whole-model comparisons did not establish a speedup or a regression.**
One static attention backward workload met its speed goal. In the full
training and language tests, repeated runs of the same build often disagreed
on timing or numerical results. The controls make those limits visible.

[All measurements](../benchmarks/RESULTS.md) ·
[Run a workload](../benchmarks/README.md#reproduce-a-published-measurement) ·
[Machine-readable results](../benchmarks/runs/6344a85ec1a3/manifest.json) ·
[Earlier tables](BENCHMARKS-14.4.md)

Of 608 registered jobs, **595 completed collection and offline
replay**. The [status table](../benchmarks/RESULTS.md#collection-status)
identifies failed or blocked jobs and their causes. These counts include
controls and repetitions. They do not count independent models.

## Selected measurements

These are **single-revision** results on C. Each entry gives the median and
range across three fresh processes in performance mode unless noted.
Use the job stem in the [tables](../benchmarks/RESULTS.md) to find the
individual runs. Replace `N` with 1, 2 or 3.

| Workload | Metric | Median [min, max] | Job |
| --- | --- | --- | --- |
| MNIST, B32, real training images | ms/update including input preparation | 1.1522 [1.1126, 1.1638] | `train-N-mnist` |
| CIFAR-10, B32, real training images | ms/update including input preparation | 2.0734 [2.0320, 2.4017] | `train-N-cifar` |
| MoE, B16, synthetic tokens | ms/update including input preparation | 1.1664 [1.1664, 1.2867] | `train-N-moe16` |
| Hybrid SSM, B16, synthetic tokens | ms/update including input preparation | 1.6489 [1.4832, 1.6848] | `train-N-hybrid16` |
| MoE, B32, synthetic tokens | ms/update including input preparation | 1.6419 [1.4961, 1.8051] | `train-N-moe32` |
| Qwen3 0.6B, FP16 weights and KV | fixed output tokens/s | 134.32 [125.85, 142.11] | `language-N-qwen3` |
| SmolLM2 135M, FP16 weights and KV | fixed output tokens/s | 341.44 [317.80, 350.03] | `language-N-smol` |
| Qwen3 0.6B GRPO, including rollout | ms/update | 949.79 [946.65, 974.66] | `align-N-grpo` |
| Qwen3 1.7B, FP16 weights and KV | fixed output tokens/s | 59.78 [59.50, 60.37] | `qwen17fp16-N-qwen17fp16` |
| Qwen3 1.7B, W4A16 and FP16 KV | fixed output tokens/s | 124.31 [118.42, 127.23] | `qwen17-N-qwen17` |
| One-layer paged decode, B8, 64 steps | aggregate tokens/s | 52994.94 [49642.23, 54246.48] | `paged-N-b8-0` |
| SmolLM2 135M, four streaming clients | HTTP output tokens/s | 965.93 [938.08, 966.21] | `service-N-serve4-sse` |
| Whisper tiny, FP16 with GPU Mel | ms/clip | 194.38 [184.90, 255.34] | `media-N-gpu` |
| SmolVLM 256M, FP16 | ms/request | 63.49 [60.75, 64.34] | `media-N-vision` |
| Stable Diffusion 1.5, FP16, 512 × 512, 20 steps | ms/image | 20199.11 [19983.81, 20212.94] | `sd-N-resident-fp16` |

The vision, MoE and Hybrid training rows use 100 measured updates
after two warmups. Each GRPO run measured ten updates after one real
warmup and produced 483 new tokens across 40 completions. All 40
ended in EOS. This count includes each sampled EOS and excludes the
prompt. The archived 1,819.8 ms/update has no per-completion lengths
or matching recipe, so the two numbers cannot establish a speedup.

A generation rate divides emitted tokens by prefill plus decode time. The first
decision occurs in prefill. Fixed-length runs then feed a predetermined token sequence. Natural runs
feed model predictions and can terminate early. Decode latency in the
tables uses decisions after the first, including a terminal decision.
Model loading and text rendering are outside the generation clock.

### Reading the MoE and Hybrid results

The [v14.4.0 measurements in §7.9](BENCHMARKS-14.4.md) list **3.332,
3.500 and 3.539 ms/step** for MoE B16, Hybrid SSM B16 and MoE B32,
respectively. [PR #79](https://github.com/BSODsystem32/Tokamak/pull/79)
identifies the build and model files. The individual commands and raw
timing boundaries did not survive with those rows. Even with the same
model definitions, dividing those numbers by the current rows **does
not measure a 2–3× engine speedup**.

* At the recorded revision, [`tkm run`](https://github.com/BSODsystem32/Tokamak/blob/c1edcab24deb4f1c1317662ffbe82d4d9977d7fc/src/main.c#L744-L778)
  timed an extra step before the loop, first graph capture and
  instantiation, the requested loop and runtime teardown. It divided by
  the requested step count. That path used resident data without a loss
  readback on each step. The use of that CLI for any particular
  historical row remains unconfirmed.
* The current [token driver](../benchmarks/native/train.cu) creates
  synthetic tokens and next-token labels on every step, uploads them
  and waits for the loss. It times 100 AdamW updates **after** two real
  warmup updates and excludes teardown. The two warmups together took
  median times of 234, 258 and 225 ms in the same order. Their scale
  matters for short runs, but the old data cannot identify their share
  of the difference.
* [PR #85](https://github.com/BSODsystem32/Tokamak/pull/85) profiled
  a separate `BenchMoE` shape at B4. Its kernel results do not quantify
  either of these end-to-end workloads.

### Precision and decoding

* Qwen2.5 0.5B with FP16 KV and 128 fixed decisions produced **183.8,
  250.4 and 285.78 tokens/s** with FP16, W8A16 and W4A16 weights. The
  corresponding negative log likelihoods were **0.49832, 0.49811 and
  0.68008**. This check covers only 16 fixed labels. The three timings
  cannot establish equal quality. The 91M and 787M scale models are
  synthetic. FP8 storage on this SM uses dequantization.
* For the 1.5B Qwen2.5 checkpoints, FP16, AWQ and GPTQ gave
  **70.16, 150.17 and 149.33 tokens/s** on 128 fixed decisions with
  FP16 KV. The 16-label NLL values were 0.33173, 0.34556 and 0.34260.
  Each quantized run used 112 W4 matrices and two FP16 matrices. See the
  `qwen15-fp16`, `awq` and `gptq` rows in the
  [language table](../benchmarks/RESULTS.md#language-workloads).
* Two speculative paths took longer on these short prompts. The Qwen2.5
  0.5B n-gram run produced 139.87 tokens/s versus 260.02 for greedy decoding.
  With Qwen2.5 1.5B, adding a 0.5B draft yielded 78.56 versus 134.15
  tokens/s. All three replicates of each matched their own greedy control
  token for token over 48 decisions. The draft's prefill counts in the
  request. Different prompts or batch sizes need separate tests.
* For Qwen3 1.7B with W4A16 and INT8 KV, all three runs of each
  speculative method matched the 64-decision greedy output. On this
  prompt, greedy, n-gram and a 0.6B draft produced **114.29, 133.80
  and 84.39 tokens/s** respectively. Both methods accepted all 50
  proposed tokens per run. Acceptance alone cannot predict latency.
* GDN preparation took **651.70 ms** cold, **20.37 ms** after restart and
  **653.13 ms** after an edit, across six runs. Preparation stops before
  execution. The first call after restart still took 152.07 ms, versus
  0.130 ms per subsequent step. These observations describe C's cache states.
* A separate [local build sequence](../benchmarks/RESULTS.md#local-builds)
  took 67.09 s for a full build, 3.17 s without edits, 4.22 s after one
  C edit and 24.89 s after one CUDA edit. Each build case ran once. The
  measurements include host work and cannot predict hosted CI time.

### Decode loop and HTTP service

The B8 paged benchmark runs an embedding, three projections and a single
GQA layer with a vocabulary of 64. Its denominator is 512 decoded tokens
in 64 batches. The small graph cannot predict HTTP throughput.

The HTTP runs used the SmolLM2 135M base checkpoint, W8A16 weights and
INT8 paged KV. All 27 runs completed 104 timed requests each, **2,808
requests and 89,856 output tokens**. The warmup, deliberate cancellation
and shutdown requests are outside those totals. The
[request records](../benchmarks/runs/6344a85ec1a3/requests.jsonl) retain
relative timings and counts. Streaming counts come from request traces
reconciled with the server's aggregate counters. Each client measured the
time until the first content and the time until it read the response body.

| Four streaming clients | Output tokens/s | First content p50 (ms) | Body p95 (ms) | Body p99 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Shared, 51 input tokens | 965.93 | 8.02 | 166.10 | 199.61 |
| Distinct, 164 input tokens | 446.08 | 123.52 | 314.23 | 325.30 |

These are medians of three runs per row. Percentiles use 104 completions
within each run. Compare `serve4-sse` and `serve4-sse-var` in the
[HTTP table](../benchmarks/RESULTS.md#http-service). Along with the prompt,
the prefill chunk size changed from 64 to 32. Matched prefix tokens per
run dropped from 4,944 to zero and prefill chunks rose from 104 to 624.
The two rows cannot isolate the cost of any one change.

### Speech, vision and image generation

For the same 22-word clip, the FP16 speech request took 253.67 ms with
CPU Mel and 194.38 ms with GPU Mel. The corresponding Mel stages took
63.86 and 1.99 ms. Both produced zero word errors across three runs each.
The vision check used a generated red-dominant image. These fixtures
exercise the paths but give little evidence of general model quality.

The small diffusion jobs train for 300 updates before sampling. Even at
the same revision, the two subsequent UNet runs differed from the first
by a mean absolute 14.32 and 11.82 RGB levels per channel. The corresponding
DiT differences were 0.64 and 1.07. The [pixel comparisons](../benchmarks/RESULTS.md#image-checks)
include training variation. They cannot isolate the sampler.

Stable Diffusion 1.5 used a single image, a fixed prompt, seed 7777,
guidance 7.5 and 20 DPM-Solver++ 2M steps. After initialization, the
first FP16 image at 512 × 512 took **20.20 s** with resident weights.
The second image in a separate warmed run took **19.67 s**. Staging
weights took **79.16 s** on the first image. The staged 768 × 768 run
with 512-pixel VAE tiles took **153.55 s**. These medians use three runs
each and exclude PNG writing and validation.

W4A16 took **20.37 s** resident and **70.32 s** staged at 512 × 512.
Against the first FP16 image at each size, mean absolute RGB differences
per channel were 14.96 at 512 and 17.26 at 768 on a 0–255 scale. Every
FP16 repeat at the same size matched its reference pixels. This
single-prompt check provides no general image-quality ranking.

## CUDA Graph Replay

The next two tables use revision C in performance mode, the same static
library and the same built-in networks. Both measure host wall time per
step. Neither is a CUDA Event measurement of kernels alone.

[`tkm bench`](../src/main.c) performs one warmup step, drains the device
and submits training graph replays with null input and label pointers.
The [timer](../src/tkm_measure.h) waits once at the end of the measured
loop. The step cost includes host submission and the final wait. There is
no per-step input upload or loss readback. Initialization and teardown
are outside the interval.

The `cli-recovery` control pools both sides of six interleaved pairs of
the **same executable**. Each row gives all 12 observations as a median
and range. The separate A/A column shows the median paired change and
its six-pair interval in percent. Stability tests repeatability only.

| Network | Batch | Steps/run | Runs | ms/step, median [min, max] | A/A change (%) [interval] | Control |
| --- | --- | --- | --- | --- | --- | --- |
| ResNet | 512 | 200 | 12 | 5.5770 [5.5356, 5.6739] | +0.47% [-1.60, +0.75] | stable |
| ConvNeXt | 256 | 200 | 12 | 7.1090 [7.0112, 7.1309] | +0.07% [-0.39, +1.59] | stable |
| SIREN | 1024 | 300 | 12 | 1.0878 [1.0710, 1.0960] | +0.21% [-0.53, +0.82] | stable |
| Exotic LLaMA | 32 | 100 | 12 | 36.7637 [36.0719, 37.1083] | -0.05% [-1.85, +1.49] | stable |

## End-to-End Training

The [native training driver](../benchmarks/native/train.cu) uses two
warmup updates. Each timed step uploads fixed synthetic inputs and labels,
converts inputs on device, runs forward, backward and SGD, copies the loss
back and waits on the training stream. The clock includes per-step host
work and a final wait. Dataset I/O, model initialization, save/reload
checks and destruction are outside the interval.

These are three fresh processes per network (`train-N-builtin-*`), using
`pipeline_ms / steps`. They have no paired control against Graph Replay.
The two tables were measured separately. A difference between them cannot
isolate transfer, synchronization or any other single cost.

| Network | Batch | Steps/run | Runs | ms/step, median [min, max] |
| --- | --- | --- | --- | --- |
| ResNet | 512 | 200 | 3 | 6.5348 [6.4339, 6.5609] |
| ConvNeXt | 256 | 200 | 3 | 8.3086 [8.0038, 8.3653] |
| SIREN | 1024 | 300 | 3 | 1.5967 [1.5775, 1.6558] |
| Exotic LLaMA | 32 | 100 | 3 | 42.5938 [41.8356, 43.9484] |

The archived SIREN value of **1.133 ms/step** also has a different
[CLI timing boundary](https://github.com/BSODsystem32/Tokamak/blob/4481ff9356374f40f373c1d82f6b1f0841b8aa7b/src/main.c#L454-L464).
That timer did not drain the warmup before timing and included release.
Comparing it with the current end-to-end figure cannot establish a 41%
regression.

## Paired comparisons

| ID | Engine revision | Purpose |
| --- | --- | --- |
| A | [`d86ed253ad5e`](https://github.com/BSODsystem32/Tokamak/commit/d86ed253ad5e088f4dcd7e2e25588a4ef6314b9f) | Reference before the earlier optimization series |
| B | [`dab739b175f1`](https://github.com/BSODsystem32/Tokamak/commit/dab739b175f1c22fd905a3c8d47b953eb1cfa974) | Integrated engine before the benchmark work |
| C | `6344a85ec1a3ebd65172c7b5c5202b5b7e3c84ae` | Engine and benchmark drivers for this snapshot |

The same driver sources were linked against each relevant engine. A/B covers
eight training recipes and two fixed-input language recipes. B/C covers
Hybrid B16, MNIST and Qwen2.5 0.5B W4. Kernel comparisons use A/B.
The [paired workloads table](../benchmarks/RESULTS.md#paired-workloads)
keeps each clock separate.

* **14 of 29 whole-workload clocks were incomparable.** Repeated training
  on the same build exceeded at least one numerical bound for Hybrid B16,
  MoE B16/B32, DiT B16 or MNIST. Individual losses and fixed-input control
  NLL must agree within 0.001, gradient squared sums and parameter update
  norms within 1%, and fixed-input predictions exactly.
* **13 clocks had unstable controls.** This includes all nine language
  timings. A median from one of those comparisons cannot support an
  attribution to the implementation.
* **Two clocks were inconclusive.** UNet B16 passed its A/A check.
  Pipeline time changed by +1.29% with an interval of −3.25% to +7.96%.
  The training API changed by +1.28% and also crossed the limit.

### Kernel coverage

The [coverage list](../benchmarks/coverage.csv) has 2,589 historical keys.
The [archived observations](../benchmarks/runs/6344a85ec1a3/legacy.jsonl)
account for 9,368 pairs on 869 of them. The original method classifies
802 as clear, 66 as uncertain and one as over the limit.

| New A/B cohort | Keys | Clear | Uncertain | Unstable control | Ineligible |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previously unmeasured | 1,720 | 417 | 83 | 1,214 | 6 |
| Previously uncertain | 66 | 3 | 2 | 61 | 0 |
| Previously over the limit | 1 | 0 | 0 | 1 | 0 |
| Representative earlier successes | 9 | 1 | 0 | 8 | 0 |
| Total | 1,796 | 421 | 85 | 1,284 | 6 |

Of the 421 clear keys, **420 met a protection limit**. One met a speed
target. `PR12:SB32T512H2B`, the static BF16 GQA backward pass at length
512 with head width 32, changed by **−31.53%** [−31.88%, −30.00%].
That time covers the backward workload. It cannot predict a training step.

The earlier QKNorm result `PR16:QF64T8192H1B` stays at **+3.75%** in
the archive. The new A/A interval spanned −8.17% to +18.15%, so the new
A/B observation cannot resolve it. No new key qualified as over the limit.
That leaves 1,375 keys without a clear new verdict. Earlier and current
cohorts overlap and must not be added together.

The six mode exclusions were CrossGQA backward keys in
`kAB-missing-PR12-12`. At least one interval per key had a gap in the
independent power-policy readings. Their raw pairs are still available.

## How to read the evidence

Time change is the median of `100 × (second / first − 1)` across paired
observations. Lower is faster. Six pairs alternate AB and BA and use
the full range. The 66 previously uncertain keys and one over-limit key
use an independent confirmation of 12 pairs with the third through tenth
ordered changes. These per-key sign intervals have at least 95% nominal
coverage. The tests share inputs, devices and code paths.

A same-binary interval must fit inside ±2%. A target requires the upper
end to be at most −3%. A protected workload requires at most +2%.
A lower end above +2% confirms a regression. The decisions use unrounded
observations. Missing power-mode evidence affected six kernel keys.
The [reproduction guide](../benchmarks/README.md) describes synchronization,
cache isolation, precision, clocks, inputs and stopping rules.

### Environment and limitations

* Windows x64 build 26100, Intel Core i5-12450H, 12 logical processors,
  NVIDIA GeForce RTX 3060 Laptop GPU with 6,144 MiB, driver 610.47, CUDA
  13.3 (NVCC 13.3.33), MSVC 19.51.36246 and Python 3.11.9. Workload
  processes used logical processor 4. Build and calibration jobs ran
  separately. The power-mode column identifies machine policy, without
  asserting constant clocks or power limits.
* Switching on hardware sampling changed suite time by up to +1.89%
  at 250 ms and +2.25% at one second across six pairs per setting.
  Both exceeded the 1% limit. Timed jobs therefore ran without that
  collector. Independent power-mode observations remained available.
  The comparisons cannot isolate thermal throttling or host scheduling.
* The original CLI control invocation omitted the required `--out`
  option and exited with code 2 before any timing. Both the failed
  `cli` entry and its separately registered `cli-recovery` entry are
  retained. The latter passed [all four CLI controls](../benchmarks/RESULTS.md#cli-repeatability).
  The [job records](../benchmarks/runs/6344a85ec1a3/series.jsonl) and
  [paired values](../benchmarks/runs/6344a85ec1a3/pairs.jsonl) retain
  the results by job and measurement ID.
* This machine has one GPU. Local tensor-parallel tests cover same-card
  behavior only. The `llama3_style` weights alone exceed this device's
  memory. The old 8B recipe remains unverified.
* The official candidate `HuggingFaceTB/SmolLM2-135M-Instruct-GGUF`
  returned HTTP 401 on the anonymous metadata check. No matching GGUF
  file appeared in the publisher's public 135M listings. Three language
  jobs and nine service jobs remain blocked. The older Q8_0 GGUF table
  does not identify a revision. Recover the exact checkpoint and recipe
  before making a historical comparison. The base checkpoint used above
  has a different format and identity.

## Historical references

The [archived document](BENCHMARKS-14.4.md) preserves the previous tables
and their original wording. Its entries span multiple releases. The
[historical inventory](../benchmarks/history.csv) groups 155 source rows
into 45 ranges. The [recipe mapping](../benchmarks/history-links.csv)
identifies available entry points and scope differences. The
[source notes](../benchmarks/history-notes.csv) also trace the 12 earlier
README figures, case study, change log and claims outside the tables.

Verify this snapshot from the repository root without a GPU.

```sh
python -B scripts/bench/publish.py
python -B scripts/bench/publish.py --job train-1-mnist
python -B scripts/bench/publish.py --job kAB-representative-PR12-00 --key PR12:SB32T512H2B
python -B scripts/bench/publish.py --job legacy --key PR16:QF64T8192H1B
```
