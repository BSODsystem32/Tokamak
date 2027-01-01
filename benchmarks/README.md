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
