# CI diagnostics

The build matrix, ASan/UBSan and CodeQL jobs append a phase table to the
GitHub Actions job summary. Each table identifies the host, available CPUs,
nvcc version, CUDA cache result and job status. The Windows build groups the
core and SDK because the build script compiles them in a single invocation.

## Interpreting timings

The summary includes the CPU model reported by Linux or the processor
description available on other hosts. Runners with the same number of
logical CPUs can have different throughput even with identical cache hits.

For a breakdown of the combined headless phase, look for two `[CI audit]`
lines in the build log. Each reports the mode, wall time of the child
process in milliseconds, exit code, verified cases and NVRTC worker count.
The combined phase also covers selection checks and the Python wrapper.
An audit that exits successfully but fails the output contract records
zero verified cases and still fails CI. A failed or missing first mode
cannot be paired with a result from a different job or attempt.

The first marker resets a job-local file in `RUNNER_TEMP`. Each later marker
ends the previous phase using the runner's monotonic clock. The last phase
ends at the summary step. Timing includes intervening step overhead and
excludes queue time, checkout, post-job cache uploads and cleanup. Use the
Actions step timestamps for those costs.

Compare the same workflow, event, OS, toolkit and revision. Separate cold
and warm samples. Compare both elapsed time on the longest path and the sum
of job durations. Concurrent jobs overlap. A failing job may have a partial
table. Check its exit status and audit results before comparing timings.

## Toolkit checks

On Linux the headers profile covers the nvcc and CUDA runtime headers used
by CodeQL. The full profile also requires ptxas, NVRTC, cuBLAS, cuBLASLt,
the runtime library and the driver stub with its `libcuda.so.1` alias.
The compiler banner must match the selected toolkit. A cache hit alone
cannot establish that the installation is usable.

## Linux cache v2

The hosted Ubuntu 22.04 jobs restore a toolkit under `RUNNER_TEMP/tkm-cuda-v2`.
The key separates runner architecture, CUDA version and profile. A hash of
the local action, installer and validator invalidates stale layouts. There
are no fallback keys for the previous system-directory caches.

| Consumer | Profile | Publishes on a push to main |
| --- | --- | --- |
| Linux matrix 12.6 and 13.3 | full, one key per version | Yes |
| ASan and UBSan 12.6 | full, shared with the 12.6 build | No |
| CodeQL 12.6 | headers | Yes |

Pull requests, schedules and manual runs only consume the shared cache.
An initial PR for a new key therefore takes the cold path. The first push
to main seeds it. The next matching run should report **restored** and
verify the compiler and package manifest without installing packages.

On a miss, **installed** means the job installed the selected packages,
copied the toolkit as the runner user, and validated the copy. On a damaged
or partial hit, **repaired** means a fresh installation passed in an
isolated directory. It never overwrites the existing cache. For a persistent
bad entry, invalidate the affected key after diagnosing the failed probe.
Installation or validation failures stop the job. Only cache transport
failures are optional.

The full probe compiles and links a small CUDA program without running it.
CodeQL compiles a C translation unit with the relocated runtime headers.
Builds inherit `CUDA_HOME`, `CUDA_PATH`, `PATH` and `LD_LIBRARY_PATH`.
Driver stubs are for hosted headless jobs only. The self-hosted GPU gate
continues to use the installed driver and toolkit.

## Windows toolkit and Linux compiler cache

The Windows job restores a separate CUDA 12.6.3 archive under
`RUNNER_TEMP/tkm-cuda-win-v2`. It checks the nvcc toolchain, libdevice,
headers, import libraries and runtime DLLs including the NVRTC builtins.
Only the primary `nvrtc64_120_0.dll` satisfies the CUDA 12.6 runtime
check, even when `nvrtc64_120_0.alt.dll` is present. An incomplete
restore stays separate from the installation under Program Files. The
network installer runs only when that installation also fails verification.
Download, installer and validation failures stop the job. A main push can
stage a fresh toolkit for caching. Publication follows a successful build
and audit. The job can still use a verified system copy if staging fails.

Linux builds use `nproc` to bound Make parallelism. `CC_LAUNCHER` is
optional and only prefixes compilation of C and CUDA objects. Link commands,
the CodeQL compiler and the multi-SM spill sweep run directly. Compare the
cumulative sccache counters after the core and SDK phases. A compiler
cache hit counts one compiler operation and does not replace a spill check.

Inspect the commands without executing a build on Linux.

```sh
make -nB -j2 all
make -nB -j2 CC_LAUNCHER=sccache all
```

Run the helper tests from the repository root with Python 3.

```sh
python -B -m unittest discover -s tests -p "test_ci_*.py" -v
```

The tests use temporary fixtures and do not install CUDA. Hosted jobs still
run the real compiler and audit suites. See [CONTRIBUTING.md](../CONTRIBUTING.md)
for the separate hardware checks.

## Verification reports

Each hosted build runs the independent selector checks once with
`tests/audit_contract.py`. The `ci` and `ci-strict` profiles then run
the two measured audits, checking 16 and 10 IDs respectively. For local
command-only timing, `python3 tests/audit_contract.py --ci` runs that
pair without saving a profile. Running it alongside both profiles would
repeat the same audits.

Compare the JIT module and SM pairs in `manifest.json` with the
per-module `zero_spill` lists in `audit.json`. The static column counts
compiled kernel entries from a separate check. Changing an inventory also
requires updating these tables. Run `python tests/test_audit_verify.py`
to check the complete Linux and Windows rows, case counts and targets.
The static scripts use five targets throughout CUDA 12.x. NVRTC can add
SM 100 and 120 starting with CUDA 12.8, independently of the static sweep.
After building the static library, `python tests/check_sdk_cmake.py` links
the CLI guide's CMake example on both platforms. Run it with CMake and
the matching CUDA Toolkit on the path, in an x64 MSVC prompt on Windows.
This check requires the static target and links a GPU entry point without
executing it.

| Hosted build | `ci` JIT pairs | `ci-strict` JIT pairs | Static check |
| --- | ---: | ---: | --- |
| Linux CUDA 12.6 | 387 | 301 | 1,355 entries |
| Linux CUDA 13.3 | 559 | 387 | 1,897 entries |
| Windows CUDA 12.6 | 387 | 301 | Shared-memory lint only |

L1.25 covers 86 modules. The original 68 are joined by causal window
attention (D64/80/96/128), noncausal attention (D128/160/256) and GDN
state hooks (D120/128) in FP16 and BF16. For these hooks, `channels`
records the actual head dimension. The subcase ID distinguishes the
three D128 inputs. The producer and report share a 96-module bound,
and duplicate keys or a truncated matrix fail verification.

L1.27 must separately detect
its deliberate spill. Headless coverage cannot establish that a kernel
ran on hardware.

A run and attempt have a fresh report root under `RUNNER_TEMP`. The two
Linux builds each upload `static`, `ci` and `ci-strict`. Windows uploads
`lint`, `ci` and `ci-strict`. The sanitizer job uploads `asan` from the
instrumented Linux binary. The optional hardware job keeps its own
reports and log. Report upload runs on failure too. A missing report or a
failed command invalidates that profile even if the upload succeeds.

For each [profile](CLI_GUIDE.md#verification-profiles), compare the
manifest SHA with the run's checked-out commit. On a pull request this
can be the temporary merge revision. Verify the Toolkit, command, exit
status and hashes against the files in the same artifact. Compare the
case IDs and per-module targets with the command log and JSON. The
standalone profiles exclude results from a reuse round.

Both release audits check both layers with 16 IDs. The strict release
profile includes Layer 2. The separate reports stay outside the four
release artifact downloads.

## Linux static spill evidence

The Linux jobs pass the matrix release as `TKM_EXPECTED_CUDA` through
the `static` profile to `scripts/check_spills.sh`. The gate checks the installed nvcc before
compiling. Each of the 12 files must contain the exact kernel set in
[`scripts/spill_entries.txt`](../scripts/spill_entries.txt) on every SM.

| CUDA | Targets | File / SM pairs | Entry reports |
| --- | --- | ---: | ---: |
| 12.6 | 75, 80, 86, 89, 90 | 60 | 1,355 |
| 13.3 | 75, 80, 86, 89, 90, 100, 120 | 84 | 1,897 |

Each target has 271 entries across all files. An entry needs matching
function properties, both spill counters and a register summary. A device
helper can have spill counts of its own. Those counts must also be zero,
and helpers cannot satisfy a missing entry. Stack frame bytes are separate
from spill bytes. A compiler failure, incomplete evidence or any nonzero
spill fails the scan. The Windows gate and hardware tests run separately.

The initial list was checked against the serial Linux reports at
[`d0da374`](https://github.com/BSODsystem32/Tokamak/commit/d0da37476e98830543b54a5a0a4c1dfa41fe85e1),
201 kernel definitions including the included headers, and the entry
symbols in the compiled SM 86 objects. Nine signatures use `size_t` or
`uint64_t` with different Windows and Linux encodings. Keep the exact
Linux x86-64 names. When kernels or templates change, review the source
and launch sites, compare the objects with `cuobjdump -symbols` and
inspect serial reports for both toolkits. Update the affected rows, test
counts and table together. Never generate the expected set from the log
being checked.

```sh
python3 -B tests/test_spill_reports.py
TKM_SPILL_VERBOSE=1 sh scripts/check_spills.sh
sh scripts/check_spills.sh --archs 86 src/tkm_multigpu.cu
```

The last command checks a subset. Ad hoc files outside the inventory get
structural and spill checks only. The hosted invocation rejects subsets
and requires the static shared-memory lint.

### Windows static spill evidence

The local PowerShell sweep uses the same inventory and target counts.
[Windows x64 overrides](../scripts/spill_entries_windows.txt) list only
the nine different signatures. Check the exact entry names in the MSVC
build objects with `cuobjdump -symbols` when updating the inventory.
Missing entries, duplicates, incomplete reports and nonzero spill counts
fail the sweep. Device helper counts are checked separately.

Run `python -B tests/spill_windows.py` to check the shared parser fixtures
and the Windows names. Hosted Windows CI runs these tests and the static
lint. To run the compiler sweep locally, set `$env:MULTI_SM='1'` before
`.\build.bat gate`. Each sweep uses a private directory under `build`.

### Choosing a spill schedule

By default the script runs one compiler at a time with `nvcc --threads 0`.
Zero lets nvcc use the host CPU count (see the [12.6](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-compiler-driver-nvcc/index.html)
and [13.3](https://docs.nvidia.com/cuda/archive/13.3.0/cuda-compiler-driver-nvcc/index.html)
compiler guides). For a bounded Linux run, set both variables on the
same command. The following profiles each request four threads.

```sh
TKM_SPILL_JOBS=2 TKM_SPILL_THREADS=2 sh scripts/check_spills.sh
TKM_SPILL_JOBS=4 TKM_SPILL_THREADS=1 sh scripts/check_spills.sh
```

`TKM_SPILL_JOBS` accepts 1 through 16 files. `TKM_SPILL_THREADS` accepts
1 through 64 threads per compiler, or 0 for one file at a time. Remove
both overrides to return to the serial schedule.

Only the optional queue needs Python 3. It checks the CPU affinity,
available memory and cgroup v2 limits. If the requested thread budget
exceeds available CPUs, or if less than 1 GiB is available per compiler,
the log records a serial fallback before compilation. Peak memory use can still
vary by source file.

Each compiler has a private directory. Results are checked in source
order even when files finish out of order. A compiler failure, lost status
or interrupted queue fails the sweep. Compare the effective schedule,
exact entry records, complete workflow wall time and total runner time
when evaluating changes.

## Interpreting benchmark evidence

The [public snapshot](BENCHMARKS.md) is pinned to the measured commit.
Run `python -B scripts/bench/publish.py` for the evidence check and
`python -B -m unittest discover -s tests -p "test_bench*.py"` for the
offline contracts. They do not measure runner GPU speed. A skipped manual
job supplies no device evidence. Keep workflow wait time separate from
the sum of job durations. Use the [timing reader](../benchmarks/README.md#startup-and-build-timing)
with a complete run attempt and all pages of job metadata.
