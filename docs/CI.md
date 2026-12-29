# CI diagnostics

The build matrix, ASan/UBSan and CodeQL jobs append a phase table to the
GitHub Actions job summary. Each table identifies the host, available CPUs,
nvcc version, CUDA cache result and job status. The Windows build groups the
core and SDK because the build script compiles them in a single invocation.

## Interpreting timings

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
