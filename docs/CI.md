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

Run the helper tests from the repository root with Python 3.

```sh
python -B -m unittest discover -s tests -p "test_ci_*.py" -v
```

The tests use temporary fixtures and do not install CUDA. Hosted jobs still
run the real compiler and audit suites. See [CONTRIBUTING.md](../CONTRIBUTING.md)
for the separate hardware checks.
