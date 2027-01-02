# Contributing to Tokamak

Thank you for your interest in contributing to **Tokamak**! Because Tokamak is a small, bare-metal C/CUDA project maintained primarily by a solo founder, clear and well-tested pull requests help keep review turnaround fast.

> Want to add a new built-in neural operator or activation? Also read [docs/CONTRIBUTING_OP.md](docs/CONTRIBUTING_OP.md).

## Getting Started

1. **Fork & branch** from `main`:
   ```bash
   git checkout -b feat/your-change
   ```
2. **Build**:
   - **Linux**: `make -j`
   - **Windows (PowerShell)**: `.\build.bat core` (fast dev loop) or `.\build.bat all` (full SDK + 22 examples)
3. **Check the change on the intended device.** For a quick developer gate,
   use `make gate` on Linux or `.\build.bat gate` on Windows. This builds
   the core, lints shared memory, checks the registry and runs the default
   audit with `--require-gpu`. Both raw gates fail if no GPU is available.
   They can skip Compute Sanitizer if the tool is missing. Use the `gate`
   profile below to require all four tools and retain their results.
   For a static cross-architecture sweep, add `MULTI_SM=1` to `make gate`
   or set `$env:MULTI_SM="1"` in PowerShell before the Windows gate.

For review evidence, build first, keep the tracked checkout clean and use
[verification profiles](docs/CLI_GUIDE.md#verification-profiles) from the
repository root. They require Git, Python 3.10+ (standard library), `nvcc`
and a matching NVRTC installation. Use `python3` on Linux. The example
assumes CUDA 13.3. Match `--cuda` to your installed major.minor version
and use a fresh output directory per invocation.

```powershell
python tests/run_audit.py ci --cuda 13.3 --out reports/ci
if ($LASTEXITCODE -ne 0) { throw "Inspect reports/ci" }
python tests/run_audit.py gpu-strict --cuda 13.3 --out reports/gpu-strict
if ($LASTEXITCODE -ne 0) { throw "Inspect reports/gpu-strict" }
python tests/run_audit.py gate --cuda 13.3 --out reports/gate
if ($LASTEXITCODE -ne 0) { throw "Inspect reports/gate" }
```

The first command checks the full headless JIT matrix. The other two
require hardware. The `gate` profile enables the multi-SM sweep and
requires all four Compute Sanitizer tools.
It records each tool separately for L1.24 and L1.24b. Run relevant named
sanitizer profiles separately for other kernels. Keep reports out of
commits and release packages. Repeat the checks after any source or binary change.

For CUDA dispatch changes, run `tkm_audit --require-gpu --case L1.41 --verbose`
to check graph capture and replay. Run `python tests/test_audit_selection.py --gpu`
outside Compute Sanitizer to also check error preservation. It sets
`TKM_AUDIT_PENDING_ERROR=1` in one child process to trigger a zero-width
launch, check that the capability probe preserves the exact error and
verify recovery. Keep this variable unset during sanitizer runs.

### Fast Targeted Iteration with `tkm_audit`

You do not need to run the entire audit suite while iterating on a single kernel or subsystem:

```bash
./tkm_audit --list                  # Show IDs and descriptions for this mode
./tkm_audit --plan                  # Include tags and selection metadata
./tkm_audit -f conv1d               # Match an ID or description on a GPU
./tkm_audit --tag conv1d            # Match the exact tag on a GPU
./tkm_audit -f spill --all-archs    # Check the full project JIT matrix and spill controls
./tkm_audit --headless --layer1     # Run the host Layer 1 subset with default math
./tkm_audit --sanitizer-fast        # Run the compact high-density GPU boundary target
```

### Recording a timing baseline

After a successful build, run `python tests/audit_contract.py` to compare the
headless lists against the independent baseline. Add `--gpu` on hardware.
For timings, reuse the log of a single unfiltered verbose audit:

```bash
./tkm_audit --headless --all-archs --verbose > headless.log 2>&1 &&
  python3 tests/audit_profile.py headless.log > profile.json
```

For a verbose hardware log, pass `--gpu` to the profiler. Use `--layer1` for
a Layer 1 run. Save the command, exit code, revision, toolkit, GPU and
cache state beside the log. Compare like modes only. Verbose hardware runs
emit diagnostics without extra timing loops. Run `./tkm_audit --benchmark`
separately for [CUDA event timings](benchmarks/README.md#audit-event-timings). The profile counts registered cases and
sums their rounded timings. It rejects incomplete L1.40 target coverage
even if the top-level callback passed. It cannot establish branch coverage
or replace the process exit code. Run `python tests/test_audit_profile.py` to test the parser.

## CUDA Kernel & Safety Requirements

The minimum supported source-build toolkit is CUDA 12.6. The default static spill sweeps use the following targets. Cross-compiling a kernel checks register allocation for that toolkit and target. Record the GPU actually used for execution separately.

| Toolkit | Static sweep targets |
| --- | --- |
| CUDA 12.x (12.6+) | `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90` |
| CUDA 13.x | All of the above plus `sm_100`, `sm_120` |

The NVRTC audit intersects its target list with the architectures the installed NVRTC supports. BF16 tests start at `sm_80`. Use `tkm_audit -f spill --all-archs` for the full JIT matrix even when `MULTI_SM=1` is set for the static sweep.

If your PR adds or modifies any `.cu` / `.cuh` kernel, NVRTC codegen (`src/tkm_codegen.c`), or CUDA Graph / memory arena logic:
- **Zero-Spill Gate (Static `.cu` & NVRTC JIT)**: Every kernel in the repository must compile with `0 bytes spill stores, 0 bytes spill loads` across supported architectures (`sm_75`–`sm_90` in Linux CI with CUDA 12.6; `sm_75`–`sm_120` on CUDA 13.x) with **zero legacy exemptions**. Run `scripts/check_spills.sh` (Linux) or `scripts/check_spills.ps1` (Windows) and `./tkm_audit -f spill --all-archs`.
- **Shared Memory Bank-Conflict Lint**: Pad 2D `__shared__` arrays whose innermost dimension is a multiple of 16 (e.g. `[8][33]` instead of `[8][32]`) unless warp lanes strictly access rows with zero stride conflicts, in which case annotate the declaration with `/* smem-row-only */`.
- **Sanitizer Zero-Error Gate**: Run `compute-sanitizer --error-exitcode 1` across `memcheck`, `initcheck`, `synccheck`, and `racecheck` (`build.bat gate` / `make gate` automates this on `--sanitizer-fast`, plus run on any specific `-f <case>` you touched).
- **Dynamic `sm_count` & Sub-Graph ABI Safety**: Any dispatch threshold depending on `rt->sm_count` must be covered across `sm_count ∈ {20, 30, 80, 132, 192}` (`L1.24`). Never duplicate `PlasmaGroup` launch-dimension math outside `tkm_compute_plasma_group_launch_dims` (`L1.26`).
- **Architecture & Toolchain Compatibility**: Guard `sm_80+` PTX (`mma.sync`, `ldmatrix`, `cp.async`, BF16) with `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800`, and keep compatibility with CUDA 12.6+ (used in CI).
- **Zero External Dependencies**: Do not add third-party libraries or external package manager dependencies (including Python) to core `src/`, `include/`, or build/lint scripts.

The default static sweep checks every expected entry on each requested SM.
Both spill counters must be zero, including those for device helpers. A
missing or incomplete report fails the gate. Run the shared fixtures with
`python3 -B tests/test_spill_reports.py` on Linux or `python -B tests/spill_windows.py`
on Windows. See [the kernel inventory](docs/CI.md#linux-static-spill-evidence)
when changing kernel signatures.

## Automated CI vs. Local GPU Verification

See [CI diagnostics and toolkit checks](docs/CI.md) for phase timings, cache validation and local helper tests.

Automatic builds use Ubuntu 22.04 with CUDA 12.6 and 13.3 and Windows
Server 2022 with CUDA 12.6. Both platforms run `ci` and `ci-strict`.
Linux runs `static`, Windows runs `lint`. Both exercise the profile,
workspace, scheduler, round and workflow regression tests without requiring
a GPU. The separate Linux 12.6 job builds `tkm_audit` with ASan and UBSan
and disables leak detection. Release builds on both systems use CUDA 12.6
and run **both** full headless suites, including Layer 2 in strict mode.

For a trusted revision, maintainers can manually dispatch **Tokamak CI**
with `run_gpu_sanitizer` on a runner labeled `self-hosted`, `linux` and
`gpu`. It requires a visible GPU and Compute Sanitizer. It runs hardware
regressions, `gpu-fast`, `gate`, `gpu-qknorm` and `gpu-spill`.
The hardware log and profile artifacts are retained for
14 days. The additional full `gpu-strict` pass above is a local check.
Record the tested GPU and any missing coverage. A single GPU leaves the
cross-device part of L1.18 untested even when the profile exits successfully.

| Check | GitHub Actions (Automatic, CPU) | Local Contributor Gate (GPU) |
| :--- | :--- | :--- |
| Full C/CUDA build + 22 examples + SDK link | Linux + Windows | `make -j` plus example and SDK targets or `.\build.bat all` |
| Static 2D `__shared__` bank-conflict lint | Linux + Windows | `scripts/check_spills.{sh,ps1}` |
| Multi-SM PTXAS zero-spill sweep | Linux (`check_spills.sh`) | `MULTI_SM=1` (`sm_75..120` on CUDA 13.x) |
| Registry, `numcheck` and headless checks | Linux + Windows | `tkm verify-registry`, `tkm numcheck`, `ci` and `ci-strict` |
| QKNorm layout, wide tile compilation and CPU FP64 gradients | Linux + Windows headless audit | `tkm_audit -f qknorm_layout` and `tkm_audit --headless -f fd64` |
| QKNorm numerical GPU regression | Manual GPU workflow only | `tkm_audit -f qknorm_dimensions --strict-ieee` |
| CodeQL static security & UB analysis | Linux | — |
| **Live GPU `tkm_audit` (NVRTC SASS, FlashAttn, MoE, GDN, KV)** | *Skipped (no GPU)* | **Required** (`gate` profile) |
| **4-Tool `compute-sanitizer` (`memcheck`/`initcheck`/`synccheck`/`racecheck`)** | *Skipped (no GPU)* | **Required** for any kernel/codegen/graph PR |

Because automatic PR checks cannot execute CUDA kernels on real hardware, **PRs that modify `.cu`/`.cuh` kernels, `src/tkm_codegen.c`, or CUDA Graph/runtime paths MUST include local GPU verification output** (your GPU model, CUDA version, `tkm_audit` summary, and 4-tool `compute-sanitizer` pass) in the PR description. PRs missing hardware verification evidence for kernel changes will be asked to provide it before code review begins.

The JIT spill check requires a complete verbose ptxas report for each
reported entry on the requested target. A missing log, malformed byte
count or incomplete entry fails as `INCONCLUSIVE`. Only an explicit nonzero
store or load count satisfies the register-starved negative control.
Stack frame size alone does not measure spills. NVRTC 12.9 and newer
can reuse a CUBIN without emitting a fresh report. The spill audit uses
`--no-cache` on those versions only. Normal runtime caching is unaffected.

## Pull Request Guidelines

- **Keep PRs small and focused**: One feature, kernel optimization, or bug fix per PR. Do not mix unrelated formatting or refactoring churn into functional changes.
- **Add regression coverage**: Include unit/audit tests (`tests/tkm_audit_engine.cu` or `tests/tkm_audit_guards.cu`) covering new behavior or bug fixes.
- **No binary or weight bloat**: Never commit model weights, datasets, or build artifacts (`.exe`, `.o`, `.lib`, `.dll`, `.so`).
- **Version-bump PR title format**: Any PR that changes the project version number must prefix its title with `major(vM.m.p)`, `minor(vM.m.p)`, or `patch(vM.m.p)` followed by `, <type>(<scope>): <Title>` (e.g., `patch(v14.4.1), chore(release): bump version to v14.4.1` or `minor(v14.5.0), feat(moe): ...`).
- **Keep docs in sync**: Update `docs/` and `CHANGELOG.md` if you change public CLI flags, DSL syntax, or C ABI signatures.
- **Respect maintainer bandwidth**: Ensure all required CI checks are green and your PR template checklist is filled out before requesting review. Draft PRs are welcome for early design feedback—mark them as **Draft** until ready.

## AI-Assisted Contributions Policy

AI coding assistants are welcome as productivity tools, **provided that**:
1. You disclose AI assistance in the PR template.
2. You have personally compiled, tested, and verified the changes on real code paths.
3. You understand and can explain every part of your diff during code review.

Unverified, drive-by AI-generated PRs that do not build or pass tests may be closed without detailed review to preserve maintainer time.

## Code of Conduct

All contributors and participants are expected to follow our [Code of Conduct](CODE_OF_CONDUCT.md).

## Reporting a performance result

Use the [workload instructions](benchmarks/README.md) and identify the
tested commit, inputs, build, precision, SM, warmup, measured work, cache
state and timing boundary. Preserve private process results and failures.
Treat model quality, output checks, memory safety and timing stability as
separate evidence. For a code comparison run a same-binary control first.
Retain both execution orders and the interval for each measured workload.

To check the [published baseline](docs/BENCHMARKS.md) locally, run
`python -B scripts/bench/publish.py`. The check reads public data only.
Keep older observations and the measured revision when updating a report.
Exclude weights, raw prompts, device IDs, host paths and sensor traces
from submissions. Review the numeric export before committing.
