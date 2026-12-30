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
3. **Run the One-Command CR & Safety Gate (recommended before opening a PR)**:
   - **Linux**: `make gate` (add `MULTI_SM=1` to also run the cross-arch PTXAS zero-spill sweep)
   - **Windows**: `.\build.bat gate` (set `$env:MULTI_SM="1"` for the full 7-SM `sm_75..sm_120` zero-spill sweep)

   The `gate` target runs:
   1. Incremental parallel build of core binaries (`tkm`, `tkm_audit`).
   2. Static 2D `__shared__` bank-conflict lint (`scripts/check_spills.{ps1,sh}`).
   3. `tkm verify-registry` and full `tkm_audit` (including multi-arch NVRTC SASS zero-spill, KV/Paged-KV sub-graph ABI parity, and simulated `sm_count` dispatch sweeps).
   4. All 4 `compute-sanitizer` tools (`memcheck`, `initcheck`, `synccheck`, `racecheck`) with `--error-exitcode 1` on `tkm_audit --sanitizer-fast` when a CUDA GPU is present.

### Fast Targeted Iteration with `tkm_audit`

You do not need to run the entire audit suite while iterating on a single kernel or subsystem:

```bash
./tkm_audit --list                  # List all audit case IDs and tags
./tkm_audit -f conv1d               # Run only matching cases (case-insensitive)
./tkm_audit -f spill --all-archs    # Run NVRTC SASS zero-spill across all supported SM archs
./tkm_audit --headless --layer1     # Reproduce GitHub CI headless Layer-1 checks locally
./tkm_audit --sanitizer-fast        # Run the compact high-density GPU boundary target
```

### Recording a baseline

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
separately for CUDA event timings. The profile counts registered cases and
sums their rounded timings. It rejects incomplete L1.40 target coverage
even if the top-level callback passed. It cannot establish branch coverage
or replace the process exit code. Run `python tests/test_audit_profile.py` to test the parser.

## CUDA Kernel & Safety Requirements

The minimum supported source-build toolkit is CUDA 12.6. The default static spill sweeps use the following targets. Cross-compiling a kernel checks register allocation for that toolkit and target. Record the GPU actually used for execution separately.

| Toolkit | Static sweep targets |
| --- | --- |
| CUDA 12.6 | `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90` |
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

Automatic checks use CPU-only runners with CUDA 12.6 on Ubuntu 22.04 and Windows Server 2022, plus CUDA 13.3 on Ubuntu. Both platforms run the headless NVRTC audit with `--all-archs`. The separate strict IEEE pass uses the fast target list.

For a trusted revision, maintainers can manually dispatch **Tokamak CI** with `run_gpu_sanitizer` enabled on a runner with all three labels `self-hosted`, `linux` and `gpu`. This job requires a visible GPU and Compute Sanitizer. Its log is retained as a workflow artifact for 14 days.

| Check | GitHub Actions (Automatic, CPU) | Local Contributor Gate (GPU) |
| :--- | :--- | :--- |
| Full C/CUDA build + 22 examples + SDK link | Linux + Windows | `make -j` / `.\build.bat all` |
| Static 2D `__shared__` bank-conflict lint | Linux + Windows | `scripts/check_spills.{sh,ps1}` |
| Multi-SM PTXAS zero-spill sweep | Linux (`check_spills.sh`) | `MULTI_SM=1` (`sm_75..120` on CUDA 13.x) |
| Registry, `numcheck`, headless Layer-1 & `--strict-ieee` | Linux + Windows | `tkm_audit --headless --layer1` |
| QKNorm layout, wide tile compilation and CPU FP64 gradients | Linux + Windows headless audit | `tkm_audit -f qknorm_layout` and `tkm_audit --headless -f fd64` |
| QKNorm numerical GPU regression | Manual GPU workflow only | `tkm_audit -f qknorm_dimensions --strict-ieee` |
| CodeQL static security & UB analysis | Linux | — |
| **Live GPU `tkm_audit` (NVRTC SASS, FlashAttn, MoE, GDN, KV)** | *Skipped (no GPU)* | **Required** (`make gate` / `.\build.bat gate`) |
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
