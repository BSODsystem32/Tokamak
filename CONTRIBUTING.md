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

## CUDA Kernel & Safety Requirements

If your PR adds or modifies any `.cu` / `.cuh` kernel, NVRTC codegen (`src/tkm_codegen.c`), or CUDA Graph / memory arena logic:
- **Zero-Spill Gate (Static `.cu` & NVRTC JIT)**: Every kernel must compile with `0 bytes spill stores, 0 bytes spill loads` across supported architectures (`sm_75`–`sm_90` in CI CUDA 12.6; `sm_75`–`sm_120` on CUDA 13.x). Run `scripts/check_spills.sh` (Linux) or `scripts/check_spills.ps1` (Windows) and `./tkm_audit -f spill`.
- **Shared Memory Bank-Conflict Lint**: Pad 2D `__shared__` arrays whose innermost dimension is a multiple of 16 (e.g. `[8][33]` instead of `[8][32]`) unless warp lanes strictly access rows with zero stride conflicts, in which case annotate the declaration with `/* smem-row-only */`.
- **Sanitizer Zero-Error Gate**: Run `compute-sanitizer --error-exitcode 1` across `memcheck`, `initcheck`, `synccheck`, and `racecheck` (`build.bat gate` / `make gate` automates this on `--sanitizer-fast`, plus run on any specific `-f <case>` you touched).
- **Dynamic `sm_count` & Sub-Graph ABI Safety**: Any dispatch threshold depending on `rt->sm_count` must be covered across `sm_count ∈ {20, 30, 80, 132, 192}` (`L1.24`). Never duplicate `PlasmaGroup` launch-dimension math outside `tkm_compute_plasma_group_launch_dims` (`L1.26`).
- **Architecture & Toolchain Compatibility**: Guard `sm_80+` PTX (`mma.sync`, `ldmatrix`, `cp.async`, BF16) with `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800`, and keep compatibility with CUDA 12.6+ (used in CI).
- **Zero External Dependencies**: Do not add third-party libraries or external package manager dependencies (including Python) to core `src/`, `include/`, or build/lint scripts.

## Pull Request Guidelines

- Keep PRs focused on a single feature, optimization, or bug fix.
- Include unit/audit tests (`tests/tkm_audit_engine.cu` or `tests/tkm_audit_guards.cu`) covering new behavior or bug regressions.
- Never commit model weights, datasets, or build artifacts (`.exe`, `.o`, `.lib`, `.dll`, `.so`).
- Update `docs/` and `CHANGELOG.md` if you change public CLI flags, DSL syntax, or C ABI signatures.

## AI-Assisted Contributions Policy

AI coding assistants are welcome as productivity tools, **provided that**:
1. You disclose AI assistance in the PR template.
2. You have personally compiled, tested, and verified the changes on real code paths.
3. You understand and can explain every part of your diff during code review.

Unverified, drive-by AI-generated PRs that do not build or pass tests may be closed without detailed review to preserve maintainer time.

## Code of Conduct

All contributors and participants are expected to follow our [Code of Conduct](CODE_OF_CONDUCT.md).
