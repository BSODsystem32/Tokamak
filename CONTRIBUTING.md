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
   - **Windows (PowerShell)**: `.\build.bat all`
3. **Run the verification suite**:
   ```bash
   ./tkm verify-registry
   ./tkm numcheck --headless
   ./tkm_audit --verbose
   ```

## CUDA Kernel & Safety Requirements

If your PR adds or modifies any `.cu` / `.cuh` kernel, NVRTC codegen (`src/tkm_codegen.c`), or CUDA Graph / memory arena logic:
- **Sanitizer Zero-Error Gate**: Run `compute-sanitizer` with `--error-exitcode 1` across `memcheck`, `initcheck`, `synccheck`, and `racecheck` on the relevant `tkm_audit` test(s).
- **Architecture & Toolchain Compatibility**: Guard `sm_80+` PTX (`mma.sync`, `ldmatrix`, `cp.async`, BF16) with `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800`, and keep compatibility with CUDA 12.6+ (used in CI).
- **Zero External Dependencies**: Do not add third-party libraries or external package manager dependencies to core `src/` or `include/`.

## Pull Request Guidelines

- Keep PRs focused on a single feature, optimization, or bug fix.
- Include unit/audit tests (`tests/tkm_audit_engine.cu`) covering new behavior or bug regressions.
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
