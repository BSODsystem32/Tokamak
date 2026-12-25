## Summary
<!-- Briefly describe what this PR changes and why. -->

Closes #

## Type of Change
- [ ] Bug fix (non-breaking change fixing an issue)
- [ ] New feature / Operator
- [ ] Performance optimization
- [ ] Documentation / Governance
- [ ] Security fix

## Verification
- [ ] Built cleanly (`make -j` on Linux or `.\build.bat core` / `.\build.bat all` on Windows)
- [ ] Passed `make gate` (Linux) or `.\build.bat gate` (Windows), or individual checks below:
  - [ ] `./tkm verify-registry` and `./tkm numcheck`
  - [ ] Static SMEM lint & Multi-SM zero-spill sweep (`scripts/check_spills.sh` / `scripts/check_spills.ps1`)
  - [ ] Full `./tkm_audit` (or targeted `-f <case>` listed below)
- [ ] *(Required for `.cu`/`.cuh`, `src/tkm_codegen.c`, or CUDA Graph PRs — CI runs on CPU-only runners)* Verified zero errors on a local GPU with 4-tool `compute-sanitizer --error-exitcode 1` (`memcheck`, `initcheck`, `synccheck`, `racecheck`) and pasted evidence below

### Local Hardware Verification Evidence
<!-- Required for CUDA kernel/codegen/graph changes. Include GPU model, CUDA version, tkm_audit summary, and compute-sanitizer result. -->
- **GPU / CUDA**: <!-- e.g. RTX 3060 (sm_86), CUDA 13.3 -->
- **Commands & Output**:
```text
```

## AI-Assisted Code Disclosure
- [ ] No AI tools were used
- [ ] AI tools were used, and I have personally reviewed, built, and tested all changes
