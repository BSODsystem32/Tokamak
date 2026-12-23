# Security Policy

## Supported Versions

Security fixes are actively backported to the current minor release line:

| Version | Supported |
| :--- | :--- |
| `14.x` (latest) | :white_check_mark: Yes |
| `< 14.0` | :x: No |

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues or discussions.**

Instead, report them privately using GitHub's built-in **Private Vulnerability Reporting**:

- [Report a vulnerability on GitHub](https://github.com/BSODsystem32/Tokamak/security/advisories/new)

Please include as much of the following as possible:
- Affected version or commit SHA
- Component (`tkm_gguf.c`, `tkm_safetensors.c`, `tkm_formula.c`, `tkm_studio.c`, CUDA kernels, etc.)
- Minimal reproduction input or proof-of-concept
- Potential impact (crash, out-of-bounds read/write, codegen escape, etc.)

### Response Timeline
- **Acknowledgement**: Within 72 hours
- **Triage & Fix**: Coordinated privately via the GitHub Security Advisory; a CVE / advisory will be published once a patch release is available.

## Scope & Security Model

Tokamak is a zero-dependency C/CUDA compiler and runtime. The following are explicitly **in scope**:
- **Untrusted file & network parsers**: Memory safety bugs (buffer overflows, integer overflows, out-of-bounds reads/writes, null dereferences) when parsing `.gguf`, `.safetensors`, `.tkm` DSL files, tokenizer/grammar JSON, audio/image inputs, or HTTP requests.
- **Formula AST / NVRTC JIT isolation**: Any input to `defop` or the formula parser (`src/tkm_formula.c`) that escapes the restricted mathematical AST to inject arbitrary C/CUDA code.
- **Release & supply-chain integrity**: Tampering or unauthorized modification of release binaries or CI workflows.

### Operational Recommendations
- `tkm studio` and `tkm_serve` are designed for **local development (`127.0.0.1`)**. Do not expose them directly to the public internet without a reverse proxy, TLS, and authentication.
- Always verify pre-built release archives against the published `SHA256SUMS.txt` and GitHub Build Provenance Attestations:
  ```bash
  gh attestation verify tkm-linux-x64.tar.gz --repo BSODsystem32/Tokamak
  ```
