<#
.SYNOPSIS
    Collect `tkm doctor --json` hardware metadata and `tkm bench` results into
    a paste-ready Markdown report for community GPU verification.

.EXAMPLE
    .\scripts\bench_report.ps1
    .\scripts\bench_report.ps1 -TkmPath .\tkm.exe
#>
param(
    [string]$TkmPath = ".\tkm.exe"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $TkmPath)) {
    $cmd = Get-Command tkm -ErrorAction SilentlyContinue
    if ($cmd) {
        $TkmPath = $cmd.Source
    } else {
        throw "tkm binary not found at '$TkmPath'. Build with 'build.bat core' or pass -TkmPath."
    }
}

if (-not $env:CUDA_CACHE_DISABLE) {
    $env:CUDA_CACHE_DISABLE = "1"
}

$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$doctorRaw = (& $TkmPath doctor --json) -join "`n"
$docExit = $LASTEXITCODE
$benchOut = (& $TkmPath bench 2>&1 | ForEach-Object { "$_" }) -join "`n"
$benchExit = $LASTEXITCODE
$ErrorActionPreference = $prevEap
if ($docExit -ne 0) { throw "tkm doctor failed with exit code $docExit" }
if ($benchExit -ne 0) { throw "tkm bench failed with exit code $benchExit" }
$doc = $doctorRaw | ConvertFrom-Json
$osInfo = [System.Environment]::OSVersion.VersionString

@"
### Tokamak Community Benchmark Report

| Field | Value |
| :--- | :--- |
| **Tokamak Version** | ``v$($doc.version)`` |
| **GPU** | $($doc.gpu_name) (``sm_$($doc.sm_major)$($doc.sm_minor)``, $($doc.sm_count) SMs, $($doc.vram_total_mb) MB VRAM) |
| **CUDA Driver / NVRTC** | ``$($doc.cuda_driver_version)`` / ``$($doc.nvrtc_version)`` |
| **OS / Host** | ``$osInfo`` |

``````text
$benchOut
``````
"@
