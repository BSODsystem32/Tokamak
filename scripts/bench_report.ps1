<#
.SYNOPSIS
    Produce a validated Markdown benchmark report. Pass -Evidence to keep private logs.
#>
param(
    [string]$TkmPath = "tkm.exe",
    [string]$Evidence
)
$ErrorActionPreference = "Stop"
$python = $null
foreach ($candidate in Get-Command python, python3 -All -CommandType Application -ErrorAction SilentlyContinue) {
    & $candidate.Source -B -c "import sys; sys.exit(sys.version_info < (3, 10))" 2>$null
    if ($LASTEXITCODE -eq 0) {
        $python = $candidate
        break
    }
}
if (-not $python) { throw "Benchmark reports need Python 3.10 or newer." }
$report = Join-Path $PSScriptRoot "bench\report.py"
$arguments = @("-B", $report, $TkmPath)
if ($Evidence) { $arguments += @("--evidence", $Evidence) }
& $python.Source @arguments
if ($LASTEXITCODE -ne 0) { throw "Benchmark report failed (exit $LASTEXITCODE)." }
