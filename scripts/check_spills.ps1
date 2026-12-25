# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
# scripts/check_spills.ps1 -- Native Zero-Spill Multi-SM Gate & Static SMEM Bank-Conflict Lint
# Zero external dependencies (PowerShell 5.1+ + nvcc).

param(
    [switch]$LintOnly,
    [switch]$SkipLint,
    [switch]$Strict,
    [string]$Archs = "",
    [string[]]$Files = @()
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$failures = 0

# --- 1. Static 2D/3D Shared Memory Bank-Conflict Lint ---
if (-not $SkipLint) {
    Write-Host "[Tokamak Lint] Scanning 2D/3D __shared__ declarations for unpadded 16/32-stride bank conflicts..."
    $scanFiles = @()
    $scanFiles += Get-ChildItem -Path "src" -Filter "*.cu"  -ErrorAction SilentlyContinue
    $scanFiles += Get-ChildItem -Path "src" -Filter "*.cuh" -ErrorAction SilentlyContinue
    if (Test-Path "src\tkm_codegen.c") { $scanFiles += Get-Item "src\tkm_codegen.c" }

    # Matches 2D+ __shared__ arrays of 4-byte types (float, int, uint32_t, unsigned int, half2, __half2, float2)
    # whose innermost dimension is a literal multiple of 16 (>= 16), unless annotated with /* smem-row-only */ or /* smem-ok */.
    $rx = '__shared__\s+(?:float|int|unsigned\s+int|uint32_t|__half2|half2)\s+[A-Za-z_][A-Za-z0-9_]*(?:\s*\[[^\]]+\])+\s*\[\s*(\d+)\s*\]\s*;'
    $lintHits = 0
    foreach ($f in $scanFiles) {
        $lines = Get-Content -Path $f.FullName
        for ($i = 0; $i -lt $lines.Count; $i++) {
            $ln = $lines[$i]
            if ($ln -match 'smem-row-only|smem-ok') { continue }
            $m = [regex]::Match($ln, $rx)
            if ($m.Success) {
                $inner = [int]$m.Groups[1].Value
                if ($inner -ge 16 -and ($inner % 16) -eq 0) {
                    Write-Host "  [SMEM LINT] $($f.Name):$($i + 1): innermost dim [$inner] is a multiple of 16 (pad to [$($inner + 1)] or annotate /* smem-row-only */)"
                    Write-Host "              $($ln.Trim())"
                    $lintHits++
                }
            }
        }
    }
    if ($lintHits -gt 0) {
        Write-Host "[FAIL] Found $lintHits unpadded 2D __shared__ declaration(s)."
        $failures += $lintHits
    } else {
        Write-Host "[PASS] Static 2D __shared__ bank-conflict lint clean."
    }
}

if ($LintOnly) {
    exit $(if ($failures -gt 0) { 1 } else { 0 })
}

# --- 2. Multi-SM Cross-Arch PTXAS Zero-Spill Sweep ---
$nvccVerOut = (& nvcc --version 2>&1) -join "`n"
$cudaMajor = 12
if ($nvccVerOut -match 'release\s+(\d+)\.(\d+)') {
    $cudaMajor = [int]$Matches[1]
}

if ([string]::IsNullOrWhiteSpace($Archs)) {
    if ($cudaMajor -ge 13) {
        $ArchList = @("75", "80", "86", "89", "90", "100", "120")
    } else {
        $ArchList = @("75", "80", "86", "89", "90")
    }
} else {
    $ArchList = $Archs.Split(",") | ForEach-Object { $_.Trim() -replace '^sm_', '' } | Where-Object { $_ -ne "" }
}

if ($Files.Count -eq 0) {
    $Files = @(
        "src\tkm_flash_attn_fwd.cu",
        "src\tkm_flash_attn_bwd_dq.cu",
        "src\tkm_flash_attn_bwd_dkv.cu",
        "src\tkm_kv_kernels.cu",
        "src\tkm_gdn_chunk.cu",
        "src\tkm_audio_gpu.cu",
        "src\tkm_gpu.cu",
        "src\tkm_quant_moe_kernels.cu",
        "src\tkm_kv_infer.cu",
        "src\tkm_paged_kv.cu",
        "src\tkm_diffusion.cu"
    )
}

$gencodeArgs = ($ArchList | ForEach-Object { "-gencode arch=compute_$_,code=sm_$_" }) -join " "
$tmpDir = "build\spill_check"
if (-not (Test-Path $tmpDir)) { New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null }

Write-Host "[Tokamak Zero-Spill] Sweeping $($Files.Count) .cu files across sm_{$($ArchList -join ',')} (CUDA $cudaMajor.x, nvcc --threads 0)..."
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$spillFails = 0
$legacySpills = 0

# Locked baseline of pre-existing spills pending dedicated kernel refactors.
# NEVER add new kernels here; pass -Strict to enforce zero-exception 0-spill.
function Test-LegacySpillAllowed([string]$arch, [string]$fn) {
    if ($Strict) { return $false }
    if ($fn -match 'k_gdn_recur_(fwd|bwd)(ILi128ELi128E|@\$0IA@\$0IA@)') { return $true }
    if ($fn -match 'k_gqa_flash_attn_tc_bwd_dkv') { return $true }
    if ($arch -eq 'sm_100' -and $fn -match 'k_gqa_flash_attn_mma64_fwd(ILi128E|@\$0IA@)') { return $true }
    return $false
}

foreach ($src in $Files) {
    $base = [System.IO.Path]::GetFileNameWithoutExtension($src)
    $outObj = Join-Path $tmpDir "$base.obj"
    $cmd = "nvcc -O3 -allow-unsupported-compiler --threads 0 -Xptxas=-v -Xcompiler `"/O2 /W3 /utf-8 /wd4819 /wd4996 /D_CRT_SECURE_NO_WARNINGS`" -Iinclude $gencodeArgs -c `"$src`" -o `"$outObj`""
    $out = cmd.exe /c "$cmd 2>&1"
    $code = $LASTEXITCODE
    if ($code -ne 0) {
        Write-Host "  [FAIL] $src failed to compile (exit=$code):"
        ($out | Select-Object -Last 25) | ForEach-Object { Write-Host "    $_" }
        $spillFails++
        continue
    }

    $curArch = "<unknown>"
    $curFn   = "<unknown>"
    $fileSpills = 0
    $fileLegacy = 0
    foreach ($ln in $out) {
        if ($ln -match "Compiling entry function '([^']+)' for '([^']+)'") {
            $curFn   = $Matches[1]
            $curArch = $Matches[2]
        } elseif ($ln -match '(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads') {
            $st = [int]$Matches[1]
            $ld = [int]$Matches[2]
            if ($st -gt 0 -or $ld -gt 0) {
                if (Test-LegacySpillAllowed $curArch $curFn) {
                    Write-Host "  [LEGACY-ALLOW] $src ($curArch) kernel '$curFn': $st bytes spill stores, $ld bytes spill loads"
                    $fileLegacy++
                } else {
                    Write-Host "  [SPILL FAIL] $src ($curArch) kernel '$curFn': $st bytes spill stores, $ld bytes spill loads"
                    $fileSpills++
                }
            }
        }
    }
    $legacySpills += $fileLegacy
    if ($fileSpills -gt 0) {
        $spillFails += $fileSpills
    } elseif ($fileLegacy -gt 0) {
        Write-Host "  [0-NEW-SPILL] $src ($fileLegacy locked legacy hit(s))"
    } else {
        Write-Host "  [0-SPILL] $src"
    }
}

$sw.Stop()
Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue

if ($spillFails -gt 0 -or $failures -gt 0) {
    Write-Host "[FAIL] Zero-spill / lint gate failed (lint=$failures, spills=$spillFails, legacy=$legacySpills) in $([Math]::Round($sw.Elapsed.TotalSeconds, 1))s."
    exit 1
}
Write-Host "[PASS] All $($Files.Count) .cu files verified 0-new-spill across sm_{$($ArchList -join ',')} (legacy=$legacySpills) in $([Math]::Round($sw.Elapsed.TotalSeconds, 1))s."
exit 0
