# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
# Copyright (c) 2026 BSODsystem32
#
# Tokamak Windows x64 one-line installer
#
# Usage:
#   irm https://raw.githubusercontent.com/BSODsystem32/Tokamak/main/scripts/install.ps1 | iex
#
# Or with options:
#   .\scripts\install.ps1 -Version v14.4.0 -InstallDir "$env:LOCALAPPDATA\Tokamak"

[CmdletBinding()]
param(
    [string]$Version = "latest",
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA "Tokamak"),
    [switch]$NoPath,
    [switch]$SkipVerify
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Repo = "BSODsystem32/Tokamak"
$Asset = "tkm-windows-x64.zip"

if ($Version -eq "latest") {
    $BaseUrl = "https://github.com/$Repo/releases/latest/download"
} else {
    $BaseUrl = "https://github.com/$Repo/releases/download/$Version"
}

$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("tokamak-install-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $TmpDir -Force | Out-Null

try {
    $ZipPath = Join-Path $TmpDir $Asset
    Write-Host "[Tokamak] Downloading $Asset ($Version)..." -ForegroundColor Cyan
    Invoke-WebRequest -Uri "$BaseUrl/$Asset" -OutFile $ZipPath -UseBasicParsing

    if (-not $SkipVerify) {
        $SumsPath = Join-Path $TmpDir "SHA256SUMS.txt"
        Write-Host "[Tokamak] Verifying SHA256 checksum..." -ForegroundColor Cyan
        Invoke-WebRequest -Uri "$BaseUrl/SHA256SUMS.txt" -OutFile $SumsPath -UseBasicParsing
        $Expected = $null
        foreach ($line in (Get-Content -Path $SumsPath)) {
            if ($line -match '^\s*([0-9a-fA-F]{64})\s+\*?(.+?)\s*$') {
                if ($Matches[2] -eq $Asset) {
                    $Expected = $Matches[1].ToLowerInvariant()
                    break
                }
            }
        }
        if (-not $Expected) {
            throw "Entry for $Asset not found in SHA256SUMS.txt."
        }
        $Actual = (Get-FileHash -Path $ZipPath -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($Actual -ne $Expected) {
            throw "SHA256 mismatch for $Asset! Expected: $Expected, Actual: $Actual"
        }
        Write-Host "[Tokamak] SHA256 verified OK." -ForegroundColor Green
    }

    if ([string]::IsNullOrWhiteSpace($InstallDir)) {
        throw "Refusing to install into empty InstallDir."
    }
    $FullInstall = [System.IO.Path]::GetFullPath($InstallDir)
    $ResolvedInstall = $FullInstall.TrimEnd('\', '/')
    $DriveRoot = [System.IO.Path]::GetPathRoot($FullInstall)
    $Forbidden = @(
        $DriveRoot,
        $env:USERPROFILE,
        $env:LOCALAPPDATA,
        $env:APPDATA,
        $env:SystemRoot,
        $env:ProgramFiles,
        ${env:ProgramFiles(x86)}
    ) | Where-Object { $_ } | ForEach-Object { [System.IO.Path]::GetFullPath($_).TrimEnd('\', '/').ToLowerInvariant() }
    if (-not $ResolvedInstall -or ($Forbidden -contains $ResolvedInstall.ToLowerInvariant())) {
        throw "Refusing to install into unsafe InstallDir: '$InstallDir'. Use a dedicated subdirectory (e.g. $env:LOCALAPPDATA\Tokamak)."
    }

    $InstallDir = $ResolvedInstall
    Write-Host "[Tokamak] Extracting to $InstallDir..." -ForegroundColor Cyan
    if (Test-Path $InstallDir) {
        Remove-Item -Path $InstallDir -Recurse -Force
    }
    New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
    Expand-Archive -Path $ZipPath -DestinationPath $InstallDir -Force

    if (-not $NoPath) {
        $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
        $Entries = @()
        if ($UserPath) {
            $Entries = $UserPath -split ';' | Where-Object { $_ -ne '' }
        }
        if ($Entries -notcontains $InstallDir) {
            $NewPath = if ($UserPath) { "$UserPath;$InstallDir" } else { $InstallDir }
            [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
            if (($env:Path -split ';') -notcontains $InstallDir) {
                $env:Path = "$env:Path;$InstallDir"
            }
            Write-Host "[Tokamak] Added $InstallDir to User PATH." -ForegroundColor Green
        }
    }

    Write-Host ""
    Write-Host "[Tokamak] Installed successfully!" -ForegroundColor Green
    Write-Host "  Install dir : $InstallDir"
    $TkmExe = Join-Path $InstallDir "tkm.exe"
    if (Test-Path $TkmExe) {
        $VerOut = & $TkmExe --version 2>&1
        Write-Host "  Version     : $VerOut"
    }
    Write-Host ""
    Write-Host "  Next steps (open a new terminal if PATH was updated):"
    Write-Host "    tkm doctor"
    Write-Host "    tkm studio"
} finally {
    if (Test-Path $TmpDir) {
        Remove-Item -Path $TmpDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
