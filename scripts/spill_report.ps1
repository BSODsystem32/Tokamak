# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
# Validate one nvcc invocation. Match spill_report.awk, including device
# helper properties that have no entry header or register summary.
param(
    [string[]]$Lines,
    [string[]]$ArchList,
    [string]$Source = "",
    [switch]$FullSweep,
    [switch]$PrintCounts
)
$ErrorActionPreference = "Stop"

# Windows x64 and Linux x86-64 encode some size_t and uint64_t arguments
# differently. Override those exact signatures, never a substring or glob.
$expected = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
if ($Source) {
    $overrides = [System.Collections.Generic.Dictionary[string,string]]::new([StringComparer]::Ordinal)
    foreach ($row in (Get-Content -LiteralPath (Join-Path $PSScriptRoot "spill_entries_windows.txt"))) {
        if ($row -match '^(#|$)') { continue }
        if ($row -cnotmatch '^(\S+)\s+(\S+)\s*$' -or $overrides.ContainsKey($Matches[1])) {
            throw "[INCONCLUSIVE] malformed or duplicate Windows override '$row'"
        }
        $overrides.Add($Matches[1], $Matches[2])
    }
    $path = $Source.Replace('\', '/') -replace '^\./', ''
    foreach ($row in (Get-Content -LiteralPath (Join-Path $PSScriptRoot "spill_entries.txt"))) {
        if ($row -match '^(#|$)') { continue }
        if ($row -cnotmatch '^(src/tkm_[a-z0-9_]+\.cu)\s+(\S+)\s*$') {
            throw "[INCONCLUSIVE] malformed inventory row '$row'"
        }
        if ($Matches[1] -ine $path) { continue }
        $name = $Matches[2]
        if ($overrides.ContainsKey($name)) { $name = $overrides[$name] }
        if (!$expected.Add($name)) { throw "[INCONCLUSIVE] duplicate inventory entry '$name'" }
    }
}
if ($FullSweep -and !$expected.Count) { throw "[INCONCLUSIVE] missing inventory for '$Source'" }

$seen = @{}
foreach ($arch in $ArchList) {
    $arch = $arch -creplace '^sm_', ''
    if ($arch -cnotmatch '^[1-9][0-9]+[af]?$' -or $seen.ContainsKey("sm_$arch")) {
        throw "[INCONCLUSIVE] invalid or duplicate SM target '$arch'"
    }
    $seen["sm_$arch"] = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
}
if (!$seen.Count) { throw "[INCONCLUSIVE] empty architecture list" }

$target = $entry = $functionName = ""
$needName = $needCounts = $needRegisters = $false
foreach ($line in $Lines) {
    if ($line -cmatch 'Compiling entry function') {
        if ($needName -or $needCounts -or $needRegisters -or
            $line -cnotmatch "^ptxas info\s*: Compiling entry function '([^']+)' for '(sm_[0-9]+[af]?)'\s*$") {
            throw "[INCONCLUSIVE] incomplete or malformed entry near '$line'"
        }
        $entry = $Matches[1]
        $target = $Matches[2]
        if (!$seen.ContainsKey($target) -or ($expected.Count -and !$expected.Contains($entry))) {
            throw "[INCONCLUSIVE] unexpected entry $target '$entry'"
        }
        if (!$seen[$target].Add($entry)) { throw "[INCONCLUSIVE] duplicate entry $target '$entry'" }
        $needName = $needRegisters = $true
    } elseif ($line -cmatch 'Function properties for') {
        if (!$target -or $needCounts -or $line -cnotmatch '^ptxas info\s*: Function properties for (\S+)\s*$') {
            throw "[INCONCLUSIVE] orphan or invalid properties near '$line'"
        }
        $functionName = $Matches[1]
        if ($needName -ne ($functionName -ceq $entry)) {
            throw "[INCONCLUSIVE] wrong or duplicate properties for '$entry' near '$line'"
        }
        $needName = $false
        $needCounts = $true
    } elseif ($line -cmatch 'bytes\s+(spill|stack frame)') {
        if (!$needCounts -or
            $line -cnotmatch '^\s*[0-9]+ bytes stack frame, ([0-9]+) bytes spill stores, ([0-9]+) bytes spill loads\s*$') {
            throw "[INCONCLUSIVE] missing or malformed spill counts near '$line'"
        }
        if ($Matches[1] -clike '*[1-9]*' -or $Matches[2] -clike '*[1-9]*') {
            throw "[SPILL FAIL] $target '$functionName' $line"
        }
        $needCounts = $false
    } elseif ($line -cmatch 'Used .*register') {
        if (!$needRegisters -or $needName -or $needCounts -or
            $line -cnotmatch '^ptxas info\s*: Used [1-9][0-9]* registers(,|\s|$)') {
            throw "[INCONCLUSIVE] unexpected or incomplete register summary near '$line'"
        }
        $needRegisters = $false
    } elseif ($line -cmatch '^ptxas info\s*: (Compiling|Function properties|Used )') {
        throw "[INCONCLUSIVE] malformed function record near '$line'"
    }
}
if ($needName -or $needCounts -or $needRegisters) {
    throw "[INCONCLUSIVE] truncated report for $target '$entry'"
}
foreach ($sm in $seen.Keys) {
    if (!$seen[$sm].Count) { throw "[INCONCLUSIVE] no complete kernel for $sm" }
    foreach ($name in $expected) {
        if (!$seen[$sm].Contains($name)) { throw "[INCONCLUSIVE] missing entry $sm '$name'" }
    }
}
if ($PrintCounts) {
    $counts = foreach ($arch in $ArchList) {
        $sm = "sm_" + ($arch -creplace '^sm_', '')
        "$sm=$($seen[$sm].Count)"
    }
    # Keep the success line compatible with consumers that read a .cu path.
    Write-Output "  [ENTRY COUNTS] $Source $($counts -join ' ')"
    Write-Output "  [0-SPILL] $Source"
}
