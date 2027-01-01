# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
# Tokamak Parallel Incremental Build Engine for Windows (MSVC + CUDA)
param(
    [string]$Target = "all",
    [int]$Jobs = 0
)

$ErrorActionPreference = "Stop"
$swTotal = [System.Diagnostics.Stopwatch]::StartNew()

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $Root

$Target = $Target.ToLowerInvariant()
$ValidTargets = @("all", "core", "fast", "tkm", "dll", "audit", "examples", "gate", "clean", "rebuild", "help", "-h", "--help")
if ($ValidTargets -notcontains $Target) {
    Write-Host "[Error] Unknown target '$Target'."
    Write-Host "Usage: build.bat [all|core|fast|tkm|dll|audit|examples|gate|clean|rebuild]"
    exit 1
}

if ($Target -eq "help" -or $Target -eq "-h" -or $Target -eq "--help") {
    Write-Host "Tokamak Windows Build System (Parallel & Incremental)"
    Write-Host "  build.bat [all]     Build everything (libs, tkm.exe, tkm.dll, examples, tkm_audit.exe)"
    Write-Host "  build.bat core      Build tkm_static.lib, tkm.exe, and tkm_audit.exe (fast dev loop)"
    Write-Host "  build.bat fast      Alias for 'core'"
    Write-Host "  build.bat tkm       Build tkm_static.lib and tkm.exe"
    Write-Host "  build.bat dll       Build tkm_static.lib and tkm.dll (+ tkm.lib)"
    Write-Host "  build.bat audit     Build tkm_static.lib and tkm_audit.exe"
    Write-Host "  build.bat examples  Build libs and all 22 C ABI examples (DLL + static)"
    Write-Host "  build.bat gate      Build core + SMEM lint + tkm_audit + 4-tool compute-sanitizer (--sanitizer-fast)"
    Write-Host "  build.bat clean     Remove build/ cache and generated binaries"
    Write-Host "  build.bat rebuild   Clean build/ cache and build all"
    Write-Host "Env vars:"
    Write-Host "  ARCH=-arch=sm_86    Override CUDA architecture"
    Write-Host "  JOBS=N              Override max parallel compile jobs"
    Write-Host "  MULTI_SM=1          Also run multi-SM PTXAS zero-spill sweep during 'gate'"
    exit 0
}

function Remove-BuildArtifacts {
    param([switch]$IncludeBinaries)
    if (Test-Path "build") {
        Remove-Item -Recurse -Force "build"
    }
    if ($IncludeBinaries) {
        $patterns = @(
            "tkm.exe", "tkm.dll", "tkm.lib", "tkm.exp", "tkm_static.lib", "tkm_audit.exe",
            "src\tkm.res",
            "mnist_idx*.exe", "cifar10_bin*.exe", "hf_llm_chat*.exe", "tkm_serve*.exe",
            "hf_vlm_chat*.exe", "hf_whisper_asr*.exe", "tiny_llm_train*.exe", "qlora_finetune*.exe",
            "align_finetune*.exe", "tiny_diffusion_train*.exe", "hf_diffusion*.exe", "sdk_minimal*.exe",
            "*.obj"
        )
        foreach ($p in $patterns) {
            Get-ChildItem -Path $p -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
        }
    }
}

if ($Target -eq "clean") {
    Write-Host "[Tokamak] Cleaning build artifacts..."
    Remove-BuildArtifacts -IncludeBinaries
    Write-Host "[Tokamak] Clean complete."
    exit 0
}

if ($Target -eq "rebuild") {
    Write-Host "[Tokamak] Rebuilding from scratch..."
    Remove-BuildArtifacts
    $Target = "all"
}

$IsGate = ($Target -eq "gate")
if ($Target -eq "fast" -or $IsGate) { $Target = "core" }

# --- Environment & Parallelism ---
$Arch = $env:ARCH
if ([string]::IsNullOrWhiteSpace($Arch)) { $Arch = "-arch=sm_86" }

if ($Jobs -le 0) {
    if ($env:JOBS -and ([int]::TryParse($env:JOBS, [ref]$Jobs))) {
        # parsed from env
    } else {
        $cores = [Environment]::ProcessorCount
        if ($cores -lt 2) { $cores = 2 }
        $Jobs = [Math]::Min($cores, 8)
    }
}
$NvccJobs = [Math]::Min($Jobs, 6)
if ($NvccJobs -lt 1) { $NvccJobs = 1 }

$CudaPath = $env:CUDA_PATH
if ([string]::IsNullOrWhiteSpace($CudaPath)) {
    $nvccCmd = Get-Command nvcc.exe -ErrorAction SilentlyContinue
    if ($nvccCmd) {
        $CudaPath = Split-Path (Split-Path $nvccCmd.Source -Parent) -Parent
    }
}
if ([string]::IsNullOrWhiteSpace($CudaPath) -or -not (Test-Path (Join-Path $CudaPath "lib\x64\cudart.lib"))) {
    Write-Host "[Error] CUDA_PATH is not set or cudart.lib not found."
    exit 1
}
$CudaLibDir = Join-Path $CudaPath "lib\x64"
$CudaIncDir = Join-Path $CudaPath "include"

$ClCommon    = "/nologo /c /O2 /W3 /utf-8 /wd4819 /wd4996 /D_CRT_SECURE_NO_WARNINGS /Iinclude /I`"$CudaIncDir`""
$NvccCommon  = "-O3 -allow-unsupported-compiler -Xcompiler `"/O2 /W3 /utf-8 /wd4819 /wd4996 /D_CRT_SECURE_NO_WARNINGS`" -Iinclude $Arch"
$NvccLink    = "-O3 -allow-unsupported-compiler -Xcompiler `"/O2 /W3 /utf-8 /wd4819 /wd4996 /D_CRT_SECURE_NO_WARNINGS`" -Xlinker `"/STACK:8388608 /DELAYLOAD:nvcuda.dll`" -ldelayimp -Iinclude $Arch"
$CudaLibs    = "`"$CudaLibDir\cudart.lib`" `"$CudaLibDir\nvrtc.lib`" `"$CudaLibDir\cuda.lib`" `"$CudaLibDir\cublas.lib`" `"$CudaLibDir\cublasLt.lib`""

# --- Ensure build dirs & check config stamp ---
$BuildDirs = @("build", "build\obj\lib", "build\obj\extra", "build\obj\tests", "build\obj\examples_dll", "build\obj\examples_static", "build\logs")
foreach ($d in $BuildDirs) {
    if (-not (Test-Path $d)) { New-Item -ItemType Directory -Path $d -Force | Out-Null }
}

$ConfigSig = "ARCH=$Arch|CL=$ClCommon|NVCC=$NvccCommon|CUDA=$CudaPath"
$StampFile = "build\config.stamp"
$prevSig = ""
if (Test-Path $StampFile) { $prevSig = (Get-Content -Raw $StampFile).Trim() }
if ($prevSig -ne $ConfigSig) {
    if ($prevSig -ne "") {
        Write-Host "[Tokamak] Build configuration changed ($Arch); invalidating object cache..."
        Remove-Item -Recurse -Force "build\obj" -ErrorAction SilentlyContinue
        foreach ($d in $BuildDirs) {
            if (-not (Test-Path $d)) { New-Item -ItemType Directory -Path $d -Force | Out-Null }
        }
    }
    [System.IO.File]::WriteAllText((Join-Path $Root $StampFile), $ConfigSig, (New-Object System.Text.UTF8Encoding $false))
}

# --- Helpers: mtime & parallel process pool ---
$script:CompiledCount = 0
$script:SkippedCount  = 0
$script:MtimeCache    = @{}

function Get-FileMtimeUtc {
    param([string]$Path)
    if ($script:MtimeCache.ContainsKey($Path)) { return $script:MtimeCache[$Path] }
    if (Test-Path $Path) {
        $t = (Get-Item $Path).LastWriteTimeUtc
        $script:MtimeCache[$Path] = $t
        return $t
    }
    return [DateTime]::MinValue
}

function Test-NeedsRebuild {
    param(
        [string]$Output,
        [string[]]$Inputs
    )
    if (-not (Test-Path $Output)) { return $true }
    $outTime = (Get-Item $Output).LastWriteTimeUtc
    foreach ($inp in $Inputs) {
        if ([string]::IsNullOrWhiteSpace($inp)) { continue }
        $inTime = Get-FileMtimeUtc $inp
        if ($inTime -gt $outTime) { return $true }
    }
    return $false
}

function Remove-PartialOutputs {
    param($Spec)
    if ($Spec.PSObject.Properties["Output"] -and -not [string]::IsNullOrWhiteSpace($Spec.Output)) {
        if (Test-Path $Spec.Output) {
            Remove-Item -Force -ErrorAction SilentlyContinue $Spec.Output
        }
    }
    if ($Spec.PSObject.Properties["Outputs"] -and $Spec.Outputs) {
        foreach ($p in $Spec.Outputs) {
            if (-not [string]::IsNullOrWhiteSpace($p) -and (Test-Path $p)) {
                Remove-Item -Force -ErrorAction SilentlyContinue $p
            }
        }
    }
}

function Invoke-ParallelJobs {
    param(
        [array]$JobSpecs,
        [int]$MaxParallel,
        [string]$PhaseLabel
    )
    if ($JobSpecs.Count -eq 0) { return }
    Write-Host "[Tokamak] $PhaseLabel ($($JobSpecs.Count) task(s), max $MaxParallel parallel)..."

    $queue = New-Object System.Collections.Queue
    foreach ($spec in $JobSpecs) { $queue.Enqueue($spec) }

    $running = New-Object System.Collections.ArrayList
    $failed  = $null

    while ($queue.Count -gt 0 -or $running.Count -gt 0) {
        while (-not $failed -and $queue.Count -gt 0 -and $running.Count -lt $MaxParallel) {
            $spec = $queue.Dequeue()
            $safeName = ($spec.Name -replace '[^A-Za-z0-9_.-]', '_')
            $outLog = Join-Path $Root ("build\logs\" + $safeName + ".out")
            $errLog = Join-Path $Root ("build\logs\" + $safeName + ".err")

            $psi = New-Object System.Diagnostics.ProcessStartInfo
            $psi.FileName = "cmd.exe"
            $psi.Arguments = "/c " + $spec.Command + " > `"$outLog`" 2> `"$errLog`""
            $psi.WorkingDirectory = $Root
            $psi.UseShellExecute = $false
            $psi.CreateNoWindow = $true

            $proc = New-Object System.Diagnostics.Process
            $proc.StartInfo = $psi
            [void]$proc.Start()
            [void]$running.Add([PSCustomObject]@{
                Spec   = $spec
                Proc   = $proc
                OutLog = $outLog
                ErrLog = $errLog
                Sw     = [System.Diagnostics.Stopwatch]::StartNew()
            })
        }

        Start-Sleep -Milliseconds 30

        for ($i = $running.Count - 1; $i -ge 0; $i--) {
            $item = $running[$i]
            if ($item.Proc.HasExited) {
                $item.Sw.Stop()
                $code = $item.Proc.ExitCode
                $item.Proc.Dispose()
                $running.RemoveAt($i)

                if ($code -ne 0) {
                    Remove-PartialOutputs $item.Spec
                    $stdout = if (Test-Path $item.OutLog) { Get-Content -Raw $item.OutLog } else { "" }
                    $stderr = if (Test-Path $item.ErrLog) { Get-Content -Raw $item.ErrLog } else { "" }
                    Write-Host "[Error] Failed ($code): $($item.Spec.Name)"
                    if (-not [string]::IsNullOrWhiteSpace($stdout)) { Write-Host $stdout.TrimEnd() }
                    if (-not [string]::IsNullOrWhiteSpace($stderr)) { Write-Host $stderr.TrimEnd() }
                    $failed = $item.Spec.Name
                } else {
                    $script:CompiledCount++
                    $sec = "{0:N2}s" -f $item.Sw.Elapsed.TotalSeconds
                    Write-Host "  [OK] $($item.Spec.Name) ($sec)"
                }
            }
        }

        if ($failed -and $running.Count -gt 0) {
            foreach ($item in $running) {
                $wasKilled = $false
                try {
                    if (-not $item.Proc.HasExited) {
                        $wasKilled = $true
                        & cmd.exe /c "taskkill /T /F /PID $($item.Proc.Id) >nul 2>nul" | Out-Null
                        [void]$item.Proc.WaitForExit(3000)
                    } elseif ($item.Proc.ExitCode -ne 0) {
                        $wasKilled = $true
                    }
                } catch {
                    $wasKilled = $true
                }
                if ($wasKilled) {
                    Remove-PartialOutputs $item.Spec
                }
                $item.Proc.Dispose()
            }
            $running.Clear()
            break
        }
    }

    if ($failed) {
        exit 1
    }
}

# --- Header dependency groups ---
$HdrCoreC   = @("include\tkm.h", "src\tkm_formula.h", "src\tkm_jit_attention.h")
$HdrCoreCu  = @("include\tkm.h", "src\tkm_formula.h", "src\tkm_jit_attention.h", "src\tkm_gpu_internal.cuh", "src\tkm_cuda_dispatch.cuh", "src\tkm_fa2_mma.cuh", "src\tkm_sampling_helpers.cuh", "src\tkm_v11_kernels.cuh", "src\tkm_v12_kernels.cuh")
$HdrStudio  = @("include\tkm.h", "src\tkm_formula.h", "src\tkm_studio.h", "src\tkm_studio_ui.h", "src\tkm_measure.h")
$HdrMain    = @("include\tkm.h", "src\tkm_studio.h", "src\tkm_measure.h")
$HdrAllInc  = @("include\tkm.h", "include\tkm_tokenizer.h", "include\tkm_grammar.h", "include\tkm_image.h", "include\tkm_audio.h")
$HdrExInc   = $HdrAllInc + @("examples\hf_common.h", "examples\hf_diffusion_common.h", "examples\hf_vlm_common.h", "examples\hf_whisper_common.h")
$HdrTests   = $HdrExInc + @("src\tkm_studio.h", "tests\tkm_audit.h", "tests\tkm_cpu_ref.h", "tests\tkm_coord_ref.h", "tests\audit_cases.def", "tests\audit_parts.def", "tests\audit_report.h", "tests\audit_workspace.h")

# --- Target selection flags ---
$WantLib      = $true
$WantTkm      = ($Target -eq "all" -or $Target -eq "core" -or $Target -eq "tkm")
$WantDll      = ($Target -eq "all" -or $Target -eq "dll"  -or $Target -eq "examples")
$WantExamples = ($Target -eq "all" -or $Target -eq "examples")
$WantAudit    = ($Target -eq "all" -or $Target -eq "core" -or $Target -eq "audit")

# --- 1. Compile core library objects (once, shared by static lib & DLL) ---
$LibCSrcs = @(
    "src\tkm_formula.c", "src\tkm_registry.c", "src\tkm_core.c",
    "src\tkm_codegen.c", "src\tkm_safetensors.c", "src\tkm_gguf.c"
)
$LibCuSrcs = @(
    "src\tkm_flash_attn_bwd_dkv.cu", "src\tkm_flash_attn_bwd_dq.cu",
    "src\tkm_flash_attn_fwd.cu", "src\tkm_kv_kernels.cu",
    "src\tkm_gdn_chunk.cu", "src\tkm_audio_gpu.cu",
    "src\tkm_gpu.cu", "src\tkm_nvrtc.cu", "src\tkm_quant_moe_kernels.cu",
    "src\tkm_kv_infer.cu", "src\tkm_paged_kv.cu", "src\tkm_diffusion.cu",
    "src\tkm_lora_moe_audit.cu", "src\tkm_multigpu.cu"
)

$LibObjs = @()
$CJobs   = @()
$CuJobs  = @()

foreach ($src in $LibCSrcs) {
    $base = [System.IO.Path]::GetFileNameWithoutExtension($src)
    $obj  = "build\obj\lib\$base.obj"
    $LibObjs += $obj
    if (Test-NeedsRebuild -Output $obj -Inputs (@($src) + $HdrCoreC)) {
        $CJobs += [PSCustomObject]@{ Name = $src; Output = $obj; Command = "cl.exe $ClCommon /Fo`"$obj`" `"$src`"" }
    } else {
        $script:SkippedCount++
    }
}

foreach ($src in $LibCuSrcs) {
    $base = [System.IO.Path]::GetFileNameWithoutExtension($src)
    $obj  = "build\obj\lib\$base.obj"
    $LibObjs += $obj
    if (Test-NeedsRebuild -Output $obj -Inputs (@($src) + $HdrCoreCu)) {
        $CuJobs += [PSCustomObject]@{ Name = $src; Output = $obj; Command = "nvcc $NvccCommon -c `"$src`" -o `"$obj`"" }
    } else {
        $script:SkippedCount++
    }
}

# --- Also queue shared extra C objects & test/example objects needed for this target ---
$ExtraSpecs = @()
if ($WantTkm) {
    $ExtraSpecs += [PSCustomObject]@{ Src = "src\main.c";       Obj = "build\obj\extra\main.obj";       Deps = $HdrMain }
    $ExtraSpecs += [PSCustomObject]@{ Src = "src\tkm_studio.c"; Obj = "build\obj\extra\tkm_studio.obj"; Deps = $HdrStudio }
}
if ($WantAudit -or $WantExamples) {
    $ExtraSpecs += [PSCustomObject]@{ Src = "src\tkm_tokenizer.c"; Obj = "build\obj\extra\tkm_tokenizer.obj"; Deps = @("include\tkm.h", "include\tkm_tokenizer.h") }
    $ExtraSpecs += [PSCustomObject]@{ Src = "src\tkm_grammar.c";   Obj = "build\obj\extra\tkm_grammar.obj";   Deps = @("include\tkm.h", "include\tkm_grammar.h") }
    $ExtraSpecs += [PSCustomObject]@{ Src = "src\tkm_image.c";     Obj = "build\obj\extra\tkm_image.obj";     Deps = @("include\tkm.h", "include\tkm_image.h") }
    $ExtraSpecs += [PSCustomObject]@{ Src = "src\tkm_audio.c";     Obj = "build\obj\extra\tkm_audio.obj";     Deps = @("include\tkm.h", "include\tkm_audio.h") }
}
if ($WantAudit -and -not $WantTkm) {
    $ExtraSpecs += [PSCustomObject]@{ Src = "src\tkm_studio.c"; Obj = "build\obj\extra\tkm_studio.obj"; Deps = $HdrStudio }
}

foreach ($es in $ExtraSpecs) {
    if (Test-NeedsRebuild -Output $es.Obj -Inputs (@($es.Src) + $es.Deps)) {
        $CJobs += [PSCustomObject]@{ Name = $es.Src; Output = $es.Obj; Command = "cl.exe $ClCommon /Fo`"$($es.Obj)`" `"$($es.Src)`"" }
    } else {
        $script:SkippedCount++
    }
}

$AuditObjs = @()
if ($WantAudit) {
    $AuditCSrcs = @(
        "tests\tkm_cpu_ref.c", "tests\tkm_audit_math.c", "tests\tkm_audit_grammar.c",
        "tests\tkm_audit_image.c", "tests\tkm_audit_audio.c", "tests\tkm_audit_security.c", "tests\audit_main.c"
    )
    foreach ($src in $AuditCSrcs) {
        $base = [System.IO.Path]::GetFileNameWithoutExtension($src)
        $obj  = "build\obj\tests\$base.obj"
        $AuditObjs += $obj
        if (Test-NeedsRebuild -Output $obj -Inputs (@($src) + $HdrTests)) {
            $CJobs += [PSCustomObject]@{ Name = $src; Output = $obj; Command = "cl.exe $ClCommon /Itests /Fo`"$obj`" `"$src`"" }
        } else {
            $script:SkippedCount++
        }
    }
    $AuditCuSrcs = @(
        "tests\tkm_audit_engine.cu",
        "tests\tkm_audit_guards.cu"
    )
    foreach ($engSrc in $AuditCuSrcs) {
        $base = [System.IO.Path]::GetFileNameWithoutExtension($engSrc)
        $engObj = "build\obj\tests\$base.obj"
        $AuditObjs += $engObj
        if (Test-NeedsRebuild -Output $engObj -Inputs (@($engSrc, "src\tkm_cuda_dispatch.cuh", "src\tkm_sampling_helpers.cuh") + $HdrTests)) {
            $CuJobs += [PSCustomObject]@{ Name = $engSrc; Output = $engObj; Command = "nvcc $NvccCommon -Itests -c `"$engSrc`" -o `"$engObj`"" }
        } else {
            $script:SkippedCount++
        }
    }
}

$Examples = @(
    [PSCustomObject]@{ Name = "mnist_idx"; Icon = "sdk";            Src = "examples\mnist_idx.c";            Extra = @();                                                                      Libs = "" },
    [PSCustomObject]@{ Name = "cifar10_bin"; Icon = "sdk";          Src = "examples\cifar10_bin.c";          Extra = @();                                                                      Libs = "" },
    [PSCustomObject]@{ Name = "hf_llm_chat"; Icon = "chat";          Src = "examples\hf_llm_chat.c";          Extra = @("tkm_tokenizer", "tkm_grammar");                                        Libs = "" },
    [PSCustomObject]@{ Name = "tkm_serve"; Icon = "serve";            Src = "examples\tkm_serve.c";            Extra = @("tkm_tokenizer", "tkm_grammar", "tkm_image", "tkm_audio");              Libs = "ws2_32.lib" },
    [PSCustomObject]@{ Name = "hf_vlm_chat"; Icon = "chat";          Src = "examples\hf_vlm_chat.c";          Extra = @("tkm_tokenizer", "tkm_grammar", "tkm_image");                           Libs = "" },
    [PSCustomObject]@{ Name = "hf_whisper_asr"; Icon = "asr";       Src = "examples\hf_whisper_asr.c";       Extra = @("tkm_tokenizer", "tkm_audio");                                          Libs = "" },
    [PSCustomObject]@{ Name = "tiny_llm_train"; Icon = "train";       Src = "examples\tiny_llm_train.c";       Extra = @("tkm_tokenizer");                                                       Libs = "" },
    [PSCustomObject]@{ Name = "qlora_finetune"; Icon = "train";       Src = "examples\qlora_finetune.c";       Extra = @("tkm_tokenizer");                                                       Libs = "" },
    [PSCustomObject]@{ Name = "align_finetune"; Icon = "train";       Src = "examples\align_finetune.c";       Extra = @("tkm_tokenizer", "tkm_image");                                          Libs = "" },
    [PSCustomObject]@{ Name = "tiny_diffusion_train"; Icon = "train"; Src = "examples\tiny_diffusion_train.c"; Extra = @("tkm_image");                                                           Libs = "" },
    [PSCustomObject]@{ Name = "hf_diffusion"; Icon = "sdk";         Src = "examples\hf_diffusion.c";         Extra = @("tkm_tokenizer", "tkm_image");                                          Libs = "" },
    [PSCustomObject]@{ Name = "sdk_minimal"; Icon = "sdk";          Src = "examples\sdk_minimal.c";          Extra = @();                                                                      Libs = "" }
)

if ($WantExamples) {
    foreach ($ex in $Examples) {
        $objDll = "build\obj\examples_dll\$($ex.Name).obj"
        if (Test-NeedsRebuild -Output $objDll -Inputs (@($ex.Src) + $HdrExInc)) {
            $CJobs += [PSCustomObject]@{ Name = "$($ex.Src) [DLL]"; Output = $objDll; Command = "cl.exe $ClCommon /DTKM_USE_DLL /Fo`"$objDll`" `"$($ex.Src)`"" }
        } else {
            $script:SkippedCount++
        }
        $objSta = "build\obj\examples_static\$($ex.Name).obj"
        if (Test-NeedsRebuild -Output $objSta -Inputs (@($ex.Src) + $HdrExInc)) {
            $CJobs += [PSCustomObject]@{ Name = "$($ex.Src) [Static]"; Output = $objSta; Command = "cl.exe $ClCommon /Fo`"$objSta`" `"$($ex.Src)`"" }
        } else {
            $script:SkippedCount++
        }
    }
}

# Compile one shared resource per requested icon, including both example link modes.
$IconResources = @{}
$families = @()
if ($WantTkm) { $families += "tkm" }
if ($WantAudit) { $families += "audit" }
if ($WantExamples) { $families += $Examples.Icon | Sort-Object -Unique }
if ($families.Count -and (Get-Command rc.exe -ErrorAction SilentlyContinue)) {
    foreach ($family in $families) {
        $icon = if ($family -eq "tkm") { "tkm.ico" } else { "assets/brand/tools/$family.ico" }
        $res = "build\obj\extra\$family.res"
        $IconResources[$family] = $res
        if (Test-NeedsRebuild -Output $res -Inputs @("src\tkm.rc", $icon)) {
            $CJobs += [PSCustomObject]@{
                Name    = "$family.res"
                Output  = $res
                Command = "rc.exe /nologo /fo $res /d TKM_ICON=$icon src\tkm.rc"
            }
        } else {
            $script:SkippedCount++
        }
    }
}

# --- Execute CUDA (longest first) and C compilations in parallel ---
# Start heavy .cu jobs (especially tkm_gpu.cu) alongside .c jobs to hide C compile latency.
$AllCompileJobs = @()
if ($CuJobs.Count -gt 0) {
    $AllCompileJobs += $CuJobs
}
if ($CJobs.Count -gt 0) {
    $AllCompileJobs += $CJobs
}
if ($AllCompileJobs.Count -gt 0) {
    $CompileParallel = if ($CuJobs.Count -gt 0) { $NvccJobs } else { $Jobs }
    Invoke-ParallelJobs -JobSpecs $AllCompileJobs -MaxParallel $CompileParallel -PhaseLabel "Compiling C/CUDA sources"
}

# Clear mtime cache after compile phase so link phase sees fresh timestamps
$script:MtimeCache.Clear()

# --- 2. Auto-generate build\tkm.def from include\tkm.h for DLL export (shared objs) ---
$DefFile  = "build\tkm.def"
$DefStamp = "build\tkm.def.stamp"
if ($WantDll) {
    if ((-not (Test-Path $DefFile)) -or (Test-NeedsRebuild -Output $DefStamp -Inputs @("include\tkm.h"))) {
        $hdrText = Get-Content -Raw "include\tkm.h"
        $matches = [regex]::Matches($hdrText, '(?m)^\s*TKM_API\s+[^;()]+?\b([A-Za-z_][A-Za-z0-9_]*)\s*\(')
        if ($matches.Count -eq 0) {
            Write-Host "[Error] Failed to extract TKM_API symbols from include\tkm.h"
            exit 1
        }
        $sb = New-Object System.Text.StringBuilder
        [void]$sb.AppendLine("LIBRARY tkm")
        [void]$sb.AppendLine("EXPORTS")
        foreach ($m in $matches) {
            [void]$sb.AppendLine("    " + $m.Groups[1].Value)
        }
        $newDef = $sb.ToString()
        $oldDef = if (Test-Path $DefFile) { Get-Content -Raw $DefFile } else { "" }
        if ($newDef -ne $oldDef) {
            [System.IO.File]::WriteAllText((Join-Path $Root $DefFile), $newDef, (New-Object System.Text.UTF8Encoding $false))
            Write-Host "[Tokamak] Updated $DefFile ($($matches.Count) exported TKM_API symbols)"
        }
        [System.IO.File]::WriteAllText((Join-Path $Root $DefStamp), "$($matches.Count)", (New-Object System.Text.UTF8Encoding $false))
    }
}

# --- 3. Archive tkm_static.lib and link tkm.dll in parallel ---
$LibObjArgs = ($LibObjs | ForEach-Object { "`"$_`"" }) -join " "
$LibLinkJobs = @()

if ($WantLib -and (Test-NeedsRebuild -Output "tkm_static.lib" -Inputs $LibObjs)) {
    $LibLinkJobs += [PSCustomObject]@{
        Name    = "tkm_static.lib"
        Output  = "tkm_static.lib"
        Command = "nvcc --lib $Arch $LibObjArgs -o tkm_static.lib"
    }
} elseif ($WantLib) {
    $script:SkippedCount++
}

if ($WantDll -and ((Test-NeedsRebuild -Output "tkm.dll" -Inputs ($LibObjs + @($DefFile))) -or (-not (Test-Path "tkm.lib")))) {
    $LibLinkJobs += [PSCustomObject]@{
        Name    = "tkm.dll (+ tkm.lib)"
        Outputs = @("tkm.dll", "tkm.lib", "tkm.exp")
        Command = "nvcc --shared $NvccLink $LibObjArgs -Xlinker `"/DEF:$DefFile`" -lnvrtc -lcuda -lcublas -lcublasLt -o tkm.dll"
    }
} elseif ($WantDll) {
    $script:SkippedCount++
}

if ($LibLinkJobs.Count -gt 0) {
    Invoke-ParallelJobs -JobSpecs $LibLinkJobs -MaxParallel 2 -PhaseLabel "Building libraries"
}

$script:MtimeCache.Clear()

# --- 4. Link executables (tkm.exe, tkm_audit.exe, and 22 examples) in parallel ---
$ExeLinkJobs = @()

if ($WantTkm) {
    $tkmDeps = @("build\obj\extra\main.obj", "build\obj\extra\tkm_studio.obj", "tkm_static.lib")
    $ResFile = $IconResources["tkm"]
    if ($ResFile) { $tkmDeps += $ResFile }
    if (Test-NeedsRebuild -Output "tkm.exe" -Inputs $tkmDeps) {
        $resArg = if ($ResFile) { "`"$ResFile`"" } else { "" }
        $ExeLinkJobs += [PSCustomObject]@{
            Name    = "tkm.exe"
            Output  = "tkm.exe"
            Command = "nvcc $NvccLink `"build\obj\extra\main.obj`" `"build\obj\extra\tkm_studio.obj`" tkm_static.lib $resArg -Xlinker `"/IMPLIB:build\tkm_exe.lib`" -lnvrtc -lcuda -lcublas -lcublasLt -lws2_32 -o tkm.exe"
        }
    } else {
        $script:SkippedCount++
    }
}

if ($WantAudit) {
    $auditExtra = @(
        "build\obj\extra\tkm_tokenizer.obj",
        "build\obj\extra\tkm_grammar.obj",
        "build\obj\extra\tkm_image.obj",
        "build\obj\extra\tkm_audio.obj",
        "build\obj\extra\tkm_studio.obj"
    )
    if ($IconResources["audit"]) { $auditExtra += $IconResources["audit"] }
    $auditInputs = $auditExtra + $AuditObjs + @("tkm_static.lib")
    if (Test-NeedsRebuild -Output "tkm_audit.exe" -Inputs $auditInputs) {
        $auditArgs = (($auditExtra + $AuditObjs) | ForEach-Object { "`"$_`"" }) -join " "
        $ExeLinkJobs += [PSCustomObject]@{
            Name    = "tkm_audit.exe"
            Output  = "tkm_audit.exe"
            Command = "nvcc $NvccLink $auditArgs tkm_static.lib -Xlinker `"/IMPLIB:build\tkm_audit.lib`" -lnvrtc -lcuda -lcublas -lcublasLt -lws2_32 -o tkm_audit.exe"
        }
    } else {
        $script:SkippedCount++
    }
}

if ($WantExamples) {
    foreach ($ex in $Examples) {
        $extraObjs = @()
        foreach ($e in $ex.Extra) { $extraObjs += "build\obj\extra\$e.obj" }
        if ($IconResources[$ex.Icon]) { $extraObjs += $IconResources[$ex.Icon] }
        $extraArgs = ($extraObjs | ForEach-Object { "`"$_`"" }) -join " "

        # DLL example
        $dllExe = "$($ex.Name).exe"
        $dllObj = "build\obj\examples_dll\$($ex.Name).obj"
        if (Test-NeedsRebuild -Output $dllExe -Inputs (@($dllObj, "tkm.lib") + $extraObjs)) {
            $ExeLinkJobs += [PSCustomObject]@{
                Name    = $dllExe
                Output  = $dllExe
                Command = "link.exe /nologo /OUT:`"$dllExe`" `"$dllObj`" $extraArgs tkm.lib $($ex.Libs)"
            }
        } else {
            $script:SkippedCount++
        }

        # Static example
        $staExe = "$($ex.Name)_static.exe"
        $staObj = "build\obj\examples_static\$($ex.Name).obj"
        if (Test-NeedsRebuild -Output $staExe -Inputs (@($staObj, "tkm_static.lib") + $extraObjs)) {
            $ExeLinkJobs += [PSCustomObject]@{
                Name    = $staExe
                Output  = $staExe
                Command = "link.exe /nologo /OUT:`"$staExe`" `"$staObj`" $extraArgs tkm_static.lib $($ex.Libs) $CudaLibs"
            }
        } else {
            $script:SkippedCount++
        }
    }
}

if ($ExeLinkJobs.Count -gt 0) {
    Invoke-ParallelJobs -JobSpecs $ExeLinkJobs -MaxParallel $Jobs -PhaseLabel "Linking executables"
}

$swTotal.Stop()
$totalSec = "{0:N2}s" -f $swTotal.Elapsed.TotalSeconds
Write-Host ""
Write-Host "[Success] Target '$Target' completed in $totalSec (built: $($script:CompiledCount), up-to-date: $($script:SkippedCount))."

if ($IsGate) {
    Write-Host ""
    Write-Host "========================================================================================="
    Write-Host "  TOKAMAK ONE-COMMAND CR & SAFETY GATE (Lint + Registry + Audit + 4-Tool Sanitizer)      "
    Write-Host "========================================================================================="
    if ($env:MULTI_SM -eq "1") {
        & powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\check_spills.ps1"
    } else {
        & powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\check_spills.ps1" -LintOnly
    }
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    & .\tkm.exe verify-registry
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $auditArgs = @()
    $sanArgs = @()
    if ($env:TKM_GATE_REPORT) {
        $auditArgs = @("--verbose", "--json", $env:TKM_GATE_REPORT)
        $sanArgs = @("--require-gpu", "--fail-on-skip", "--verbose")
    }
    & .\tkm_audit.exe --require-gpu @auditArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $sanPath = $null
    $sanCmd = Get-Command compute-sanitizer.exe -ErrorAction SilentlyContinue
    if ($sanCmd) {
        $sanPath = $sanCmd.Source
    } elseif (Test-Path (Join-Path $CudaPath "compute-sanitizer\compute-sanitizer.exe")) {
        $sanPath = Join-Path $CudaPath "compute-sanitizer\compute-sanitizer.exe"
    } elseif (Test-Path (Join-Path $CudaPath "bin\compute-sanitizer.exe")) {
        $sanPath = Join-Path $CudaPath "bin\compute-sanitizer.exe"
    }
    if (!$sanPath -and $env:TKM_GATE_REPORT) {
        Write-Host "[Gate FAIL] compute-sanitizer is required for a hardware report"
        exit 1
    }
    if ($sanPath) {
        foreach ($tool in @("memcheck", "initcheck", "synccheck", "racecheck")) {
            Write-Host "[Gate] compute-sanitizer --tool $tool --error-exitcode 1 .\tkm_audit.exe --sanitizer-fast $sanArgs"
            & $sanPath --tool $tool --error-exitcode 1 .\tkm_audit.exe --sanitizer-fast @sanArgs
            if ($LASTEXITCODE -ne 0) {
                Write-Host "[Gate FAIL] compute-sanitizer ($tool) detected an error!"
                exit $LASTEXITCODE
            }
        }
        Write-Host "[Gate PASS] All 4 compute-sanitizer tools (memcheck, initcheck, synccheck, racecheck) passed with 0 errors."
    } else {
        Write-Host "[Gate] compute-sanitizer.exe not found; skipped sanitizer phase."
    }
    exit 0
}
