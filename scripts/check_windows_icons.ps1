# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
# Run after build.bat all on Windows with the resource compiler available.
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName PresentationCore
$root = (Resolve-Path "$PSScriptRoot\..").Path
$sizes = 16,20,24,28,32,36,40,48,56,60,64,72,80,96,128,160,192,224,256
$families = [ordered]@{
    tkm   = @("tkm")
    audit = @("tkm_audit")
    serve = @("tkm_serve")
    train = @("tiny_llm_train", "tiny_diffusion_train", "qlora_finetune", "align_finetune")
    chat  = @("hf_llm_chat", "hf_vlm_chat")
    asr   = @("hf_whisper_asr")
    sdk   = @("sdk_minimal", "mnist_idx", "cifar10_bin", "hf_diffusion")
}

# Latin-1 is a reversible byte mapping for ordinal searches on Windows PowerShell 5.1.
$bytes = [Text.Encoding]::GetEncoding(28591)
$seen = @{}
$count = 0
foreach ($name in $families.Keys) {
    $path = if ($name -eq "tkm") { "$root\tkm.ico" } else { "$root\assets\brand\tools\$name.ico" }
    $hash = (Get-FileHash -LiteralPath $path).Hash
    if ($seen.ContainsKey($hash)) { throw "$name duplicates $($seen[$hash])" }
    $seen[$hash] = $name
    $ico = [IO.File]::ReadAllBytes($path)
    $decoder = [Windows.Media.Imaging.BitmapDecoder]::Create([uri]$path, "PreservePixelFormat", "OnLoad")
    if ($decoder.Frames.Count -ne $sizes.Count) { throw "$name has the wrong frame count" }

    $payloads = foreach ($i in 0..($sizes.Count - 1)) {
        $n = $sizes[$i]
        $frame = $decoder.Frames[$i]
        if ($frame.PixelWidth -ne $n -or $frame.PixelHeight -ne $n) { throw "$name expected $n px" }
        $image = [Windows.Media.Imaging.FormatConvertedBitmap]::new(
            $frame, [Windows.Media.PixelFormats]::Bgra32, $null, 0)
        $pixels = [byte[]]::new(4 * $n * $n)
        $image.CopyPixels($pixels, 4 * $n, 0)
        $opaque = 0
        for ($j = 3; $j -lt $pixels.Length; $j += 4) {
            if ($pixels[$j] -ge 128) { $opaque++ }
        }
        if ($opaque -lt 0.3 * $n * $n -or $opaque -gt 0.9 * $n * $n) {
            throw "$name has unexpected transparency at $n px"
        }

        $entry = 6 + 16 * $i
        $length = [BitConverter]::ToInt32($ico, $entry + 8)
        $offset = [BitConverter]::ToInt32($ico, $entry + 12)
        $bytes.GetString($ico, $offset, $length)
    }
    foreach ($target in $families[$name]) {
        $variants = @($target)
        if ($name -notin "tkm", "audit") { $variants += "${target}_static" }
        foreach ($variant in $variants) {
            $exe = $bytes.GetString([IO.File]::ReadAllBytes("$root\$variant.exe"))
            for ($i = 0; $i -lt $sizes.Count; $i++) {
                if ($exe.IndexOf($payloads[$i], [StringComparison]::Ordinal) -lt 0) {
                    throw "$variant.exe missing $name frame at $($sizes[$i]) px"
                }
            }
            $count++
        }
    }
}
Write-Host "Verified $count executables, $($seen.Count) distinct icons and $($sizes.Count) frames per icon."
