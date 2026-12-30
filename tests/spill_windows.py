# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
"""Exercise Windows PowerShell with the POSIX report corpus and x64 names."""
import json
import subprocess
import unittest

from test_spill_reports import BAD, CASES, CLEAN, ROOT


def windows_cases():
    for name, targets, log, expected in CASES:
        yield name, targets, log, expected, ""

    # Keep the expected spellings independent of the parser and its inventory.
    norm = "_Z18k_whisper_mel_normPfPKiy"
    stft = "_Z28k_whisper_stft_mel_log10_maxPKfyyS0_S0_S0_S0_PK4int2PfPiii"
    source = r"src\tkm_audio_gpu.cu"

    def kernel(symbol):
        return CLEAN.replace("'k'", f"'{symbol}'").replace("for k", f"for {symbol}")

    report = kernel(norm) + kernel(stft)
    yield "x64 names", "86", report, "OK", source
    yield "omitted entry", "86", kernel(norm), BAD, source
    yield "wrong ABI", "86", report.replace(norm, norm[:-1] + "m"), BAD, source
    yield "wrong source", "86", report, BAD, "src/tkm_multigpu.cu"
    yield "missing inventory", "86", CLEAN, BAD, "src/tkm_no_inventory.cu"
    yield "omitted on one SM", "75,86", report + kernel(norm).replace("sm_86", "sm_75"), BAD, source


class WindowsSpillReports(unittest.TestCase):
    def test_reports(self):
        # One Windows PowerShell process for the entire corpus.
        script = r"""
        $ErrorActionPreference = "Stop"
        $cases = [Console]::In.ReadToEnd() | ConvertFrom-Json
        foreach ($case in $cases) {
            $result = "OK"
            try {
                & .\scripts\spill_report.ps1 -Lines ($case.log -split "\n") `
                    -ArchList ($case.targets -split ",") -Source $case.source -FullSweep:([bool]$case.source)
            } catch {
                $result = $_.Exception.Message
            }
            if (!$result.StartsWith($case.expected)) {
                throw "$($case.name) expected $($case.expected), got $result"
            }
        }
        $audio = $cases | Where-Object { $_.name -eq "x64 names" }
        $rows = @(& .\scripts\spill_report.ps1 -Lines ($audio.log -split "\n") -ArchList "86" `
                  -Source $audio.source -FullSweep -PrintCounts)
        if ($rows.Count -ne 2 -or $rows[0].Trim() -cne "[ENTRY COUNTS] $($audio.source) sm_86=2" -or
            $rows[1].Trim() -cne "[0-SPILL] $($audio.source)") {
            throw "Unexpected sweep summary: $rows"
        }
        Write-Output ("checked=" + $cases.Count)
        """
        cases = [dict(name=n, targets=t, log=l, expected=e, source=s)
                 for n, t, l, e, s in windows_cases()]
        run = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive",
                              "-ExecutionPolicy", "Bypass", "-Command", script],
                             cwd=ROOT, input=json.dumps(cases).encode(),
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=45)
        self.assertEqual(run.returncode, 0, run.stdout.decode(errors="replace"))
        self.assertEqual(run.stdout.strip(), f"checked={len(cases)}".encode())


if __name__ == "__main__":
    unittest.main()
