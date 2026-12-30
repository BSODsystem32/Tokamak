# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
"""Check audit precision routing and the opt-in benchmark suite."""
import argparse
import os
from pathlib import Path
import re

from audit_contract import check_list, command
from audit_profile import ROW


def check(exe, gpu, timings):
    for options in (("--headless", "--benchmark"), ("--benchmark", "--quick"),
                    ("--benchmark", "--sanitizer-fast"), ("--benchmark", "--latest")):
        result = command(exe, "--list", *options, expected_exit=2)
        if "[Audit CLI]" not in result or "Mode=" in result:
            raise AssertionError(f"benchmark flag conflict reached execution: {options}")
    for strict in (False, True):
        options = ["--strict-ieee"] if strict else []
        banner = command(exe, "--headless", "--case", "L1.39h", *options)
        if f"--use_fast_math={'off' if strict else 'on'} " not in banner:
            raise AssertionError("misleading NVRTC flag")
        if gpu:
            log = command(exe, "--require-gpu", "--case", "L1.19", "--verbose", *options, timeout=300)
            if not re.search(rf"strict_ieee={int(strict)} checked training=[1-9]\d* inference=[1-9]\d*", log):
                raise AssertionError("missing training or inference mode checks")
    # Prevent bypassing the checked runtime initializer.
    for path in Path(__file__).parent.glob("tkm_audit*.cu"):
        if re.search(r"\btkm_runtime_ignite(?:_ex|_inference|_on_device)?\s*\(", path.read_text(encoding="utf-8")):
            raise AssertionError(f"{path} bypasses the checked initializer")
    if gpu:
        markers = {"L1.23": "Whisper GPU Mel (30s", "L1.23b": "W128 down_proj (",
                   "L1.23c": "[L1.23c Bench]"}
        check_list(exe, set(markers), "--benchmark")
        rejected = command(exe, "--benchmark", "--case", "L1.2", "--list", expected_exit=1)
        if "No available case" not in rejected:
            raise AssertionError("non-benchmark ID was not rejected")
        if not timings:
            return
        # command() captures stderr and stdout together, as in a CI profile.
        # Diagnostics from the next case must never split a buffered result.
        listed = command(exe, "--latest", "--list")
        expected = re.findall(r"(?m)^\s*(L\d\S*)[ \t]+", listed)
        combined = command(exe, "--latest", "--verbose", timeout=600)
        observed = [match[3] for line in combined.splitlines() if (match := ROW.match(line))]
        if not expected or observed != expected:
            raise AssertionError(f"verbose records differ from inventory: {observed} vs {expected}")
        for case, marker in markers.items():
            verbose = command(exe, "--require-gpu", "--case", case, "--verbose", timeout=300)
            if marker in verbose or "L1.23b QW (" in verbose or "[PASS]" not in verbose:
                raise AssertionError(f"unexpected verbose behavior for {case}")
            timed = command(exe, "--benchmark", "--case", case, timeout=300)
            if marker not in timed or (case == "L1.23b" and "L1.23b QW (" not in timed):
                raise AssertionError(f"missing explicit benchmark for {case}")
    print("Math modes and benchmark selection OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="exercise hardware mode checks")
    parser.add_argument("--timings", action="store_true", help="include benchmark runs (requires sm_80+)")
    args = parser.parse_args()
    check(Path("tkm_audit.exe" if os.name == "nt" else "tkm_audit").resolve(strict=True), args.gpu or args.timings, args.timings)
