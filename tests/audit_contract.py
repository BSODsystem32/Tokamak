# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
"""Check audit selection and optionally verify the two hosted CI executions."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

HOST = set("L1.0 L1.40h L1.39h L1.38h L1.31h L1.32h L1.25 L1.26 L1.27 L1.28".split())
MATH = set("L2.math L2.tok L2.gram L2.img L2.aud L2.sec".split())
SAN = {"L1.24", "L1.24b"}
RECENT = set(("L1.36 L1.37 L1.18 L1.19 L1.20 L1.21 L1.22 L1.23 L1.23b L1.29 L1.31 "
              "L1.32 L1.33 L1.34 L1.35 L1.38 L1.38b L1.38c L1.39 L1.40 L1.41 L1.41b L1.42 L1.46 L1.48 L1.50 L1.43 L1.49 L1.44 L1.23c").split())
GPU = HOST | SAN | RECENT | {"L1.1a", "L1.1b"} | {f"L1.{i}" for i in range(2, 18)}
SPILL = {"L1.25", "L1.27"}


def command(exe, *options, expected_exit=0, env=None, timeout=60):
    result = subprocess.run([str(exe), *options], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            encoding="utf-8", errors="replace", env=env, timeout=timeout)
    if result.returncode != expected_exit:
        raise AssertionError(f"{options}: expected exit {expected_exit}, got {result.returncode}\n{result.stdout[-750:]}")
    return result.stdout


def check_list(exe, expected, *options):
    log = command(exe, "--list", *options)
    rows = re.findall(r"(?m)^\s*(L\d\S*)[ \t]+", log)
    totals = re.findall(r"Total matching audit cases: (\d+)", log)
    if set(rows) != expected or len(rows) != len(expected) or totals != [str(len(expected))]:
        raise AssertionError(f"{options}: missing {expected-set(rows)}, extra {set(rows)-expected}, "
                             f"listed {len(rows)}, totals {totals}")
    if "[AUDIT RESULT:" in log:
        raise AssertionError("listing unexpectedly executed a suite")


def check_execution(log, expected, strict):
    mode = "Strict IEEE-754" if strict else "Default --use_fast_math"
    banners = re.findall(r"\(Mode=(.*?) \| NVRTC=(.*?) \| Jobs=(\d+)\)", log)
    if (len(banners) != 1 or banners[0][:2] != ("Headless CI (Compiler+NVRTC+FP64)", mode)
            or int(banners[0][2]) < 1):
        raise AssertionError(f"expected headless {mode}, got {banners}")
    rows = re.findall(r"(?m)^[ \t]*\[PASS\] +\([ \d.]+ ms\) +(L\d\S*)[ \t]+", log)
    if set(rows) != expected or len(rows) != len(expected) or re.search(r"\[(?:FAIL|SKIP(?:PED)?)\]", log):
        raise AssertionError(f"{mode}: expected {sorted(expected)}, got {rows}")
    results = re.findall(r"\[AUDIT RESULT: PASS\] 0 failures across (\d+) case\(s\)", log)
    if log.count("[AUDIT RESULT:") != 1 or results != [str(len(expected))]:
        raise AssertionError(f"{mode}: expected a single PASS for {len(expected)} cases, got {results}")
    return len(rows), int(banners[0][2])


def report_execution(result, log, strict, expected, elapsed_ms, *, evidence_ok=True):
    """Verify a captured command without launching another audit."""
    mode = "strict" if strict else "default"
    verified, jobs = 0, "unknown"
    try:
        result.check_returncode()
        if evidence_ok:
            verified, jobs = check_execution(log, expected, strict)
        return dict(verified=verified, jobs=jobs)
    finally:
        print(f"[CI audit] mode={mode} elapsed_ms={elapsed_ms:.3f} exit={result.returncode} "
              f"verified={verified}/{len(expected)} jobs={jobs}", flush=True)


def run_mode(exe, strict, expected, options):
    start = time.monotonic_ns()
    result = subprocess.run([str(exe), "--headless", *options, "--verbose"], stdout=subprocess.PIPE)
    elapsed_ms = (time.monotonic_ns() - start) / 1_000_000
    sys.stdout.buffer.write(result.stdout)
    sys.stdout.buffer.flush()
    report_execution(result, result.stdout.decode("utf-8", errors="replace"), strict, expected, elapsed_ms)


def run_ci(exe):
    # Consume the existing CI runs once. Verbose output includes one row per completed callback.
    for strict, expected, options in ((False, HOST | MATH, ("--all-archs",)),
                                      (True, HOST, ("--layer1", "--strict-ieee"))):
        run_mode(exe, strict, expected, options)


def check_fixture_failure(exe):
    # Inject a missing parent inside the isolated fixture workspace.
    with tempfile.TemporaryDirectory() as tmp:
        fail = dict(os.environ, TKM_AUDIT_FAIL_FIXTURE="gguf", TKM_AUDIT_TMPDIR=tmp)
        result = subprocess.run([str(exe), "--headless", "-f", "L2.sec"], cwd=tmp, env=fail,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                encoding="utf-8", errors="replace", timeout=60)
        if (result.returncode != 1 or "[FAIL][setup]" not in result.stdout
                or "write_temp_bytes" not in result.stdout or "0 failures across" in result.stdout):
            raise AssertionError(f"unwritable fixture was not diagnosed: {result.stdout[-750:]}")


def check(exe, gpu):
    check_fixture_failure(exe)
    check_list(exe, HOST | MATH, "--headless")
    check_list(exe, HOST, "--headless", "--layer1", "--strict-ieee")
    check_list(exe, MATH, "--headless", "--layer2")
    check_list(exe, {"L2.math"}, "--headless", "-f", "98-Op")
    check_list(exe, SPILL, "--headless", "-f", "SpIlL")
    check_list(exe, {"L1.38h"}, "--headless", "--filter", "kv_grid_limits")
    miss = command(exe, "--headless", "-f", "no-such-audit-case", expected_exit=1)
    if "matched 0 audit cases" not in miss:
        raise AssertionError("missing zero-match diagnostic")
    hidden = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    for suite in ("--latest", "--sanitizer-fast"):
        for extra in ((), ("--list",)):
            conflict = command(exe, "--headless", suite, *extra, expected_exit=2)
            if "[Audit CLI]" not in conflict or "Mode=" in conflict:
                raise AssertionError(f"{suite}: expected incompatible headless mode")
            rejected = command(exe, suite, *extra, env=hidden, expected_exit=1)
            # Hosted runners can lack a usable driver even with all devices hidden.
            no_device = f"{suite} requires a CUDA GPU" in rejected
            probe_error = "[Audit GPU] cudaGetDeviceCount failed:" in rejected
            if not (no_device or probe_error) or "Mode=" in rejected or "[AUDIT RESULT:" in rejected:
                raise AssertionError(f"{suite}: expected a GPU diagnostic, got {rejected[-500:]}")
    smoke = command(exe, "--headless", "--jobs", "1", "-f", "kv_layout_guard")
    if "Jobs=1" not in smoke or "L1.39h" not in smoke or "0 failures across 1 case(s)" not in smoke:
        raise AssertionError("headless single-case execution changed")
    for options in (("--strict-ieeeX",), ("--all-arch",), ("-f",), ("--filter", ""),
                    ("--filter", "--verbose"), ("--jobs",), ("--jobs", "abc"), ("-j", "+1"), ("-j", " 1"),
                    ("--jobs", "1x"), ("-j", "65"), ("-j", "-1"), ("-j", "0"),
                    ("-j", "99999999999999999"), ("-j", "1", "--jobs", "2"),
                    ("-f", "kv", "--filter", "spill"), ("--latest", "--headless"),
                    ("--headless", "--sanitizer-fast"), ("--layer1", "--layer2"),
                    ("--latest", "--layer1"), ("--layer2", "--sanitizer-fast")):
        invalid = command(exe, "--list", *options, expected_exit=2)
        if "[Audit CLI]" not in invalid or "Mode=" in invalid:
            raise AssertionError(f"invalid options reached execution: {options}")
    check_list(exe, set(), "--headless", "-f", "no-such-audit-case")
    check_list(exe, SPILL, "--headless", "-j", "64", "-f", "spill")
    for conflict in (("--headless", "--require-gpu"), ("--auto", "--require-gpu"),
                     ("--auto", "--headless")):
        command(exe, "--list", *conflict, expected_exit=2)
    if gpu:
        required = command(exe, "--require-gpu", "--list", expected_exit=1, env=hidden)
        if "[Audit GPU]" not in required or "Mode=" in required:
            raise AssertionError("missing hardware must not report an audit pass")
        if "Mode=Headless CI" not in command(exe, "--auto", "--list", env=hidden):
            raise AssertionError("auto did not select headless on an empty device list")
        check_list(exe, GPU | MATH, "--require-gpu")
        # Keep a pre-existing GPU mask, even when CI exposes GPUs by UUID.
        first = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        single = dict(os.environ, CUDA_VISIBLE_DEVICES=first)
        partial = command(exe, "--require-gpu", "--fail-on-skip", "-f", "L1.18",
                          env=single, expected_exit=1, timeout=300)
        if ("[PARTIAL]" not in partial or "cross-device" not in partial or
                "partial=1 skipped_cases=0" not in partial or "[AUDIT RESULT: FAIL]" not in partial or
                "--fail-on-skip requires complete coverage" not in partial):
            raise AssertionError("single-device simulation was not marked partial")
        check_list(exe, GPU, "--layer1")
        check_list(exe, MATH, "--layer2")
        check_list(exe, RECENT | (HOST - {"L1.0"}) | SAN | {"L2.img"}, "--latest")
        check_list(exe, SAN, "--sanitizer-fast")
        check_list(exe, SPILL, "-f", "spill")
    print(f"Audit contract OK: headless={len(HOST|MATH)}, GPU={len(GPU|MATH) if gpu else 'not requested'}",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="also require the full hardware lists")
    parser.add_argument("--ci", action="store_true", help="run and verify full and strict headless audits")
    args = parser.parse_args()
    exe = Path("tkm_audit.exe" if os.name == "nt" else "tkm_audit").resolve(strict=True)
    check(exe, args.gpu)
    if args.ci:
        run_ci(exe)
