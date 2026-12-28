# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
"""Check public audit selection against an independent baseline, without launching a full audit."""
import argparse
import os
from pathlib import Path
import re
import subprocess

HOST = set("L1.0 L1.39h L1.38h L1.31h L1.32h L1.25 L1.26 L1.27 L1.28".split())
MATH = set("L2.math L2.tok L2.gram L2.img L2.aud L2.sec".split())
SAN = {"L1.24", "L1.24b"}
RECENT = set(("L1.36 L1.37 L1.18 L1.19 L1.20 L1.21 L1.22 L1.23 L1.23b L1.29 L1.31 "
              "L1.32 L1.33 L1.34 L1.35 L1.38 L1.38b L1.38c L1.39 L1.23c").split())
GPU = HOST | SAN | RECENT | {"L1.1a", "L1.1b"} | {f"L1.{i}" for i in range(2, 18)}
SPILL = {"L1.25", "L1.27"}


def command(exe, *options, success=True, env=None):
    result = subprocess.run([str(exe), *options], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            encoding="utf-8", errors="replace", env=env, timeout=60)
    if (result.returncode == 0) != success:
        raise AssertionError(f"{options}: exit {result.returncode}\n{result.stdout[-750:]}")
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


def check(exe, gpu):
    check_list(exe, HOST | MATH, "--headless")
    check_list(exe, HOST, "--headless", "--layer1", "--strict-ieee")
    check_list(exe, MATH, "--headless", "--layer2")
    check_list(exe, SPILL, "--headless", "-f", "SpIlL")
    check_list(exe, {"L1.38h"}, "--headless", "--filter", "kv_grid_limits")
    miss = command(exe, "--headless", "-f", "no-such-audit-case", success=False)
    if "matched 0 audit cases" not in miss:
        raise AssertionError("missing zero-match diagnostic")
    smoke = command(exe, "--headless", "--jobs", "1", "-f", "kv_layout_guard")
    if "Jobs=1" not in smoke or "L1.39h" not in smoke or "0 failures across 1 case(s)" not in smoke:
        raise AssertionError("headless single-case execution changed")
    if gpu:
        check_list(exe, GPU | MATH)
        check_list(exe, GPU, "--layer1")
        check_list(exe, MATH, "--layer2")
        check_list(exe, RECENT | (HOST - {"L1.0"}) | SAN | {"L2.img"}, "--latest")
        check_list(exe, SAN, "--sanitizer-fast")
        check_list(exe, SPILL, "-f", "spill")
    print(f"Audit contract OK: headless={len(HOST|MATH)}, GPU={len(GPU|MATH) if gpu else 'not requested'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="also require the full hardware lists")
    args = parser.parse_args()
    check(Path("tkm_audit.exe" if os.name == "nt" else "tkm_audit").resolve(strict=True), args.gpu)
