# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
"""Independent runner selection checks. No GPU is required by default."""
import argparse
import os
from pathlib import Path
import re

from audit_contract import check_list, command


def check(exe, gpu):
    if "registry OK: 57 cases" not in command(exe, "--self-test"):
        raise AssertionError("unexpected top-level registry")
    check_list(exe, {"L1.40h"}, "--headless", "--tag", "nvrtc_policy")
    check_list(exe, {"L1.38h"}, "--headless", "--case", "L1.38h")
    check_list(exe, {"L1.25", "L1.27"}, "--headless", "--tag", "spill")
    check_list(exe, {"L1.39h", "L1.38h", "L1.32h", "L2.sec"}, "--headless", "--quick")
    for options in (("--case", "L1.38"), ("--case", "l1.38h"), ("--tag", "spil"),
                    ("--tag", "KV"), ("--case", "L1.38h", "--layer2"), ("--case", "L1.40")):
        result = command(exe, "--headless", "--list", *options, expected_exit=1)
        if "No available case" not in result or "[AUDIT RESULT:" in result:
            raise AssertionError(f"bad unavailable selector diagnostic for {options}")
    for options in (("--tag", ""), ("--case",), ("--tag", "kv", "-f", "kv"),
                    ("--case", "L1.38h", "--case", "L1.38h"), ("--quick", "--latest"),
                    ("--self-test", "--list")):
        result = command(exe, "--headless", "--list", *options, expected_exit=2)
        if "[Audit CLI]" not in result or "Mode=" in result:
            raise AssertionError(f"invalid options reached execution: {options}")
    plan = command(exe, "--headless", "--plan", "--tag", "kv")
    if (not all(key in plan for key in ("tags=", "requires=", "phase=", "cost=", "resources=",
                                         "modes=", "coverage=", "Total matching audit cases:"))
            or "[AUDIT RESULT:" in plan or "[Registry Check]" in plan):
        raise AssertionError(f"bad dry run: {plan[-750:]}")
    result = command(exe, "--headless", "--case", "L1.39h")
    if "0 failures across 1 case(s)" not in result or "[PASS]" not in result:
        raise AssertionError("selected host case did not execute")
    if gpu:
        check_list(exe, {"L1.40"}, "--require-gpu", "--tag", "nvrtc_targets")
        check_list(exe, {"L1.2"}, "--require-gpu", "--case", "L1.2")
        legacy = command(exe, "--list", "-f", "L1.2", "--require-gpu")
        if not re.search(r"(?m)^\s*L1\.20\s", legacy):
            raise AssertionError("legacy substring filter changed")
        result = command(exe, "--require-gpu", "--case", "L1.2", timeout=300)
        if "0 failures across 1 case(s)" not in result or "L1.20 " in result:
            raise AssertionError("exact GPU selector was not exclusive")
    print("Exact selection, tags, quick suite and dry run OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    check(Path("tkm_audit.exe" if os.name == "nt" else "tkm_audit").resolve(strict=True), args.gpu)
