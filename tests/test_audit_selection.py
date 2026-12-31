# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
"""Independent runner selection checks. No GPU is required by default."""
import argparse
import os
from pathlib import Path
import re

from audit_contract import GPU, MATH, check_list, command


def check(exe, gpu):
    if f"registry OK: {len(GPU | MATH)} cases" not in command(exe, "--self-test"):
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
    launch = command(exe, "--headless", "--case", "L1.38h", "--verbose")
    if "[Launch contract] shape and resource limits OK" not in launch:
        raise AssertionError("headless launch controls did not execute")
    plan = command(exe, "--headless", "--plan", "--tag", "kv")
    if (not all(key in plan for key in ("tags=", "requires=", "phase=", "cost=", "resources=",
                                         "modes=", "coverage=", "Total matching audit cases:"))
            or "[AUDIT RESULT:" in plan or "[Registry Check]" in plan):
        raise AssertionError(f"bad dry run: {plan[-750:]}")
    result = command(exe, "--headless", "--case", "L1.39h")
    if "0 failures across 1 case(s)" not in result or "[PASS]" not in result:
        raise AssertionError("selected host case did not execute")
    check_list(exe, {"L1.25." + name for name in
                     ("StandaloneNorm", "FusedCtaNormAct", "AdaLN", "QKNorm", "TwinGLU",
                      "JitWindow", "JitNonCausal", "JitGdnTile")},
               "--headless", "--subcases", "--case", "L1.25")
    check_list(exe, {"L2.Host.FD64", "L2.Host.MRoPE", "L2.Host.Norm", "L2.Host.Pool", "L2.Controls"},
               "--headless", "--subcases", "--case", "L2.math")
    for child in ("L2.1", "L2.2.RMSNorm"):
        result = command(exe, "--headless", "--case", child, expected_exit=2)
        if f"{child} requires a GPU" not in result:
            raise AssertionError(f"wrong mode accepted for {child}")
    for child in ("L2.Host", "L1.25.QK"):
        result = command(exe, "--headless", "--case", child, expected_exit=1)
        if "No available case" not in result:
            raise AssertionError(f"missing exact child not diagnosed: {child}")
    result = command(exe, "--headless", "--case", "L2.Host.Pool", "--subcases", expected_exit=2)
    if "--subcases requires a top-level selector" not in result:
        raise AssertionError("unexpected nested selection diagnostic")
    pool = command(exe, "--headless", "--case", "L2.Host.Pool", "--verbose")
    if "Headless Embed L2 PASS" not in pool or "Stage A PASS" in pool or "M-RoPE PASS" in pool:
        raise AssertionError("headless math subcase did not run in isolation")
    if gpu:
        check_list(exe, {"L1.40"}, "--require-gpu", "--tag", "nvrtc_targets")
        check_list(exe, {"L1.41"}, "--require-gpu", "--tag", "pending_errors")
        # This isolated subprocess is outside the sanitizer profiles.
        pending = command(exe, "--require-gpu", "--case", "L1.41", "--verbose",
                          env=dict(os.environ, TKM_AUDIT_PENDING_ERROR="1"))
        if ("[dispatch] graph replay=1" not in pending or
                not re.search(r"\[dispatch\] pending=([1-9]\d*) preserved=\1\b", pending)):
            raise AssertionError("missing graph replay or pending-error evidence")
        math = command(exe, "--require-gpu", "--subcases", "--case", "L2.math")
        if set(re.findall(r"(?m)^\s*L2\.(\d+)\s", math)) != set(map(str, range(1, 13))):
            raise AssertionError("incomplete math group coverage")
        result = command(exe, "--require-gpu", "--case", "L2.Host.Pool", expected_exit=2)
        if "L2.Host.Pool requires --headless" not in result:
            raise AssertionError("wrong mode accepted for the host-only subcase")
        for child in ("L2.2.RMSNorm", "L2.8.WeightedBwd", "L1.31.QKNorm.PartialWarp", "L1.18.Loader"):
            result = command(exe, "--require-gpu", "--case", child, "--verbose", timeout=300)
            if child not in result or "[PARTIAL]" in result or "0 failures across 1 case(s)" not in result:
                raise AssertionError(f"did not execute {child} independently")
            if child == "L2.2.RMSNorm" and ("RMSNorm Euler Orthogonality PASS" not in result
                                           or "LN Null-Space" in result or "Stage A PASS" in result):
                raise AssertionError("nested math selector ran wrong checks")
        jit = command(exe, "--headless", "--case", "L1.25.QKNorm", "--verbose", timeout=300)
        if "PASS] 6 kernel modules x fast archs" not in jit:
            raise AssertionError("expected only three QKNorm widths in both dtypes")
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
