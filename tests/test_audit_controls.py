# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
"""Exercise rejection paths in isolated processes and verify GPU profile membership."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from audit_contract import check_fixture_failure, check_list, command

PROFILES = {
    "kv": ["L1.38", "L1.38b", "L1.38c", "L1.39"],
    "attention": ["L1.23c"],
    "fusion": ["L1.1b", "L1.31", "L1.33"],
    "quant": ["L1.23b"],
    "moe": ["L1.12.QuantMoE", "L1.12.MoEKV", "L1.12.GroupedMoE"],
}


def reject(exe, *args, reason, code=1, env=None):
    result = subprocess.run([str(exe), *args], encoding="utf-8", errors="replace",
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60, env=env)
    if (result.returncode != code or reason not in result.stdout or
            "[AUDIT RESULT: PASS]" in result.stdout or "registry OK" in result.stdout):
        raise AssertionError(f"{args} exit={result.returncode} expected {reason}: {result.stdout[-600:]}")


def controls(exe):
    if "Audit registry OK" not in command(exe, "--self-test"):
        raise AssertionError("missing self-test result")
    for fault, reason in {
        "nan": "[FAIL] nonfinite nan", "inf": "[FAIL] nonfinite inf",
        "empty": "[ERROR] empty comparison", "readback": "tkm_audit_pull_arena_tensor(",
        "ptxas": "INCONCLUSIVE sm_86", "spill": "SPILL sm_86 kernel 'k' register spill: 8",
        "sm75": "[SKIP] FA2 MMA64 requires sm_80", "fallback": "expected=MMA64 actual=WMMA32",
    }.items():
        reject(exe, "--self-test", "--inject", fault, reason=reason)
    reject(exe, "--self-test", "--inject", "typo", reason="Unknown self-test injection", code=2)
    reject(exe, "--inject", "empty", reason="Unknown argument", code=2)
    reject(exe, "--self-test", "--inject", "nan", "--verbose", reason="Unknown argument", code=2)
    reject(exe, "--headless", "--case", "missing", reason="No available case")
    check_fixture_failure(exe)
    log = command(exe, "--headless", "--case", "L1.28", "--verbose", timeout=180)
    rows = re.findall(r"\[L1.28 Guard\] (\w+) (parse|bind): ([^\r\n]+)", log)
    if len(rows) != 31 or len({row[0] for row in rows}) != 31:
        raise AssertionError("missing or duplicate guard")
    if {name for name, stage, _ in rows if stage == "parse"} != {
        "qkn_d_" + suffix for suffix in ("zero", "frac", "round", "suffix", "neg", "nan", "inf", "range")
    }:
        raise AssertionError("unexpected rejection stage")
    opt = "--sanitizer-profile"
    for args in [(), ("typo",), ("kv", opt, "kv"), ("kv", "--sanitizer-fast"), ("fusion", "--auto"),
                 ("attention", "--headless"), ("moe", "--subcases"), ("kv", "--case", "L1.38"),
                 ("quant", "-f", "w4"), ("kv", "--tag", "kv"), ("kv", "--all-archs")]:
        reject(exe, "--list", opt, *args, code=2, reason="[Audit CLI]")
    print("PASS: isolated negative controls and 31 specific DSL rejections")


def profiles(exe):
    opt = "--sanitizer-profile"
    reject(exe, opt, "attention", "--list", reason="[Audit GPU]",
           env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"))
    check_list(exe, {"L1.24", "L1.24b"}, "--sanitizer-fast")
    with tempfile.TemporaryDirectory() as tmp:
        primary = None
        for name, ids in PROFILES.items():
            check_list(exe, set(ids), opt, name, "--plan")
            path = Path(tmp) / (name + ".json")
            skip = name == "attention" and primary is not None and primary < 80
            log = command(exe, "--require-gpu", opt, name, "--json", str(path),
                          expected_exit=1 if skip else 0, timeout=600)
            doc = json.loads(path.read_text(encoding="utf-8"))
            if skip:
                if ("requires sm_80 or later" not in log or doc["summary"]["passed"] or
                        [(c["id"], c["status"]) for c in doc["cases"]] != [("L1.23c", "SKIP")]):
                    raise AssertionError("unsupported SM reported as covered")
                print("SKIP: attention requires SM80+, verified profile rejection")
                continue
            summary = doc["summary"]
            if (not summary["passed"] or summary["recorded"] != len(ids) or
                    any(summary[k] for k in ("partial", "skipped", "skipped_parts")) or
                    [c["id"] for c in doc["cases"]] != ids):
                raise AssertionError(f"wrong profile or order: {name}")
            for case in doc["cases"]:
                primary = case["primary_sm"]
                replay = case["reproduce"]
                if (case["status"] != "PASS" or opt in replay or "--fail-on-skip" not in replay or
                        "--case " + case["id"] + " --require-gpu" not in replay):
                    raise AssertionError(f"incomplete profile: {case}")
            print(f"PASS: {name} {', '.join(ids)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="check profile execution and unsupported SM handling")
    args = parser.parse_args()
    exe = Path("tkm_audit.exe" if os.name == "nt" else "tkm_audit").resolve(strict=True)
    controls(exe)
    if args.gpu:
        profiles(exe)
