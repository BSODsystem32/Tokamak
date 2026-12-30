# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
"""Check round isolation, independent controls and exact per-target accounting."""
import argparse
import json
import os
from pathlib import Path
import tempfile

from audit_contract import command
from audit_verify import architectures


def check(exe, directory, gpu):
    command(exe, "--self-test")
    for options in (("--independent",), ("--verify-round", "--list"),
                    ("--verify-round", "--headless"), ("--verify-round", "--strict-ieee"),
                    ("--verify-round", "--auto"), ("--verify-round", "--case", "L1.15"),
                    ("--verify-round", "--case", "L1.25.unknown"),
                    ("--verify-round", "--filter", "spill"),
                    ("--verify-round", "--junit", str(directory / "invalid"))):
        if "[Audit CLI]" not in command(exe, *options, expected_exit=2):
            raise AssertionError(options)
    args = ("--verify-round", "--case", "L1.25.QKNorm", "--verbose")
    prefix = directory / "missing"
    failure = command(exe, *args, "--json", str(prefix), expected_exit=1,
                      env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"))
    if ("[Audit GPU]" not in failure or "[Audit round] strict" in failure or
            json.loads((directory / "missing.gpu.json").read_text())["summary"]["passed"]):
        raise AssertionError("missing GPU must stop the round with a failed report")
    if not gpu:
        print("PASS: key separation, retry after failure, CLI rejection and missing device")
        return

    # Even a failed compile must be counted as a request. It may not
    # become new evidence or allow later passes to start.
    prefix = directory / "compile-error"
    failed_log = command(exe, "--verify-round", "--case", "L1.0", "--json", str(prefix),
                         "--verbose", "--jobs", "4", expected_exit=1, timeout=600,
                         env=dict(os.environ, TKM_AUDIT_FAIL_FIXTURE="ptx"))
    report = json.loads((directory / "compile-error.gpu.json").read_text(encoding="utf-8"))
    row, = report["cases"]
    if (report["summary"]["passed"] or row["status"] != "FAIL" or
            row["nvrtc"] != {"requested": 20, "verified": 19, "reused": 0} or
            "TKM_AUDIT_COMPILE_PROBE" not in failed_log or "[Audit round] strict" in failed_log or
            (directory / "compile-error.strict.json").exists() or
            (directory / "compile-error.headless.json").exists()):
        raise AssertionError("a failed PTX compile was counted or the round continued")

    previous = None
    for name in ("reuse", "independent"):
        prefix = directory / name
        extra = ("--independent",) if name == "independent" else ()
        log = command(exe, *args, *extra, "--json", str(prefix), timeout=180)
        if log.count("[NVRTC reuse] target=CUBIN") != 3 or log.count("0 failures across 1 case") != 3:
            raise AssertionError(log[-700:])
        counts = []
        for phase in ("gpu", "strict", "headless"):
            report = json.loads((directory / f"{name}.{phase}.json").read_text())
            row, = report["cases"]
            if (not report["summary"]["passed"] or row["status"] != "PASS" or
                    row["id"] != "L1.25.QKNorm" or row["strict_ieee"] != (phase == "strict") or
                    row["mode"] != ("headless" if phase == "headless" else "gpu") or
                    ("--all-archs" in row["reproduce"]) != (phase == "headless")):
                raise AssertionError(row)
            stats = row["nvrtc"]
            matrix = row["zero_spill"]
            all_archs = phase == "headless"
            targets = architectures(matrix["nvrtc"], all_archs)
            expected = {(channels, dtype): targets[int(dtype == "bf16"):]
                        for channels in (24, 128, 512) for dtype in ("fp16", "bf16")}
            observed = {(m["channels"], m["dtype"]): m["sms"] for m in matrix["modules"]}
            if (matrix["all_archs"] is not all_archs or len(matrix["modules"]) != 6 or
                    any(m["id"] != row["id"] for m in matrix["modules"]) or observed != expected or
                    sum(map(len, observed.values())) != stats["requested"]):
                raise AssertionError(f"inconsistent {name}/{phase} target evidence: {matrix}")
            counts.append(stats["requested"])
            hits = counts[0] if phase == "headless" and not extra else 0
            if (stats["reused"] != hits or stats["verified"] + hits != stats["requested"] or
                    stats["verified"] < 0):
                raise AssertionError(stats)
        if not 6 <= counts[0] == counts[1] <= counts[2] or (previous and previous != counts):
            raise AssertionError(counts)
        previous = counts

    control = command(exe, "--verify-round", "--case", "L1.27", "--verbose", timeout=120)
    if control.count("[L1.27 Spill Gate Controls PASS]") != 3 or "[NVRTC reuse]" in control:
        raise AssertionError("controls must bypass reuse on every pass")
    # An existing file must never be consumed as evidence or truncated.
    marker = directory / "locked.gpu.json"
    marker.write_text("keep")
    log = command(exe, "--verify-round", "--case", "L1.27", "--json",
                  str(directory / "locked"), expected_exit=1)
    if marker.read_text() != "keep" or "[Audit report]" not in log or "[Audit round] strict" in log:
        raise AssertionError("the runner continued after report failure")
    late = directory / "late.strict.json"
    late.write_text("keep")
    log = command(exe, "--verify-round", "--case", "L1.27", "--json",
                  str(directory / "late"), expected_exit=1, timeout=120)
    first = json.loads((directory / "late.gpu.json").read_text(encoding="utf-8"))
    if (not first["summary"]["passed"] or late.read_text() != "keep" or
            "[Audit report]" not in log or "[Audit round] headless" in log or
            (directory / "late.headless.json").exists()):
        raise AssertionError("a partial round replaced or manufactured evidence")
    print(f"PASS: matched independent targets {previous}, repeated controls and report isolation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    with tempfile.TemporaryDirectory() as tmp:
        check(Path("tkm_audit.exe" if os.name == "nt" else "tkm_audit").resolve(strict=True),
              Path(tmp), parser.parse_args().gpu)
