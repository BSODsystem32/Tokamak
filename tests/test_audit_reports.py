# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
"""Parse audit reports independently, including failure and coverage paths."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET

from audit_contract import command


def check(exe, directory, gpu):
    def report(fmt, name, *args, success=True):
        path = directory / name
        log = command(exe, *args, "--" + fmt, str(path), expected_exit=0 if success else 1, timeout=300)
        text = path.read_text(encoding="utf-8")
        if fmt == "junit":
            return ET.fromstring(text)
        if fmt == "jsonl":
            rows = [json.loads(line) for line in text.splitlines()]
            cases, summary = rows[:-1], rows[-1]
        else:
            doc = json.loads(text)
            cases, summary = doc["cases"], doc["summary"]
        assert summary["type"] == "summary" and summary["passed"] is success
        assert summary["recorded"] == len(cases) and summary["version"] == 1
        for case in cases:
            assert case["type"] == "case" and case["id"] in case["reproduce"]
            assert case["status"] in {"PASS", "FAIL", "ERROR", "SKIP", "PARTIAL"}
            durations = case["stage_wall_ms"].values()
            assert all(value is None or value >= 0 for value in durations)
            assert abs(sum(t or 0 for t in durations) - case["elapsed_ms"]) < 0.01
            if case["status"] != "PASS":
                assert case["reproduce"] in log
        return cases

    host = ("--headless", "--case", "L2.Host.FD64", "--strict-ieee", "--jobs", "2")
    case, = report("json", "host result.json", *host)
    assert case["parent_id"] == "L2.math" and case["status"] == "PASS"
    assert case["mode"] == "headless" and case["strict_ieee"] and case["primary_sm"] is None
    assert case["stage_wall_ms"]["cpu_ref"] is not None and case["stage_wall_ms"]["gpu"] is None
    assert "--strict-ieee" in case["reproduce"] and "--jobs 2" in case["reproduce"]
    assert "[PASS]" in command(exe, *case["reproduce"].split()[1:])
    cases = report("jsonl", "quick.jsonl", "--headless", "--quick")
    assert len(cases) == 4 and all(c["status"] == "PASS" for c in cases)
    assert next(c for c in cases if c["id"] == "L2.sec")["stage_wall_ms"]["io"] is not None
    suite = report("junit", "cases.xml", "--headless", "--quick")
    assert suite.get("tests") == "4" and suite.get("errors") == "0"
    assert {c.get("name") for c in suite} == {c["id"] for c in cases}
    assert all("--headless" in c.findtext("system-out") for c in suite)

    protected = directory / "protected"
    protected.write_text("preserve me", encoding="utf-8")
    for options in (("--json",), ("--json", "--jobs"), ("--list", "--jsonl", "unused"),
                    ("--json", "unused", "--junit", "also-unused")):
        log = command(exe, "--headless", "--case", "L1.39h", *options, expected_exit=2)
        assert "[Audit CLI]" in log and "Mode=" not in log
    for blocked in (protected, directory):
        log = command(exe, "--headless", "--case", "L1.39h", "--json", str(blocked), expected_exit=1)
        assert "[Audit report] Cannot create" in log and "[AUDIT RESULT: PASS]" not in log
    assert protected.read_text(encoding="utf-8") == "preserve me"
    if os.name == "posix":
        # Fail a buffered report after exclusive creation. Only the child has
        # a one-byte regular-file limit. Its output pipes remain unlimited.
        import resource
        import signal

        def short_write():
            signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
            resource.setrlimit(resource.RLIMIT_FSIZE, (1, 1))

        short = directory / "short.json"
        result = subprocess.run([str(exe), "--headless", "--case", "L1.39h", "--json", str(short)],
                                capture_output=True, timeout=60, preexec_fn=short_write)
        assert result.returncode == 1 and b"[Audit report] Write failed" in result.stderr
        assert short.stat().st_size <= 1 and b"[AUDIT RESULT: PASS]" not in result.stdout

    # No selected callback must still yield a failed machine-readable summary.
    assert not report("jsonl", "empty.jsonl", "--headless", "-f", "no-such-audit-case", success=False)
    empty = report("junit", "empty.xml", "--headless", "-f", "no-such-audit-case", success=False)
    assert empty.get("errors") == "1" and empty.find("testcase/error") is not None

    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    missing = directory / "missing.json"
    command(exe, "--require-gpu", "--json", str(missing), env=env, expected_exit=1)
    assert not json.loads(missing.read_text(encoding="utf-8"))["summary"]["passed"]

    # Failed setup must restore the caller before writing a relative report.
    fail = dict(os.environ, TKM_AUDIT_FAIL_FIXTURE="gguf", TKM_AUDIT_TMPDIR=str(directory))
    for fmt in ("json", "junit"):
        path = directory / ("setup." + fmt)
        result = subprocess.run([str(exe), "--headless", "--case", "L2.sec", "--" + fmt, path.name],
                                cwd=directory, env=fail, capture_output=True, timeout=60)
        assert result.returncode == 1 and b"[Reproduce]" in result.stdout
        if fmt == "json":
            doc = json.loads(path.read_text(encoding="utf-8"))
            row, = doc["cases"]
            assert not doc["summary"]["passed"] and row["status"] == "ERROR"
            assert "write_temp_bytes" in row["detail"] and row["failures"] == 1
        else:
            root = ET.parse(path).getroot()
            assert root.get("errors") == "1" and "write_temp_bytes" in root.findtext("testcase/error")

    control, = report("json", "control.json", "--headless", "--case", "L1.27")
    evidence = control["spill"]
    assert control["status"] == "PASS" and evidence["negative_control"]
    assert evidence["target_sm"] > 0 and evidence["store_bytes"] + evidence["load_bytes"] > 0
    if gpu:
        qk, = report("json", "gpu.json", "--require-gpu", "--case", "L1.31.QKNorm.PartialWarp")
        assert qk["status"] == "PASS" and qk["primary_sm"] > 0
        assert (qk["shape"], qk["seed"], qk["dtype"]) == ("1x1x5x90", 1, "fp16")
        assert all(qk["stage_wall_ms"][s] is not None for s in ("compile", "gpu", "cpu_ref"))
        spill, = report("json", "jit.json", "--headless", "--case", "L1.25.QKNorm", "--all-archs")
        assert "--all-archs" in spill["reproduce"] and spill["stage_wall_ms"]["compile"] > 0
        for kind, dims in (("JitWindow", (64, 80, 96, 128)),
                           ("JitNonCausal", (128, 160, 256)), ("JitGdnTile", (120, 128))):
            key = "L1.25." + kind
            detail, = report("json", kind + ".json", "--headless", "--case", key)
            records = detail["zero_spill"]["modules"]
            assert len(records) == 2 * len(dims)
            assert {(r["id"], r["channels"], r["dtype"]) for r in records} == {
                (key, d, dtype) for d in dims for dtype in ("fp16", "bf16")}
        # Keep the first visible device even on runners using UUID masks.
        first = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        for fmt in ("json", "junit"):
            path = directory / ("partial." + fmt)
            command(exe, "--require-gpu", "--case", "L1.18.Pipeline", "--fail-on-skip",
                    "--" + fmt, str(path), env=dict(os.environ, CUDA_VISIBLE_DEVICES=first),
                    timeout=300, expected_exit=1)
            if fmt == "json":
                doc = json.loads(path.read_text(encoding="utf-8"))
                row, = doc["cases"]
                assert not doc["summary"]["passed"] and row["status"] == "PARTIAL"
                assert "only one GPU" in row["coverage_note"] and "--fail-on-skip" in row["reproduce"]
            else:
                assert ET.parse(path).getroot().get("failures") == "1"
    print("Audit reports, failure paths and reproduction checks OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        check(Path("tkm_audit.exe" if os.name == "nt" else "tkm_audit").resolve(strict=True),
              Path(tmp), args.gpu)
