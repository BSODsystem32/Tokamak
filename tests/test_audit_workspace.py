# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
"""Exercise private fixtures from a shared caller directory."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET


def cleanup_reports(exe, root, tmp, env):
    """Keep a real leftover file, independently of the case outcome."""
    for fmt in ("json", "jsonl", "junit"):
        for label, interrupted, cleanup, empty in (
            ("normal", False, False, False),
            ("cleanup", False, True, False),
            ("both", True, True, False),
            ("empty", False, False, True),
            ("empty-cleanup", False, True, True),
        ):
            dest = root / f"{label}.{fmt}"
            args = ["-f", "no-such-audit-case"] if empty else ["--case", "L2.sec"]
            cmd = [str(exe), "--headless", *args, "--" + fmt, dest.name]
            options = dict(env, TKM_AUDIT_FAIL_CLEANUP=str(int(cleanup)),
                           TKM_AUDIT_FAIL_FIXTURE="gguf" if interrupted else "")
            proc = subprocess.run(cmd, cwd=root, env=options, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, encoding="utf-8", errors="replace", timeout=60)
            passed = not (empty or interrupted or cleanup)
            assert proc.returncode == int(not passed), (cmd, proc.stdout[-500:])
            assert ("Unremoved fixtures" in proc.stdout) == cleanup
            assert ("[AUDIT RESULT: PASS]" in proc.stdout) == passed
            if fmt == "junit":
                suite = ET.parse(dest).getroot()
                nodes = suite.findall("testcase")
                expected = ["audit" if empty else "L2.sec"]
                if cleanup:
                    expected.append("audit.workspace_cleanup")
                assert [node.get("name") for node in nodes] == expected
                assert int(suite.get("tests")) == len(expected)
                assert int(suite.get("errors")) == len(suite.findall("testcase/error")) == (
                    int(empty or interrupted) + int(cleanup))
                assert suite.get("failures") == suite.get("skipped") == "0"
                assert (nodes[0].find("error") is not None) == (empty or interrupted)
                if cleanup:
                    assert nodes[-1].find("error").get("message") == "Workspace cleanup failed"
            else:
                content = dest.read_text(encoding="utf-8")
                if fmt == "jsonl":
                    rows = [json.loads(row) for row in content.splitlines()]
                    cases, summary = rows[:-1], rows[-1]
                else:
                    record = json.loads(content)
                    cases, summary = record["cases"], record["summary"]
                assert summary["passed"] is passed and summary.get("cleanup_failed", False) is cleanup
                assert summary["recorded"] == len(cases) == int(not empty)
                if cases:
                    assert cases[0]["id"] == "L2.sec"
                    assert cases[0]["status"] == ("ERROR" if interrupted else "PASS")
            if cleanup:
                work, = tmp.iterdir()
                marker, = work.iterdir()
                assert work.name.startswith("tkm-audit-") and marker.name == "cleanup-probe"
                marker.unlink()
                work.rmdir()
            assert not list(tmp.iterdir())
            if passed:
                original = dest.read_bytes()
                refused = subprocess.run(cmd, cwd=root, env=options, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, timeout=60)
                assert refused.returncode == 1 and b"Cannot create new file" in refused.stdout
                assert dest.read_bytes() == original and not list(tmp.iterdir())
    print("PASS: cleanup and case errors counted independently in JSON, JSONL and JUnit")


def check(exe, root, gpu):
    tmp = root / "temp with spaces"
    tmp.mkdir()
    cache = root / "existing-cache"
    cache.mkdir()
    old = root / "_tmp_jit_clear_audit"
    old.mkdir()
    targets = root / "target-cache"
    targets.mkdir()
    sentinel = targets / ("b" * 64 + ".tkmjit")
    sentinel.write_bytes(b"caller target")
    protected = [root / "tkm_sec_test_bad.gguf", old / "deadbeef.tkmjit",
                 cache / ("a" * 64 + ".tkmjit"), cache / "deadbeef.tkmjit.tmp.999.0"]
    for path in protected:
        path.write_bytes(b"owned by caller")
    env = dict(os.environ, TKM_AUDIT_TMPDIR=str(tmp), TKM_CACHE_DIR=str(cache))

    def execute(label, *args, success=True, **changes):
        path = root / (label + ".json")
        result = subprocess.run([str(exe), *args, "--json", path.name], cwd=root,
                                env=dict(env, **changes), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, encoding="utf-8", errors="replace", timeout=180)
        if result.returncode != int(not success) or not path.is_file():
            raise AssertionError(f"{label}: {result.returncode}\n{result.stdout[-600:]}")
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["summary"]["passed"] != success:
            raise AssertionError(label)
        return report, result.stdout

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as clients:
        futures = [clients.submit(execute, f"ok-{i}", "--headless", "--case", "L2.sec") for i in range(2)]
        for f in futures:
            if f.result()[0]["cases"][0]["status"] != "PASS":
                raise AssertionError("parallel fixture run did not finish")
    failed, _ = execute("interrupted", "--headless", "--case", "L2.sec",
                        success=False, TKM_AUDIT_FAIL_FIXTURE="gguf")
    if failed["cases"][0]["status"] != "ERROR":
        raise AssertionError("missing setup error")
    _, log = execute("bad-root", "--headless", "--case", "L2.sec", success=False,
                     TKM_AUDIT_TMPDIR=str(protected[0]))
    if "[Audit workspace]" not in log:
        raise AssertionError("invalid root silently fell back to caller")
    cleanup_reports(exe, root, tmp, env)
    if gpu:
        _, targets_log = execute("targets", "--require-gpu", "--case", "L1.40", "--verbose",
                                 TKM_NO_CACHE="1")
        if "cache=disabled" not in targets_log:
            raise AssertionError("target probe ignored the caller's cache policy")
        _, log = execute("probe", "--require-gpu", "--case", "L1.15", "--verbose",
                         TKM_NO_CACHE="1")
        if "ColdMiss=1 WarmHit=1 max_d=0.00e+00" not in log:
            raise AssertionError("missing cold/warm parity")
        execute("regular", "--require-gpu", "--case", "L1.1a", TKM_NO_CACHE="0")
    if list(targets.iterdir()) != [sentinel] or sentinel.read_bytes() != b"caller target":
        raise AssertionError("target probe changed the caller directory")
    if any(path.read_bytes() != b"owned by caller" for path in protected):
        raise AssertionError("caller fixture or cache overwritten")
    if set(cache.iterdir()) != set(protected[2:]) or list(tmp.iterdir()):
        raise AssertionError("unexpected cache entry or leaked private workspace")
    print("PASS: private workspaces, existing files, relative reports and exit cleanup")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        check(Path("tkm_audit.exe" if os.name == "nt" else "tkm_audit").resolve(strict=True),
              Path(directory), args.gpu)
