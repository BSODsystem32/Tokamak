# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
"""Offline checks for profile wiring and failure propagation. No CUDA installation required."""
import contextlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import run_audit
from test_audit_verify import fixture

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"


def job(file, name):
    # Only inspect named jobs and direct command lines. This is not a YAML parser.
    text = (WORKFLOWS / file).read_text(encoding="utf-8")
    section = text.split(f"\n  {name}:\n", 1)[1]
    return re.split(r"(?m)^  [\w-]+:\s*$", section, maxsplit=1)[0]


class Workflows(unittest.TestCase):
    def profiles(self, text, expected):
        commands = re.findall(r"(?m)^ +python3? tests[/\\]run_audit\.py ([\w-]+) .*$", text)
        self.assertCountEqual(commands, expected)
        lines = text.splitlines()
        for i, line in enumerate(lines):
            if "run_audit.py" in line:
                self.assertIn("--out", line)
                self.assertIn("AUDIT_ROOT", line)
                if line.strip().startswith("python "):
                    self.assertEqual(lines[i+1].strip(), "if %ERRORLEVEL% neq 0 exit /b 1")
        self.assertRegex(text, r"if: always\(\)\s+uses: actions/upload-artifact@[0-9a-f]{40}")
        self.assertIn("runner.temp }}/${{ env.AUDIT_ROOT }}", text)
        self.assertIn("if-no-files-found: error", text)

    def test_build_jobs(self):
        ci = job("ci.yml", "build-and-verify")
        self.profiles(ci, ["static", "ci", "ci-strict", "lint", "ci", "ci-strict"])
        for test in ("profile", "scheduler", "workspace", "round", "verify", "workflows"):
            self.assertEqual(ci.count(f"test_audit_{test}.py"), 2)
        self.assertEqual(ci.count("Headless and strict audits"), 2)
        self.assertEqual(ci.count("tests/audit_contract.py") + ci.count("tests\\audit_contract.py"), 2)
        self.assertNotIn("audit_contract.py --ci", ci)
        self.assertNotIn(" --verify-round", ci)
        self.assertIn("TKM_SPILL_JOBS=4 TKM_SPILL_THREADS=1", ci)
        self.profiles(job("ci.yml", "asan-ubsan-and-lint"), ["asan"])
        gpu = job("ci.yml", "gpu-sanitizer-audit")
        self.assertIn("github.event_name == 'workflow_dispatch'", gpu)
        self.assertIn("TKM_NO_CACHE=1 ./tkm_audit --require-gpu --fail-on-skip -f nvrtc_targets --verbose", gpu)
        self.assertIn("inputs.run_gpu_sanitizer == true", gpu)
        self.profiles(gpu, ["gpu-fast", "gate", "gpu-qknorm", "gpu-spill"])

    def test_release(self):
        build = job("release.yml", "build-release-artifacts")
        self.profiles(build, ["release", "release-strict"] * 2)
        self.assertIn("needs: preflight", build)
        for name in ("verify-release", "publish-github-release"):
            collect = job("release.yml", name)
            self.assertIn("needs: [preflight, build-release-artifacts]", collect)
            self.assertNotIn("AUDIT_ROOT", collect)
            self.assertIn("uses: ./.github/actions/collect-release", collect)
        action = (WORKFLOWS.parent / "actions/collect-release/action.yml").read_text(encoding="utf-8")
        self.assertEqual(action.count("uses: actions/download-artifact@"), 4)
        self.assertNotIn("audit-release", action)
        self.assertNotIn("AUDIT_ROOT", action)

    def simulate(self, exit_code=0, partial=False, corrupt=False, mismatch=False):
        profile = "gpu-strict" if partial else "ci"
        log, doc = fixture(profile, partial=partial)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / "tkm_audit"
            exe.write_bytes(b"fixture")
            dest = root / "fresh report"
            summary = root / "step.md"

            def execute(args, env, stdout, stderr):
                stdout.write(log.encode())
                if not corrupt:
                    Path(args[-1]).write_text(json.dumps(doc))
                return subprocess.CompletedProcess(args, exit_code)

            with (patch.dict(os.environ, GITHUB_SHA="a"*40, GITHUB_STEP_SUMMARY=str(summary)),
                  patch.object(run_audit, "EXE", exe),
                  patch.object(run_audit, "revision", side_effect=["a"*40, ("b" if mismatch else "a")*40]),
                  patch.object(subprocess, "check_output", return_value="release 13.3, V13.3.33"),
                  patch.object(subprocess, "run", side_effect=execute),
                  contextlib.redirect_stdout(io.StringIO()) as console,
                  contextlib.redirect_stderr(io.StringIO())):
                code = run_audit.run(profile, dest, "13.3")
            self.assertTrue(console.getvalue().isascii())
            record = json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
            self.assertIn(record["status"], summary.read_text(encoding="utf-8"))
            self.assertEqual(record["exit_code"], exit_code)
            self.assertGreaterEqual(record["command_ms"], 0)
            if profile == "ci":
                count = len(doc["cases"])
                checked = f"{count}/{count} jobs=3" if not (exit_code or corrupt) else f"0/{count} jobs=unknown"
                self.assertIn("[CI audit] mode=default elapsed_ms=", console.getvalue())
                self.assertIn(f"exit={exit_code} verified={checked}", console.getvalue())
                if not exit_code and not corrupt:
                    self.assertIn("[L1.27 Spill Gate Controls PASS]", console.getvalue())
                    self.assertIn("[AUDIT RESULT: PASS]", console.getvalue())
                    self.assertEqual(record["ci"], {"verified": count, "jobs": 3})
            self.assertEqual(record["files"]["command.log"], run_audit.digest(dest / "command.log"))
            return code, record["status"]

    def test_evidence_survives_errors(self):
        self.assertEqual(self.simulate(), (0, "PASS"))
        self.assertEqual(self.simulate(partial=True), (0, "PARTIAL"))
        self.assertEqual(self.simulate(exit_code=7), (7, "FAIL"))
        self.assertEqual(self.simulate(corrupt=True), (1, "FAIL"))
        self.assertEqual(self.simulate(mismatch=True), (1, "FAIL"))


if __name__ == "__main__":
    unittest.main()
