"""Guard trust boundaries, incomplete samples, retries and inert baselines."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "scripts/bench"))
import hardware
from protocol import read


class ReleaseTest(unittest.TestCase):
    def test_trusted_workflow(self):
        wf = (BASE / ".github/workflows/benchmark.yml").read_text(encoding="utf8")
        self.assertNotIn("pull_request", wf)
        self.assertIn("github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/main'", wf)
        self.assertIn("github.repository == 'BSODsystem32/Tokamak'", wf)
        self.assertIn("persist-credentials: false", wf)
        self.assertIn("contents: read", wf)
        self.assertIn("ref: $" + "{{ github.sha }}", wf)
        self.assertIn("github.run_attempt", wf)
        self.assertNotIn("secrets.", wf)
        self.assertNotIn("overwrite:", wf)
        self.assertIn("sample.json", wf)
        self.assertNotIn("*.log", wf)

    def test_failed_sample_and_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / "tkm_audit"
            tool = root / "tkm"
            for p in (tool, exe):
                p.write_text("fixture", encoding="utf8")
            saved = root / "first"
            with patch.object(hardware, "identify", side_effect=ValueError("not ready")):
                self.assertRaises(ValueError, hardware.collect, saved, tool, exe)
                data = read(saved / "sample.json")
                self.assertEqual((data["measurement"], data["validation"]), ("incomplete", "unverified"))
                self.assertEqual(data["comparison"], "not evaluated")
                self.assertRaises(FileExistsError, hardware.collect, saved, tool, exe)
                self.assertRaises(ValueError, hardware.collect, root / "retry", tool, exe)
                self.assertEqual(data, read(saved / "sample.json"))

    def test_only_public_fields(self):
        values = {k: dict(shape=k, version=1, case=cid, input=kind, warmup=w, iterations=n,
                          event_ms=[1] * width, verified=True, max_error=0, private="redact")
                  for k, (cid, kind, w, n, width, _) in hardware.audit.EXPECTED.items()}
        with patch.object(hardware.audit, "replay", return_value=values), \
             patch.object(hardware, "digest", return_value="0" * 64), \
             patch.object(hardware, "read", return_value={"sha256": "a" * 64}):
            result = hardware.sample(Path(), "b" * 40, "a" * 64, {})
            self.assertEqual(len(result["records"]), 9)
            self.assertNotIn("redact", str(result))
            self.assertEqual(result["comparison"], "not evaluated")
            self.assertRaises(ValueError, hardware.sample, Path(), "b" * 40, "d" * 64, {})

    def test_ordinary_ci_and_release(self):
        checks = (BASE / ".github/workflows/ci.yml").read_text(encoding="utf8")
        self.assertGreaterEqual(checks.count("test_bench*.py"), 2)
        self.assertGreaterEqual(checks.count("scripts/bench/publish.py"), 2)
        self.assertIn("github.ref == 'refs/heads/main'", checks)
        publish = (BASE / ".github/workflows/release.yml").read_text(encoding="utf8")
        self.assertIn("docs/BENCHMARKS.md", publish)
        self.assertIn("Third-Party Binary Notice", publish)


if __name__ == "__main__":
    unittest.main()
