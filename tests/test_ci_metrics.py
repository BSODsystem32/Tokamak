"""Exercise hosted CI helpers without downloading or installing CUDA."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

CI = Path(__file__).resolve().parents[1] / "scripts" / "ci"
sys.path.insert(0, str(CI))
import cuda_toolkit
import metrics


class PhaseTests(unittest.TestCase):
    @patch("metrics.platform.system", return_value="Linux")
    def test_cpu_description(self, system):
        with tempfile.TemporaryDirectory() as tmp:
            info = Path(tmp) / "cpuinfo"
            info.write_text("processor : 0\nmodel name :  Example  CPU  \nserial : private\n",
                            encoding="utf-8")
            self.assertEqual(metrics.cpu_description(info), "Example CPU")
            with patch("metrics.platform.processor", return_value=""):
                self.assertEqual(metrics.cpu_description(info.with_name("missing")), "unavailable")
            system.return_value = "Windows"
            with patch("metrics.platform.processor", return_value="Family  6"):
                self.assertEqual(metrics.cpu_description(info), "Family 6")

    def test_partial_job_and_cache_outcomes(self):
        events = [("Build", 1000000000), ("Audit", 3500000000)]
        for hit, expected in (("true", "exact hit"), ("false", "no exact hit"), ("", "no exact hit")):
            report = metrics.summary(events, 4000000000, "failure", hit, "13.3.33")
            self.assertIn(f"CUDA cache: {expected}.", report)
            self.assertIn("failure", report)
            self.assertIn("nvcc 13.3.33", report)
            self.assertIn("| Build | 2.50 |", report)
            self.assertIn("| Audit | 0.50 |", report)
        self.assertIn("no exact hit (repaired)",
                      metrics.summary(events, 4000000000, "success", "false", "12.6", "repaired"))
        with self.assertRaises(ValueError):
            metrics.summary(events, 1, "success", "true", "13.3.33")

    def test_commands_share_only_this_job_and_append_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "summary.md"
            output.write_text("Previous result\n", encoding="utf-8")
            env = dict(os.environ, RUNNER_TEMP=tmp, GITHUB_STEP_SUMMARY=str(output),
                       CUDA_HOME=tmp, CI_CUDA_CACHE_HIT="true", CI_JOB_STATUS="success")
            for args in (("begin", "Stale"), ("begin", "Restore"), ("phase", "Build"), ("report",)):
                subprocess.run([sys.executable, "-B", str(CI / "metrics.py"), *args],
                               env=env, stdout=subprocess.PIPE, check=True)
            report = output.read_text(encoding="utf-8")
            self.assertTrue(report.startswith("Previous result\n"))
            self.assertNotIn("Stale", report)
            self.assertIn("| Restore |", report)
            self.assertIn("| Build |", report)
            self.assertIn("nvcc unavailable", report)


class ToolkitTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.add_files(cuda_toolkit.HEADERS)

    def add_files(self, names):
        for name in names:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

    def full(self):
        self.add_files((*cuda_toolkit.FULL, "lib64/libnvrtc-builtins.so.12.6"))
        stub = self.root / "lib64/stubs/libcuda.so"
        alias = self.root / "lib64/stubs/libcuda.so.1"
        alias.unlink()
        os.link(stub, alias)

    @patch("cuda_toolkit.subprocess.check_output", return_value="release 12.6, V12.6.85")
    def test_codeql_installation_is_not_a_build_toolkit(self, compiler):
        cuda_toolkit.verify(self.root, "12.6", "headers")
        with self.assertRaisesRegex(ValueError, "nvrtc.h.*libcublas.so"):
            cuda_toolkit.verify(self.root, "12.6", "full")
        compiler.assert_called_once()

    @patch("cuda_toolkit.subprocess.check_output", return_value="release 12.6, V12.6.85")
    def test_full_toolkit_and_mismatched_version(self, compiler):
        self.full()
        cuda_toolkit.verify(self.root, "12.6", "full")
        with self.assertRaisesRegex(ValueError, "13.3"):
            cuda_toolkit.verify(self.root, "13.3", "full")
        compiler.return_value = "unexpected banner"
        with self.assertRaises(ValueError):
            cuda_toolkit.verify(self.root, "12.6", "full")

    def test_broken_stub_and_missing_files(self):
        self.add_files(cuda_toolkit.FULL)
        with self.assertRaisesRegex(ValueError, "libnvrtc-builtins"):
            cuda_toolkit.verify(self.root, "12.6", "full")
        self.add_files(["lib64/libnvrtc-builtins.so.12.6"])
        with self.assertRaisesRegex(ValueError, "driver stub"):
            cuda_toolkit.verify(self.root, "12.6", "full")
        self.full()
        for name in ("lib64/libnvrtc.so", "lib64/libcublasLt.so", "bin/ptxas"):
            with self.subTest(name=name):
                (self.root / name).unlink()
                with self.assertRaisesRegex(ValueError, "missing CUDA files"):
                    cuda_toolkit.verify(self.root, "12.6", "full")
                self.add_files([name])


if __name__ == "__main__":
    unittest.main()
