import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "bench"))
import protocol
import report


class ReportTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.exe = self.folder / "tool with spaces"
        self.exe.write_bytes(b"fixture")
        self.doctor_exit = self.bench_exit = 0
        self.meta = dict(ok=True, version="1.0", gpu_count=1, gpu_name="GPU | test",
                         sm_major=8, sm_minor=6, sm_count=30, vram_total_mb=6144,
                         nvrtc_version="13.3", cuda_driver_version=13030,
                         cuda_runtime_version=13030, cache_enabled=True, error="")
        self.rows = [dict(id=name, batch=batch, steps=n, warmup=1, mode="train",
                          optimizer="SGD", elapsed_ms=n, ms_per_step=1,
                          samples_per_second=1000 * batch, groups=2, arena_bytes=1048576,
                          init_ms=1, save_ms=0, release_ms=1)
                     for name, (batch, n) in protocol.SUITE.items()]
        self.calls = []

    def fake(self, argv, **opts):
        self.calls.append(argv[1])
        self.assertEqual(Path(argv[0]), self.exe.resolve())
        self.assertNotEqual(opts["env"]["TKM_CACHE_DIR"], "parent")
        if argv[1] == "doctor":
            opts["stdout"].write(json.dumps(self.meta).encode())
            return subprocess.CompletedProcess(argv, self.doctor_exit)
        self.assertEqual(argv[1:3], ["bench", "--timing-json"])
        protocol.write(argv[3], dict(schema="tokamak.timing.v1", cases=self.rows))
        return subprocess.CompletedProcess(argv, self.bench_exit)

    def generate(self):
        dest = self.folder / "private"
        dest.mkdir()
        with patch.object(report.platform, "system", return_value="example"), \
                patch.object(report.platform, "release", return_value="1.0"), \
                patch.object(report.platform, "machine", return_value="test"), \
                patch.object(report.subprocess, "run", self.fake):
            return report.collect(str(self.exe), dest)

    def test_success(self):
        with patch.dict(os.environ, {"TKM_CACHE_DIR": "parent", "CUDA_CACHE_DISABLE": "0"}):
            before = dict(os.environ)
            text = self.generate()
            self.assertEqual(before, dict(os.environ))
        self.assertEqual(self.calls, ["doctor", "bench"])
        self.assertIn("CUDA_CACHE_DISABLE=0", text)
        self.assertIn("GPU \\| test", text)
        self.assertIn(protocol.digest(self.exe), text)
        self.assertNotIn(str(self.folder), text)
        for name in protocol.SUITE:
            self.assertEqual(text.count(f"| {name} |"), 1)

    def test_missing_explicit_executable(self):
        with patch.object(report.shutil, "which", return_value=str(self.exe)) as fallback:
            with self.assertRaises(ValueError):
                report.resolve_binary(str(self.folder / "bogus"))
            fallback.assert_not_called()

    def test_doctor_error_is_terminal(self):
        self.doctor_exit = 1
        with self.assertRaises(ValueError):
            self.generate()
        self.assertEqual(self.calls, ["doctor"])

    def test_headless(self):
        self.meta["gpu_count"] = 0
        with self.assertRaises(ValueError):
            self.generate()
        self.assertEqual(self.calls, ["doctor"])

    def test_bench_failure(self):
        self.bench_exit = 3
        with self.assertRaises(ValueError):
            self.generate()

    def test_bad_case_set(self):
        for rows in [self.rows[:-1], self.rows[1:] + self.rows[1:2]]:
            with self.assertRaises(ValueError):
                protocol.timings(dict(schema="tokamak.timing.v1", cases=rows), protocol.suite())

    def test_bad_numbers(self):
        for value in [0, -1, 1.5, float("inf"), float("nan"), True]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.rows[0]["ms_per_step"] = value
                protocol.timings(dict(schema="tokamak.timing.v1", cases=self.rows), protocol.suite())


if __name__ == "__main__":
    unittest.main()
