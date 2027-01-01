"""Offline timing tests. Set TKM_TEST_BENCH_GPU=1 to also exercise the CLI."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / ("tkm.exe" if os.name == "nt" else "tkm")


class TimingBoundary(unittest.TestCase):
    def test_timer(self):
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if not cc:
            self.skipTest("requires a C11 compiler")
        with tempfile.TemporaryDirectory() as folder:
            exe = Path(folder) / ("timer.exe" if os.name == "nt" else "timer")
            subprocess.run([cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-o", exe,
                            ROOT / "tests" / "bench_measure_test.c"], check=True)
            subprocess.run([exe], capture_output=True, check=True)


@unittest.skipUnless(os.getenv("TKM_TEST_BENCH_GPU") == "1", "opt-in GPU")
class Hardware(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.train = self.root / "train.tkm"
        self.infer = self.root / "infer.tkm"
        graph = "input: 1x1x8\nflow:\n  head: FC(8) -> SiLU -> FC(4)"
        self.train.write_text(graph + " -> SoftmaxCE\n", encoding="ascii")
        self.infer.write_text(graph + "\n", encoding="ascii")

    def check_cli(self, *args, fail=False, env=None):
        result = self.root / "timing.json"
        self.assertFalse(result.exists())
        run = subprocess.run([CLI, *args, "--timing-json", result], cwd=self.root,
                             env=env, capture_output=True, timeout=300)
        self.assertEqual(run.returncode != 0, fail, (run.stdout[-600:], run.stderr[-600:]))
        if fail:
            self.assertFalse(result.exists())
            self.assertNotIn(b"[Done]", run.stdout)
            return
        data = json.loads(result.read_text(encoding="utf-8"))
        result.unlink()
        self.assertEqual(data["schema"], "tokamak.timing.v1")
        for row in data["cases"]:
            self.assertGreater(row["elapsed_ms"], 0)
            self.assertAlmostEqual(row["elapsed_ms"] / row["steps"], row["ms_per_step"])
            self.assertAlmostEqual(row["batch"] * row["steps"] * 1000 / row["elapsed_ms"],
                                   row["samples_per_second"])
        return data["cases"]

    def test_suite_and_alias(self):
        for command in ["bench", "bench-all"]:
            rows = self.check_cli(command)
            self.assertEqual([row["id"] for row in rows],
                             ["resnet", "convnext", "siren", "exotic-llama"])
            self.assertEqual([r["steps"] for r in rows], [200, 200, 300, 100])
            self.assertTrue(all(row["warmup"] == 1 for row in rows))

    def test_run(self):
        weights = self.root / "weights.bin"
        for n, model, args in [(1, self.train, ["--save", weights]),
                               (3, self.train, ["--load", weights]),
                               (2, self.infer, [])]:
            row, = self.check_cli("run", model, "--steps", str(n), "--batch", "2", *args)
            self.assertEqual((row["warmup"], row["steps"], row["batch"]), (0, n, 2))
            self.assertEqual(row["mode"], "train" if model == self.train else "infer")
            self.assertEqual(row["save_ms"] > 0, "--save" in args)

    def test_failures(self):
        self.check_cli("bench", fail=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"))
        for flag, value in [("--steps", "1oops"), ("--batch", "0"), ("--lr", "nan"),
                            ("--load", "unknown"), ("--load-st", "unknown"),
                            ("--save", self.root), ("--save-st", self.root)]:
            self.check_cli("run", self.train, flag, value, fail=True)


if __name__ == "__main__":
    unittest.main()
