import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "bench"))
import pairs
import preflight
from protocol import digest, parse, read, write


class PairsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.tool = self.root / "stub"
        self.tool.write_bytes(b"stub binary")
        self.opts = types.SimpleNamespace(out=self.root / "run", model=self.tool,
                                          batch=2, steps=2, mode="train", a=self.tool,
                                          b=self.tool, timeout=2, pairs=2, cache="isolated",
                                          scratch_bytes=1, resume_from=None)
        identify = patch.object(pairs, "identify", return_value=dict(
            sha="a" * 40, sha256=digest(self.tool), device={"name": "fixture"}, path=str(self.tool)))
        identify.start()
        self.addCleanup(identify.stop)
        self.calls = []
        self.fail_at = 0
        self.ab_ms = [2, 1, 3, 2]
        self.mode = "normal"

    def run_fake(self, argv, *, stdout, stderr, cwd, env, timeout, check):
        self.calls.append((cwd.name, env["TKM_CACHE_DIR"], env["CUDA_CACHE_PATH"]))
        index = len(self.calls)
        if index == self.fail_at:
            if self.mode == "timeout":
                raise subprocess.TimeoutExpired(argv, timeout)
            return types.SimpleNamespace(returncode=23)
        ms = self.ab_ms[(index - 1) % 4]
        opt = "AdamW" if self.mode == "drift" and index > 2 else "SGD"
        entry = dict(id="run", mode="train", optimizer=opt, steps=2, batch=2, warmup=0,
                     groups=1, arena_bytes=4096, init_ms=0, save_ms=0, release_ms=0,
                     elapsed_ms=ms * 2, ms_per_step=ms, samples_per_second=2000 / ms)
        write(cwd / "timing.json", dict(schema="tokamak.timing.v1", cases=[entry]))
        return types.SimpleNamespace(returncode=0)

    def collect(self):
        with patch.object(pairs.platform, "platform", return_value="fixture"), \
                patch.object(subprocess, "run", self.run_fake):
            pairs.collect(self.opts)

    def test_order_effect_and_replay(self):
        self.collect()
        self.assertEqual([v[0] for v in self.calls], list("ABBA"))
        self.assertEqual(len({v[1] for v in self.calls}), 4)
        self.assertEqual(len({v[2] for v in self.calls}), 4)
        self.assertEqual(pairs.observations(self.opts.out)["run"], [(2, 1), (2, 3)])
        with contextlib.redirect_stdout(io.StringIO()) as out:
            pairs.summarize(self.opts.out)
        self.assertIn("AB -50.000% BA +50.000%", out.getvalue())
        with self.assertRaises(FileExistsError):
            self.collect()

    def test_windows_coarse_clock(self):
        # GetTickCount64 may not tick during a short-lived child on Python 3.11.
        with patch.object(pairs.time, "monotonic_ns", return_value=100):
            self.collect()
            self.assertIn("run", pairs.observations(self.opts.out))

    def test_aa(self):
        self.ab_ms = [9] * 4
        self.collect()
        self.assertEqual(pairs.observations(self.opts.out)["run"], [(9, 9)] * 2)

    def test_optimizer_drift(self):
        self.mode = "drift"
        self.collect()
        with self.assertRaisesRegex(ValueError, "optimizer changed"):
            pairs.observations(self.opts.out)

    def test_corruption(self):
        self.collect()
        for filename in ["plan.json", "pair-000/A/stdout.log",
                         "pair-001/B/timing.json", "pair-000/complete.json"]:
            with self.subTest(file=filename):
                path = self.opts.out / filename
                data = path.read_bytes()
                path.write_bytes(data + b"\n")
                with self.assertRaises(ValueError):
                    pairs.observations(self.opts.out)
                path.write_bytes(data)

    def test_interruption_and_resume(self):
        self.fail_at = 4
        with self.assertRaises(ValueError):
            self.collect()
        self.assertEqual(read(self.opts.out / "pair-001/B/process.json")["exit_code"], 0)
        self.assertEqual(read(self.opts.out / "pair-001/A/process.json")["exit_code"], 23)
        old = self.opts.out
        self.opts.resume_from = old
        self.opts.out = self.root / "new"
        self.collect()
        self.assertEqual(len(self.calls), 6)
        self.assertEqual(len(pairs.observations(self.opts.out)["run"]), 2)
        with self.assertRaises(ValueError):
            pairs.observations(old)
        self.opts.out = self.root / "other"
        self.opts.cache = "disabled"
        with self.assertRaisesRegex(ValueError, "different plan"):
            self.collect()

    def test_timeout_and_empty_selection(self):
        self.fail_at = 1
        self.mode = "timeout"
        with self.assertRaises(subprocess.TimeoutExpired):
            self.collect()
        self.assertIsNone(read(self.opts.out / "pair-000/A/process.json")["exit_code"])
        self.opts.out = self.root / "empty"
        self.opts.pairs = 0
        with self.assertRaises(ValueError):
            self.collect()
        self.assertEqual(len(self.calls), 1)

    def test_cache_namespace(self):
        self.collect()
        folder = self.opts.out / "pair-000"
        path = folder / "A" / "process.json"
        data = read(path)
        data["cache"]["TKM_CACHE_DIR"] = str(folder / "cache-B" / "TKM_CACHE_DIR")
        path.write_text(json.dumps(data), encoding="utf-8")
        marker = folder / "complete.json"
        record = read(marker)
        record["files"]["A"]["process.json"] = digest(path)
        marker.write_text(json.dumps(record), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "cache namespace"):
            pairs.check_pair(folder, read(self.opts.out / "plan.json"), 0,
                             digest(self.opts.out / "plan.json"))

    def test_duplicate_or_nonfinite(self):
        for text in ('{"a":1,"a":2}', '{"x":1e9999}', '[NaN]', '[-Infinity]'):
            with self.assertRaises(ValueError):
                parse(text)

    def test_blocked_asset_does_not_hide_next_case(self):
        entry = {"revision": "a" * 40,
                 "files": {"stub": {"bytes": 11, "sha256": digest(self.tool)}}}
        checks = [preflight.inspect(self.root, entry, free, 10, allowed)
                  for free, allowed in [(12, False), (11, True), (12, True)]]
        self.assertEqual([r["status"] for r in checks], ["blocked", "blocked", "ready"])
        self.tool.write_bytes(b"x" * 11)
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            preflight.inspect(self.root, entry, 12, 10)


if __name__ == "__main__":
    unittest.main()
