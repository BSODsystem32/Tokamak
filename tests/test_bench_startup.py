import hashlib
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/bench"))

import build_time
import ci_time
import startup


class StartupTest(unittest.TestCase):
    def test_job_seconds(self):
        run = dict(id=7, head_sha="a" * 40, run_attempt=1, event="push", name="test",
                   status="completed", conclusion="success", created_at="2026-06-01T12:00:00Z")
        job = dict(id=9, run_id=7, name="ubuntu", head_sha=run["head_sha"], run_attempt=1,
                   status="completed", conclusion="success", started_at="2026-06-01T12:00:01Z",
                   completed_at="2026-06-01T12:00:10Z")
        page = dict(total_count=3, jobs=[job, dict(job, id=10)])
        other = dict(total_count=3, jobs=[dict(job, id=11, conclusion="skipped")])
        result = ci_time.summarize(run, [page, other])
        self.assertEqual(result["job_seconds"], 18)
        self.assertEqual(result["seconds_to_last_job"], 10)
        self.assertIsNone(result["jobs"][2]["seconds"])
        self.assertRaises(ValueError, ci_time.summarize, run, [page])
        for patch in (dict(id=9), dict(run_id=8), dict(run_attempt=2), dict(head_sha="b" * 40),
                      dict(status="queued"), dict(started_at="2026-06-01T12:00:12Z")):
            bad = dict(other, jobs=[dict(job, id=11)])
            bad["jobs"][0].update(patch)
            self.assertRaises(ValueError, ci_time.summarize, run, [page, bad])

    def test_edit(self):
        for name in startup.PROGRAMS:
            self.assertNotEqual(startup.model(name, "1"), startup.model(name, "2"))
        self.assertEqual(sum(len(v) for _, _, _, _, v, _ in startup.CASES), 20)

    def test_process_directories_stay_fresh(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name, group, off, cuda, _, _ in startup.CASES:
                policy = startup.policies(root, group, off, cuda)
                for key in ("TKM_CACHE_DIR", "CUDA_CACHE_PATH"):
                    Path(policy[key]).mkdir(parents=True, exist_ok=True)
                self.assertFalse((root / name).exists())
                (root / name).mkdir()

    def test_hit(self):
        sample = dict(cpu=-1, warmup=3, iterations=20, context_ms=1, parse_ms=.05, plan_ms=.1,
                      codegen_ms=.1, ignite_ms=2, ready_ms=2.4, load_ms=.6, first_ms=1.2,
                      steady_ms=20, output_l2_sq=1, dx_l2_sq=2, hits=1, misses=0,
                      compile_calls=0, load_calls=1, compile_ms=0)
        startup.validate(sample, 0, -1, 20)
        for changes in (dict(compile_ms=.1), dict(compile_calls=1), dict(load_calls=0),
                        dict(hits=0), dict(steady_ms=0), dict(ready_ms=2), dict(load_ms=2.1),
                        dict(first_ms=float("inf")), dict(misses=True), dict(compile_ms=-1)):
            self.assertRaises(ValueError, startup.validate, dict(sample, **changes), 0, -1, 20)
        miss = dict(sample, hits=0, misses=1, compile_calls=1, compile_ms=1)
        startup.validate(miss, 1, -1, 20)
        self.assertRaises(ValueError, startup.validate, miss, 0, -1, 20)

    def test_image(self):
        image = b"binary"
        header = struct.pack("<IIIIQ32s", 0x544A4954, 1, 1, 0, len(image),
                             hashlib.sha256(image).digest())
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "test.tkmjit"
            p.write_bytes(header + image)
            self.assertEqual(startup.payload(p)["sha256"], hashlib.sha256(image).hexdigest())
            for bad in (header[:-1], header + b"foobar", header + image + b"x"):
                p.write_bytes(bad)
                self.assertRaises(ValueError, startup.payload, p)

    def test_objects(self):
        old = {"build/tkm_registry.c.o": [10, 3, "0"*64],
               "build/tkm_flash_attn_fwd.cu.o": [11, 3, "1"*64]}
        record = dict(case="noop", exit_code=0, objects=old, start_ns=10, stop_ns=20)
        self.assertEqual(build_time.verify(record, old), [])
        changed = dict(old)
        changed["build/tkm_registry.c.o"] = [12, 3, "0"*64]
        self.assertEqual(build_time.verify(dict(record, case="c", objects=changed), old),
                         ["build/tkm_registry.c.o"])
        for row in (dict(record, objects=changed), dict(record, case="c"),
                    dict(record, case="cuda", objects=changed), dict(record, exit_code=1)):
            self.assertRaises(ValueError, build_time.verify, row, old)


if __name__ == "__main__":
    unittest.main()
