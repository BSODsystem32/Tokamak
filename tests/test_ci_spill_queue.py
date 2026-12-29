"""Unit tests for the Linux spill queue, also runnable without CUDA or Linux."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ci"))
import spill_queue as queue


class QueueTests(unittest.TestCase):
    def test_resource_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            self.assertEqual(queue.capacity(path, path), (1, 0))
            (path / "meminfo").write_text("MemAvailable: 8388608 kB\n")
            (path / "cpu.max").write_text("250000 100000")
            (path / "memory.max").write_text(str(3 * 1024**3))
            (path / "memory.current").write_text(str(1024**3))
            with patch.object(queue.os, "sched_getaffinity", return_value=range(8), create=True):
                self.assertEqual(queue.capacity(path, path), (2, 2 * 1024**3))
                (path / "cpu.max").write_text("max 100000")
                (path / "memory.max").write_text("max")
                self.assertEqual(queue.capacity(path, path), (8, 8 * 1024**3))
                (path / "memory.max").write_text("unreadable")
                self.assertEqual(queue.capacity(path, path), (1, 0))

    def test_serial_fallback_before_launch(self):
        for limit in ((3, 8 * 1024**3), (4, 1024**3)):
            with self.subTest(limit=limit), tempfile.TemporaryDirectory() as tmp, \
                    patch.object(queue, "capacity", return_value=limit), \
                    patch.object(queue, "schedule") as launch:
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    args = [tmp, "2", "1", "a.cu", "nvcc", "--threads", "2"]
                    self.assertEqual(queue.main(args, lambda: False), 0)
                self.assertIn("serial fallback", out.getvalue())
                self.assertTrue((Path(tmp) / "serial").is_file())
                launch.assert_not_called()

    def test_slow_first_and_one_failure(self):
        live = set()
        start = []
        out = set()

        class Child:
            def __init__(self, cmd, **options):
                self.index = len(start) + 1
                start.append(set(live))
                live.add(self.index)
                out.add(cmd[-1])

            def poll(self):
                if self.index == 1 and len(start) < 3:
                    return None
                live.remove(self.index)
                return 23 if self.index == 2 else 0

        with tempfile.TemporaryDirectory() as tmp, patch.object(queue.subprocess, "Popen", Child):
            path = Path(tmp)
            code = queue.schedule(path, ["a/x.cu", "b/x.cu", "a/x.cu"], ["nvcc"], 2, lambda: False)
            self.assertNotEqual(code, 0)
            self.assertEqual(start, [set(), {1}, {1}])
            self.assertFalse(live)
            self.assertEqual(len(out), 3)
            self.assertEqual([(path / str(i) / "status").read_text().strip() for i in (1, 2, 3)],
                             ["0", "23", "0"])

    def test_interruption_reaps_started_workers(self):
        children = []

        class Child:
            def __init__(self, cmd, **options):
                self.pid = 100 + len(children)
                self.waited = False
                children.append(self)

            def wait(self):
                self.waited = True

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(queue.subprocess, "Popen", Child), \
                patch.object(queue.os, "killpg", create=True) as terminate, \
                patch.object(queue.signal, "SIGKILL", 9, create=True):
            rc = queue.schedule(Path(tmp), ["a", "b", "c"], ["nvcc"], 2, lambda: len(children) == 2)
            self.assertNotEqual(rc, 0)
            self.assertEqual([c.args for c in terminate.call_args_list], [(100, 9), (101, 9)])
            self.assertTrue(all(c.waited for c in children))


if __name__ == "__main__":
    unittest.main()
