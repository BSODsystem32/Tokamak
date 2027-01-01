import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "bench"))
import paged
import service


class PagedTests(unittest.TestCase):
    def test_tokens_and_prefix(self):
        spec = dict(batch=8, history=32, cap=256, steps=64, pages=256, prefix=1, int8=1, sample=1)
        row = dict(**spec, warmup=4, cached=112, used=60, free=196, ms=6, tokens=512,
                   sm=86, norm=9, greedy_checked=544, boundary_checked=True)
        paged.check(row, spec)
        for bad in (dict(cached=0), dict(greedy_checked=512), dict(used=57), dict(tokens=544),
                    dict(ms=float("inf")), dict(boundary_checked=False)):
            with self.assertRaises(ValueError):
                paged.check({**row, **bad}, spec)

    def test_nearest_rank(self):
        self.assertIsNone(service.quantile([1]*19, .95))
        self.assertIsNone(service.quantile([2]*99, .99))
        self.assertEqual(service.quantile(range(1, 21), .95), 19)
        self.assertEqual(service.quantile(range(1, 101), .99), 99)

    def test_incomplete_metrics(self):
        with self.assertRaises(ValueError):
            service.metrics("tokamak_queue_depth 0\n")
        with self.assertRaises(ValueError):
            service.metrics("tokamak_queue_depth 0\ntokamak_queue_depth 1")

    def setUp(self):
        self.plan = dict(pages=256, batch=1, context=512, jobs=[dict(index=0, limit=8)])
        req = dict(index=0, status=200, cancel=False, start_ns=40, body_ns=60, end_ns=85, total=20,
                   prompt=12, generated=8, id="measured", finish="length", cached=0)
        base = dict.fromkeys(service.COUNTERS + service.GAUGES, 0)
        base.update(kv_blocks_total=256, requests_total=2, requests_completed_total=1,
                    requests_cancelled_total=1)
        self.result = dict(rows=[req], before=base, start_ns=10, end_ns=90,
                           after=dict(base, requests_total=3, requests_completed_total=2,
                                      prompt_tokens_total=12, completion_tokens_total=8),
                           warmup=dict(req, id="warmup"), cancel=dict(req, id="cancel", cancel=True),
                           shutdown=dict(req, id="shutdown"))
        self.traces = [dict(id=name, sample_failed=0, batch=1, mode=int(name == "cancel"),
                            prompt=12, generated=8, cached=0, queue_ms=0, ttft_ms=3, elapsed_ms=9)
                       for name in ("warmup", "cancel", "measured", "shutdown")]

    def test_first_visible_frame(self):
        import io
        import json

        def frame(delta, finish=None, rid="x"):
            choice = dict(index=0, delta=delta, finish_reason=finish)
            return b"data: " + json.dumps(dict(id=rid, choices=[choice])).encode() + b"\n\n"
        start = frame(dict(role="assistant", content=""))
        text = frame(dict(content="hello"))
        end = frame({}, "stop")
        done = b"data: [DONE]\n\n"
        row = service.read_stream(io.BytesIO(start + text + end + done))
        self.assertEqual(row["chunks"], 1)
        self.assertEqual(row["first_ns"], row["last_ns"])
        for raw in (start + text, start + text + done, start + end + done,
                    start + frame(dict(content="text"), rid="b") + end + done,
                    start + text + end + text + done):
            with self.assertRaises(ValueError):
                service.read_stream(io.BytesIO(raw))

    def test_streamed_counters(self):
        plan = dict(self.plan, stream=True, jobs=[dict(self.plan["jobs"][0], stream=True)])
        r = self.result["rows"][0]
        for name in ("generated", "prompt", "cached", "total"):
            del r[name]
        r.update(first_ns=46, last_ns=50, chunks=2)
        summary = service.summarize(plan, self.result, self.traces)
        self.assertEqual(summary["client_first_content_ms"]["p50"], 6e-6)
        self.assertEqual(summary["client_last_content_ms"]["p50"], 1e-5)
        r.update(first_ns=53)
        self.assertRaises(ValueError, service.summarize, plan, self.result, self.traces)

    def test_server_counters_and_cancellation(self):
        result = service.summarize(self.plan, self.result, self.traces)
        self.assertEqual(result["completed"], 1)
        self.assertIsNone(result["client_ms"]["p95"])
        for key, val in (("completion_tokens_total", 7), ("requests_cancelled_total", 2),
                         ("active_decode_slots", 1), ("requests_503_total", 1)):
            data = copy.deepcopy(self.result)
            data["after"][key] = val
            with self.assertRaises(ValueError):
                service.summarize(self.plan, data, self.traces)
        for i, patch in [(1, dict(mode=0)), (2, dict(sample_failed=1)), (2, dict(id="shutdown")),
                         (2, dict(queue_ms=8)), (2, dict(generated=7))]:
            traces = copy.deepcopy(self.traces)
            traces[i].update(patch)
            with self.assertRaises(ValueError):
                service.summarize(self.plan, self.result, traces)
        self.plan["jobs"][0]["limit"] = 9
        with self.assertRaises(ValueError):
            service.summarize(self.plan, self.result, self.traces)


if __name__ == "__main__":
    unittest.main()
