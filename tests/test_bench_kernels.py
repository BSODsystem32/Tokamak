import collections
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/bench"))

import attention
import kernels


class KernelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = attention.catalog()

    def test_coverage(self):
        self.assertEqual(collections.Counter(f for f, k in self.cases),
                         {"PR10": 14, "PR11a": 66, "PR12": 878, "PR19 + PR11b": 188})
        self.assertEqual(sum(c["baseline_status"] == "not_measured"
                             for c in self.cases.values()), 744)
        for case in self.cases.values():
            self.assertEqual(kernels.command(case).count("\n"), 1)
            self.assertIn("flow:\n", case["dsl"])
        self.assertEqual(kernels.sequence(6), ["AB", "BA"] * 3)

    def test_program(self):
        key = "D64T1024W64F"
        plain = self.cases["PR11a", key]
        score = self.cases["PR19 + PR11b", key]
        self.assertNotIn("score=", plain["dsl"])
        self.assertIn("score=IdentityScore", score["dsl"])
        self.assertIn("window=64", score["dsl"])
        cross = [v for v in self.cases.values() if v["route"] == "cross"]
        self.assertEqual(len(cross), 423)
        self.assertTrue(all(c["context"] and "ctx_dim=96" in c["dsl"] for c in cross))
        self.assertRaises(ValueError, attention.attention, dict(score, workload=key + "x"))

    def test_graph(self):
        c = self.cases["PR10", "graph4_D64T64W0F"]
        sample = dict(kind="tick", iterations=c["iterations"], calls=4, clock="event",
                      warmup=c["warmup"], interval_us=[4 * c["iterations"]] * 9)
        self.assertEqual(kernels.microseconds(sample, c), 1)
        for corrupt in (dict(calls=1), dict(iterations=True), dict(clock="wall"),
                        dict(interval_us=[float("nan")] * 9), dict(interval_us=[0] * 9),
                        dict(interval_us=[1] * 8)):
            self.assertRaises(ValueError, kernels.microseconds, dict(sample, **corrupt), c)

    def test_submit(self):
        c = self.cases["PR10", "D64T64W0"]
        sample = dict(kind="tick", iterations=1, calls=1, clock="submit", warmup=6,
                      interval_us=[1] * 19, completed_us=[3] * 19)
        self.assertEqual(kernels.microseconds(sample, c), 1)
        sample["completed_us"][1] = 0.5
        self.assertRaises(ValueError, kernels.microseconds, sample, c)

    def test_controls(self):
        c = self.cases["PR10", "graph4_D64T64W0F"]
        r = dict(kind="ready", route="static", bf16=0, elements=4096, hits=1,
                 misses=0, nodes=8, window=0, causal=0,
                 input_l2_sq=10, dy_l2_sq=10, output_l2_sq=4, dx_l2_sq=3)
        kernels.controls(c, r, r, "ready")
        for corrupt in (dict(nodes=6), dict(dx_l2_sq=3.2), dict(input_l2_sq=0),
                        dict(route="score"), dict(window=17), dict(bf16=1)):
            self.assertRaises(ValueError, kernels.controls, c, r, dict(r, **corrupt), "ready")


if __name__ == "__main__":
    unittest.main()
