from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/bench"))

import kernels
import operators


class OperatorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = operators.operators()

    def test_matrix(self):
        self.assertEqual(len(kernels.catalog()), 2589)
        for family, count, missing in [("PR13", 157, 77), ("PR15", 102, 6),
                                        ("PR16", 582, 401), ("PR17", 106, 0), ("PR18", 496, 492)]:
            cases = [r for (k, _), r in self.cases.items() if k == family]
            self.assertEqual(len(cases), count)
            self.assertEqual(sum(r["baseline_status"] == "not_measured" for r in cases), missing)
            self.assertTrue(all(kernels.command(c) for c in cases))
        self.assertEqual(sum(r["baseline_status"] == "over"
                             for r in self.cases.values()), 1)

    def test_hooks(self):
        routes = {c["route"] for c in self.cases.values()}
        self.assertEqual(routes, {"sample", "tp", "paged", "qknorm", "state", "wy", "decay"})
        for c in self.cases.values():
            if c["route"] == "state":
                self.assertIn("state_update=SameState", c["dsl"])
            if c["route"] == "wy":
                self.assertIn("decay=SameDecay", c["dsl"])

    def test_first(self):
        c = self.cases["PR13", "freshsumF2x128"]
        n = c["iterations"]
        t = dict(kind="tick", clock="first", calls=1, warmup=0, iterations=n, interval_us=[4]*n)
        self.assertEqual(kernels.microseconds(t, c), 4)
        self.assertRaises(ValueError, kernels.microseconds, dict(t, clock="wall"), c)
        self.assertEqual(self.cases["PR13", "sumF2x128Alias"]["alias"], 1)

    def test_paged(self):
        c = self.cases["PR15", "M16decode4096B1"]
        self.assertEqual(c["steps"], 5 + 5*c["iterations"])
        self.assertRaises(ValueError, operators.paged, dict(c, workload="M1decode4096B8"))
        self.assertRaises(ValueError, operators.paged, dict(c, workload="decode16B1"))

    def test_sampler(self):
        c = self.cases["PR17", "s0_1023_32_10"]
        self.assertEqual((c["vocab"], c["top_k"], c["top_p_tenths"]), (1023, 32, 10))
        r = dict(kind="end", checked=True, route="sample", token=7)
        self.assertRaises(ValueError, kernels.controls, c, r, dict(r, token=4), "end")
        self.assertRaises(ValueError, kernels.controls, c, r, dict(r, checked=False), "end")


if __name__ == "__main__":
    unittest.main()
