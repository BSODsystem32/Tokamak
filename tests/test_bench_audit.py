"""Fail closed on old logs, unsupported devices and incomplete event timings."""

import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "bench"))
import audit


class AuditTest(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(case=case, input=kind, warmup=w, iterations=n, shape=name, version=1,
                          event_ms=[1] * width, max_error=0, verified=True)
                     for name, (case, kind, w, n, width, _) in audit.EXPECTED.items()]

    def log(self):
        return ("Mode=Full Hardware GPU\n"
                + "".join("TKM_BENCH " + json.dumps(r) + "\n" for r in self.rows)
                + ">>> [AUDIT RESULT: PASS] 0 failures across 3 case(s) in 1.10s! <<<\n")

    def test_exact_cases(self):
        rows = list(audit.check(self.log(), 0).values())
        self.assertEqual([r["case"] for r in rows], ["L1.23"] + ["L1.23b"] * 5 + ["L1.23c"] * 3)

    def test_coverage_and_exit(self):
        output = self.log()
        for log, code in ((output, 1), (output, None), (output.replace("GPU", "CPU"), 0),
                          (output.replace("PASS", "FAIL"), 0), ("[SKIP] sm_70\n" + output, 0),
                          (output + output, 0), (output.replace("3 case", "2 case"), 0)):
            with self.assertRaises(ValueError):
                audit.check(log, code)
        self.rows.append(self.rows[-1])
        with self.assertRaises(ValueError):
            audit.check(self.log(), 0)
        self.rows = self.rows[:-2]
        with self.assertRaises(ValueError):
            audit.check(self.log(), 0)

    def test_bad_measurements(self):
        saved = self.rows[0]
        for key, v in (("iterations", True), ("iterations", 0), ("input", "zero"),
                       ("event_ms", [float("nan")]), ("event_ms", [0]), ("event_ms", []),
                       ("event_ms", [float("inf")]), ("verified", False), ("max_error", 0.1)):
            self.rows[0] = dict(saved, **{key: v})
            with self.subTest(key=key, value=v), self.assertRaises(ValueError):
                audit.check(self.log(), 0)


if __name__ == "__main__":
    unittest.main()
