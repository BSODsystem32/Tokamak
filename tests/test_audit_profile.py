# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
"""Run with python tests/test_audit_profile.py."""
import unittest

from audit_profile import GPU, HOST, MATH, inventory


def fixture(cases, hardware=False):
    name = "Full Hardware GPU" if hardware else "Headless CI (Compiler+NVRTC+FP64)"
    yield f"(Mode={name} | NVRTC=Strict IEEE-754 | Jobs=3)\n".encode()
    for case in sorted(cases):
        yield f"  [PASS] (   2.0 ms) {case}      example\n".encode()
    yield f">>> [AUDIT RESULT: PASS] 0 failures across {len(cases)} case(s) in 1.23s! <<<\n".encode()


class Profile(unittest.TestCase):
    def test_totals(self):
        result = inventory(fixture(HOST | MATH))
        self.assertEqual(result["layer_ms"], {"L1": 2 * len(HOST), "L2": 2 * len(MATH)})
        self.assertEqual(result["jobs"], 3)
        self.assertEqual(result["passed"], len(HOST | MATH))
        self.assertEqual(inventory(fixture(GPU, True), gpu=True, layer1=True)["registered"], len(GPU))

    def test_coverage_states(self):
        rows = list(fixture(GPU, True))
        rows[1] = rows[1].replace(b"PASS", b"PARTIAL")
        rows[2] = rows[2].replace(b"PASS", b"SKIP")
        rows[-1] = rows[-1].replace(f"{len(GPU)} case".encode(), f"{len(GPU) - 1} case".encode())
        result = inventory(rows, gpu=True, layer1=True)
        self.assertEqual((result["partial"], result["skipped"], result["passed"]), (1, 1, len(GPU) - 2))

    def test_architecture_coverage(self):
        for cases, hardware, required in ((HOST, False, "L1.40h"), (GPU, True, "L1.40")):
            with self.subTest(required=required):
                self.assertIn(required, cases)
                with self.assertRaises(ValueError):
                    inventory(fixture(cases - {required}, hardware), gpu=hardware, layer1=True)
        rows = list(fixture(GPU, True))
        rows.insert(1, b"  [L1.40 PARTIAL] device=75 top=75 native=yes lower=unavailable\n")
        with self.assertRaisesRegex(ValueError, "L1.40"):
            inventory(rows, gpu=True, layer1=True)

    def test_invalid(self):
        log = list(fixture(HOST | MATH))
        for bad in (log[:-1], log + log, log[:2] + log[1:], log[:2] + log[3:],
                    log + [b"[FAIL] bad"], list(fixture(GPU, True)), list(fixture(MATH))):
            with self.assertRaises(ValueError):
                inventory(bad)


if __name__ == "__main__":
    unittest.main()
