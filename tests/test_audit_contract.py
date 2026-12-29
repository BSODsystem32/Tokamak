# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
"""Regression tests for the verbose headless execution checks."""
import unittest

from audit_contract import check_execution


class ExecutionContract(unittest.TestCase):
    ids = {"L1.0", "L1.39h"}
    banner = ("  TOKAMAK DECOUPLED TWO-TIER AUDIT SUITE "
              "(Mode=Headless CI (Compiler+NVRTC+FP64) | NVRTC=Strict IEEE-754 | Jobs=8)\n")
    first = "  [PASS] ( 1000.1 ms) L1.0       Static arena\n"
    last = "  [PASS] (    0.0 ms) L1.39h     KV layout\n"
    summary = ">>> [AUDIT RESULT: PASS] 0 failures across 2 case(s) in 1.00s! <<<\n"
    valid = banner + first + last + summary

    def test_modes_and_line_endings(self):
        check_execution(self.valid.replace("\n", "\r\n"), self.ids, True)
        check_execution(self.valid.replace("Strict IEEE-754", "Default --use_fast_math"), self.ids, False)

    def test_wrong_mode_or_incomplete_execution(self):
        for log in (self.valid.replace("Strict IEEE-754", "Default --use_fast_math"),
                    self.valid.replace("Headless CI (Compiler+NVRTC+FP64)", "Full Hardware GPU"),
                    self.valid.replace(self.last, ""), self.valid.replace(self.last, self.first),
                    self.valid.replace("L1.39h", "L1.99"), self.valid + self.last,
                    self.valid.replace("2 case(s)", "0 case(s)"), self.valid.replace(self.summary, ""),
                    self.valid + self.summary, self.valid + "[AUDIT RESULT: FAIL]",
                    self.valid + "[SKIP] L1.39h", self.valid + "[FAIL] L1.0"):
            with self.subTest(log=log), self.assertRaises(AssertionError):
                check_execution(log, self.ids, True)


if __name__ == "__main__":
    unittest.main()
