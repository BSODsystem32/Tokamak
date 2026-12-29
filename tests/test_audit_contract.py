# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
"""Regression tests for the verbose headless execution checks."""
import io
import subprocess
import unittest
from unittest.mock import patch

from audit_contract import check_execution, run_ci, run_mode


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
        for log in (self.valid.replace("Jobs=8", "Jobs=0"),
                    self.valid.replace("Strict IEEE-754", "Default --use_fast_math"),
                    self.valid.replace("Headless CI (Compiler+NVRTC+FP64)", "Full Hardware GPU"),
                    self.valid.replace(self.last, ""), self.valid.replace(self.last, self.first),
                    self.valid.replace("L1.39h", "L1.99"), self.valid + self.last,
                    self.valid.replace("2 case(s)", "0 case(s)"), self.valid.replace(self.summary, ""),
                    self.valid + self.summary, self.valid + "[AUDIT RESULT: FAIL]",
                    self.valid + "[SKIP] L1.39h", self.valid + "[FAIL] L1.0"):
            with self.subTest(log=log), self.assertRaises(AssertionError):
                check_execution(log, self.ids, True)


    def run_fixture(self, log, code, error=None):
        result = subprocess.CompletedProcess(["tkm_audit"], code, stdout=log.encode())
        output = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
        with patch("audit_contract.subprocess.run", return_value=result) as run, \
                patch("audit_contract.time.monotonic_ns", side_effect=[700, 1234567700]), \
                patch("audit_contract.sys.stdout", output):
            if error:
                with self.assertRaises(error):
                    run_mode("tkm_audit", True, self.ids, ("--layer1", "--strict-ieee"))
            else:
                run_mode("tkm_audit", True, self.ids, ("--layer1", "--strict-ieee"))
            run.assert_called_once_with(
                ["tkm_audit", "--headless", "--layer1", "--strict-ieee", "--verbose"], stdout=subprocess.PIPE)
        return output.buffer.getvalue().decode()

    def test_process_timing_and_exit(self):
        line = "[CI audit] mode=strict elapsed_ms=1234.567 exit="
        self.assertIn(line + "0 verified=2/2 jobs=8", self.run_fixture(self.valid, 0))
        self.assertIn(line + "23 verified=0/2 jobs=unknown",
                      self.run_fixture(self.valid, 23, subprocess.CalledProcessError))
        self.assertIn(line + "0 verified=0/2 jobs=unknown",
                      self.run_fixture(self.valid.replace(self.last, ""), 0, AssertionError))

    @patch("audit_contract.run_mode")
    def test_same_two_executions(self, run):
        run_ci("tkm_audit")
        self.assertEqual([(c.args[1], len(c.args[2]), c.args[3]) for c in run.call_args_list],
                         [(False, 16, ("--all-archs",)), (True, 10, ("--layer1", "--strict-ieee"))])


if __name__ == "__main__":
    unittest.main()
