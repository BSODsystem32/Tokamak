"""Offline edge cases for the decision rules and the archive reader."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/bench"))

import decision
import legacy
import paired


def times(a, b, count=6):
    return [("AB" if i % 2 == 0 else "BA", a, b) for i in range(count)]


def series(a, b):
    rows = []
    for i, (order, left, right) in enumerate(times(a, b)):
        r = dict(order=order)
        for j, s in enumerate(order):
            start = 20 * i + j * 10
            r[s] = dict(time=left if s == "A" else right, start_ns=start, end_ns=start+6, checked=True)
        rows.append(r)
    return rows


class PairedTest(unittest.TestCase):
    def test_sign(self):
        self.assertEqual(paired.sign_interval(3), (None, None))
        self.assertEqual(paired.sign_interval(6), (0, 96.875))
        self.assertEqual(paired.sign_interval(12), (2, 96.142578125))
        self.assertEqual(paired.sign_interval(120)[0], 48)
        a = paired.estimate(times(100, 97))
        self.assertEqual(paired.classify(a, "target"), "clear")
        self.assertEqual(a["absolute"], -3)
        self.assertEqual(a["by_order"], {"AB": -3, "BA": -3})
        self.assertEqual(a["mad_pp"], 0)
        self.assertAlmostEqual(a["speedup"], 100/97)
        self.assertEqual(paired.classify(paired.estimate(times(100, 103)), "protected"), "over")
        self.assertEqual(paired.classify(paired.estimate(times(100, 97.01)), "target"), "miss")
        self.assertEqual(paired.classify(paired.estimate(times(100, 50, 3)), "target"), "descriptive")

    def test_historical_rounding(self):
        # The QF2T16H1B upper endpoint must stay reproducible.
        rows = times(3.84, 3.9168)
        current = paired.estimate(rows)
        original = paired.estimate(rows, legacy=True)
        self.assertEqual(current["upper"], 2.0)
        self.assertGreater(original["upper"], 2.0)
        self.assertEqual(paired.classify(current, "protected"), "clear")
        self.assertEqual(paired.classify(original, "protected"), "over")

    def test_mode_and_controls(self):
        rows = series(100, 95)
        mode = [(0, "performance"), (120, "performance")]
        control = paired.evaluate(series(100, 100), "control", mode)
        self.assertEqual(paired.evaluate(rows, "target", mode, control)["decision"], "clear")
        self.assertEqual(paired.evaluate(rows, "target", mode)["decision"], "missing-control")
        self.assertEqual(paired.evaluate(rows, "target", [], control)["decision"], "ineligible")
        mixed = [(0, "balanced"), (60, "balanced"), (65, "performance"), (120, "performance")]
        result = paired.evaluate(rows, "target", mixed, control)
        self.assertEqual(result["mode"], "mixed")
        self.assertNotIn("delta_pct", result)
        unstable = paired.evaluate(series(100, 103), "control", mode)
        self.assertEqual(paired.evaluate(rows, "target", mode, unstable)["decision"], "unstable")
        rows[1]["A"]["checked"] = False
        self.assertRaises(ValueError, paired.evaluate, rows, "target", mode, control)

    def test_invalid(self):
        for t in (0, False, float("nan"), float("inf"), -1):
            self.assertRaises(ValueError, paired.estimate, times(t, 1))
        self.assertRaises(ValueError, paired.estimate, times(1, 1)[1:])
        self.assertRaises(ValueError, paired.estimate, [])
        self.assertIsNone(paired.nearest_rank([1]*99, 99))
        self.assertIsNone(paired.nearest_rank([1]*19, 95))
        self.assertEqual(paired.nearest_rank(range(1, 101), 99), 99)
        self.assertEqual(paired.nearest_rank(range(1, 21), 95), 19)

    def test_archive(self):
        direct = {"x": [dict(A=1, B=2, order="AB")]}
        nested = [dict(order="AB", A=dict(results={"x": 1}), B=dict(results={"x": 2}))]
        self.assertEqual(legacy.observations(direct, "x"), legacy.observations(nested, "x"))
        self.assertRaises(ValueError, legacy.archive, Path("."), [dict(receipt="../unknown.json")])

    def test_confirmation(self):
        first = dict(pairs=6, decision="uncertain", scope="protected", mode="balanced")
        second = dict(first, pairs=12, decision="clear")
        self.assertEqual(paired.confirm(first, second), "clear")
        self.assertEqual(paired.confirm(dict(first, decision="over"), second), "uncertain")
        self.assertEqual(paired.confirm(first, dict(second, mode="performance")), "ineligible")
        self.assertRaises(ValueError, paired.confirm, second, second)

    def test_inputs(self):
        values = series(100, 103)
        for pair in values:
            for s in "AB":
                pair[s]["start_ns"] += 500
                pair[s]["end_ns"] += 500
        case = dict(scope="protected", clock="event")
        a, b = {"sha": "a"}, {"sha": "b"}
        meta = dict(device="sm86", cache="isolated")
        data = dict(identity=dict(A=a, B=b), runs=dict(k=(case, values)), meta=meta, source={})
        control = dict(data, identity=dict(A=a, B=a), runs=dict(k=(case, series(10, 10))))
        mode = [(0, "balanced"), (800, "balanced")]
        row = decision.compare(data, control, mode, ([], []))["runs"]["k"]
        self.assertEqual(row["summary"]["decision"], "over")
        self.assertIsNone(row["windows"][0]["A"]["direct"]["gpu_c"])
        for mismatch in (dict(meta=dict(meta, cache="warm")), dict(identity=dict(A=b, B=b)),
                         dict(runs=dict(k=(case, values)))):
            self.assertRaises(ValueError, decision.compare, data, dict(control, **mismatch), mode, ([], []))

    def test_optional_pdh_and_counter_reset(self):
        values = [dict(state="unavailable", cpu_mhz=2600, cpu_pkg_mw=w, gpu_cap_ns=k)
                  for w, k in ((41000, 7), (None, 3), (45000, 18))]
        log = ([1, 2, 3], values)
        r = decision.window(log, 1, 4)
        self.assertEqual(r["direct"]["cpu_pkg_mw"], dict(count=2, median=43000, high=45000))
        self.assertIsNone(r["hwinfo"]["cpu_c"])
        self.assertIsNone(r["hwinfo"]["cpu_thermal"])
        self.assertIsNone(r["counter_delta"]["gpu_cap_ns"])
        self.assertIsNone(decision.window(log, 2, 3)["counter_delta"]["gpu_cap_ns"])
        self.assertEqual(decision.window(log, 2, 4)["counter_delta"]["gpu_cap_ns"], 15)

    def test_thermals(self):
        log = ([10, 11, 12, 13], [
            dict(state="new", age_s=3, poll=0, cpu_thermal=1),
            dict(state="new", age_s=0, poll=1.1e-8, cpu_thermal=1, gpu_c=65),
            dict(state="new", age_s=0, poll=1.1e-8, cpu_thermal=1),
            dict(state="new", age_s=5, poll=1.3e-8, cpu_thermal=1)])
        got = decision.window(log, 10, 14)
        self.assertEqual(got["hwinfo_polls"], 1)
        self.assertEqual(got["hwinfo"]["cpu_thermal"]["count"], 1)
        self.assertEqual(got["direct"]["gpu_c"]["median"], 65)


if __name__ == "__main__":
    unittest.main()
