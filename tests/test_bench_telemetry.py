import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1] / "scripts" / "bench"
sys.path.insert(0, str(TOOLS))
import sensors
import telemetry
import overhead
import protocol


def snapshot(sensor, label, value, poll=12):
    ss, rs = 272, 320
    so, ro = 48, 48 + ss
    buf = bytearray(ro + rs)
    sensors.HEADER.pack_into(buf, 0, b"HWiS", 2, 1, poll, so, ss, 1, ro, rs, 1)
    for off, text in ((so + 8, sensor), (ro + 12, label)):
        buf[off:off+len(text)] = text.encode()
    struct.pack_into("<d", buf, ro + 284, value)
    return buf


class SensorTest(unittest.TestCase):
    def test_no_interpolation(self):
        buf = snapshot("CPU [#0]: Example: DTS", "CPU Package", 73)
        self.assertEqual(sensors.decode(buf, 13, None)["cpu_c"], 73)
        for now, last, state in [(18, None, "stale"), (13, 12, "repeat"),
                                 (14, 15, "backward"), (9, None, "stale")]:
            result = sensors.decode(buf, now, last)
            self.assertEqual(result["state"], state)
            self.assertNotIn("cpu_c", result)
        self.assertRaises(ValueError, sensors.decode, buf[:-1], 13, None)

    def test_groups_and_smt(self):
        for suffix, label, key in [
            (": DTS", "P-core 2 Thermal Throttling", "P2_thermal"),
            ("", "P-core 2 T1 Usage", "P2_t1_usage_pct"),
            ("", "P-core 2 T0 Effective Clock", "P2_t0_mhz"),
            (": Enhanced", "CPU Package Power", "cpu_w"),
        ]:
            buf = snapshot("CPU [#0]: Example" + suffix, label, 1.0)
            self.assertEqual(sensors.decode(buf, 13, None)[key], 1)
        bad = snapshot("CPU [#0]: Example: Enhanced", "CPU Package", 80)
        self.assertNotIn("cpu_c", sensors.decode(bad, 13, None))
        invalid = snapshot("CPU [#0]: Example: DTS", "CPU Package", float("nan"))
        self.assertIsNone(sensors.decode(invalid, 13, None)["cpu_c"])

    def test_logical_processors(self):
        raw = bytearray(48)
        struct.pack_into("<IIBB", raw, 0, 0, 48, 1, 2)
        struct.pack_into("<HQH", raw, 30, 1, 0x30, 0)
        core, = sensors.core_masks(raw, 8)
        self.assertEqual(core["masks"], [dict(group=0, logical=[4, 5])])
        self.assertRaises(ValueError, sensors.core_masks, raw[:-1], 8)

    def test_paired_cost(self):
        def fake(opts, cwd, **kwargs):
            reads.append(opts.control)
            ms = 1 if opts.control else 1.1
            cases = [dict(id=key, mode="train", batch=b, steps=n, warmup=1,
                          groups=1, arena_bytes=4, optimizer="SGD", elapsed_ms=n*ms,
                          ms_per_step=ms, samples_per_second=1000*b/ms,
                          init_ms=0, release_ms=0, save_ms=0)
                     for key, (b, n) in protocol.SUITE.items()]
            protocol.write(cwd / "timing.json", dict(schema="tokamak.timing.v1", cases=cases))
            opts.out.mkdir()
            samples = opts.out / "samples.jsonl"
            samples.write_bytes(b"{}\\n")
            protocol.write(opts.out / "telemetry.json", dict(exit_code=0, errors=[], period=1,
                           providers=["gpu"], samples=1, samples_sha256=protocol.digest(samples),
                           gpu_index=0, control=opts.control, start_ns=2*len(reads), end_ns=2*len(reads)+1))
            return 0

        reads = []
        with tempfile.TemporaryDirectory() as tmp, patch.object(overhead, "capture", fake):
            folder = Path(tmp) / "result"
            overhead.collect(folder, Path(__file__), 1, 0)
            self.assertEqual(reads, [True, False, False, True] * 3)
            with patch("builtins.print"):
                changes = overhead.summarize(folder)
            for v in changes["suite"]:
                self.assertAlmostEqual(v, 10)
            (folder / "1-A/trace/samples.jsonl").write_bytes(b"damaged")
            with self.assertRaises(ValueError):
                overhead.summarize(folder)

    def test_counter_reset(self):
        self.assertEqual(telemetry.counter_delta(400, 410), 10)
        self.assertIsNone(telemetry.counter_delta(410, 10))
        self.assertIsNone(telemetry.counter_delta(None, 10))

    def test_unknown_or_mixed(self):
        data = [(1, "balanced"), (5, "balanced"), (9, "performance"), (13, "performance")]
        mode = telemetry.power_mode
        self.assertEqual(mode(data, 1, 5, 8), "balanced")
        self.assertEqual(mode(data, 1, 7, 8), "mixed")
        self.assertEqual(mode(data[:2], 1, 7, 8), "unknown")
        self.assertEqual(mode(data[::-1], 1, 7, 8), "unknown")
        self.assertEqual(mode(data, 6, 10, 8), "mixed")
        self.assertEqual(mode(data, 9, 10, 8), "performance")
        for lo, hi in [(0, 3), (12, 28), (3, 3)]:
            self.assertEqual(mode(data, lo, hi, 8), "unknown")
        self.assertEqual(mode([(1, "performance"), (12, "performance")], 2, 12, 8),
                         "unknown")

    def test_control_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "control"
            result = subprocess.run([sys.executable, "-B", TOOLS / "telemetry.py", "--out", folder,
                                     "--control", "--", sys.executable, "-c", "raise SystemExit(3)"])
            self.assertEqual(result.returncode, 3)
            report = json.loads((folder / "telemetry.json").read_text(encoding="utf-8"))
            self.assertEqual(report["exit_code"], 3)
            self.assertGreater(report["end_ns"], report["start_ns"])
            self.assertEqual((folder / "samples.jsonl").stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
