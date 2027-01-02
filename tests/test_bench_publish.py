"""Reject incomplete or over-claimed public measurements without invoking CUDA."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/bench"))
import publish as pub


def observations(change):
    return [["AB" if i % 2 == 0 else "BA", 100, 100 + change] for i in range(6)]


def job():
    return dict(name="trial", group="service", script="service",
                args=["--exe", "@exe:Cserve", "--requests", 20],
                depends=[], control=None, state="collected", exit=0,
                mode="performance", receipt="a"*64, reason=None, period=.25,
                values={"completed": 20}, metrics={"client.p95": [43.5, 1, "request"]})


class PublicationTest(unittest.TestCase):
    def test_service_quantiles(self):
        j = job()
        j["args"].extend(["--batch", 1, "--limit", 2])
        j["values"].update(window_ns=100_000_000, prompt_tokens_total=60, generated=40,
                           completion_tokens_total=40, kv_prefix_cache_hits_total=20, peak_batch=1, stream=0)
        j["metrics"] = {"token": [100, 40, "token"], "request": [100, 20, "request"]}
        rows = []
        for i in range(20):
            start = i * 5_000_000
            rows.append(dict(name="trial", index=i, prompt=3, cached=1, generated=2, finish="length", batch=1,
                             start_ns=start, body_ns=start + (i + 1) * 100_000, end_ns=start + 3_000_000,
                             first_ns=None, last_ns=None, queue_ms=.01, ttft_ms=.02, elapsed_ms=.05))
        for k, p50, p95 in (("client", 1., 1.9), ("server_queue", .01, .01), ("server_first", .02, .02)):
            j["metrics"][k+".p50"] = [p50, 1, "request"]
            j["metrics"][k+".p95"] = [p95, 1, "request"]
        jobs = {"trial": j}
        pub.check_http(jobs, rows)
        for bad in (rows[:-1], rows + rows[:1], [dict(rows[0], user="host"), *rows[1:]],
                    [dict(rows[0], cached=0), *rows[1:]], [dict(rows[0], first_ns=1), *rows[1:]]):
            self.assertRaises(ValueError, pub.check_http, jobs, bad)
        j["metrics"]["client.p95"][0] = 2.
        self.assertRaises(ValueError, pub.check_http, jobs, rows)

    def test_exclusions_by_adapter(self):
        from bench_tables import availability, series, split
        j = dict(job(), name="service-1-example", group="model", state="blocked", exit=None,
                 receipt=None, reason="unavailable", values={}, metrics={})
        jobs = {j["name"]: j}
        pub.check_job(j, {})
        rows = series(jobs)
        self.assertEqual(set(rows), {("service", "example")})
        self.assertEqual(list(split(rows["service", "example"])), [("excluded (1)", [])])
        text = []
        availability(text, jobs)
        self.assertIn("| service-1-example | blocked | unavailable | — |", text)

    def test_image_reference(self):
        from bench_tables import image_checks
        ref = dict(width=2, batch=1, warmup=0, steps=20, references=1, rgb_channels=12, rgb_max=0,
                   rgb_absolute=0, rgb_squared=0, self_reference=1)
        test = dict(ref, rgb_max=3, rgb_absolute=6, rgb_squared=18, self_reference=0)
        jobs = {k: dict(name=k, state="collected", script="media", values=vals,
                        args=["--mode", "sd", "--quant", quant])
                for k, vals, quant in (("first", ref, "fp16"), ("next", test, "w4a16"))}
        outputs = []
        image_checks(outputs, jobs)
        self.assertTrue(any("| next | first | 0.5 |" in line for line in outputs))
        for change in (dict(rgb_channels=11), dict(rgb_max=256), dict(rgb_squared=2),
                       dict(self_reference=1), dict(references=2)):
            altered = dict(jobs, next=dict(jobs["next"], values=dict(test, **change)))
            self.assertRaises(ValueError, image_checks, [], altered)

    def test_count(self):
        j = job()
        pub.check_job(j, {})
        self.assertEqual(pub.metric([50, 2, "request"]), 25)
        for bad in ([0, 2, "step"], [2, True, "token"], [2, 0, "token"], [float("nan"), 3, "step"]):
            self.assertRaises(ValueError, pub.metric, bad)
        j["metrics"]["client.p99"] = [54.0, 1, "request"]
        self.assertRaises(ValueError, pub.check_job, j, {})
        j["metrics"].pop("client.p99")
        j["values"]["completed"] = 19
        self.assertRaises(ValueError, pub.check_job, j, {})

    def test_private_data_or_failed_results(self):
        for delta in [dict(exit=1), dict(receipt=None), dict(state="blocked", reason="space"),
                      dict(depends=["missing"]), dict(user="test"), dict(values={"output": "raw"}),
                      dict(args=["/home/user/run"]), dict(args=["C:\\private\\file"])]:
            self.assertRaises(ValueError, pub.check_job, dict(job(), **delta), {})

    def test_controls(self):
        def call(change, criterion, control=None, eligible=True, mode="performance"):
            return pub.verdict(observations(change), criterion, eligible, mode, "performance", control)

        stable = call(2, "control")
        self.assertEqual(stable["decision"], "stable")
        self.assertEqual(call(-3, "target", stable)["decision"], "clear")
        self.assertEqual(call(-2, "target", stable)["decision"], "miss")
        self.assertEqual(call(3, "protected", stable)["decision"], "over")
        self.assertEqual(call(1, "protected", stable, False)["decision"], "incomparable")
        self.assertEqual(call(-8, "target")["decision"], "missing-control")
        self.assertEqual(call(-8, "target", call(3, "control"))["decision"], "unstable")
        for mode in ("unknown", "mixed", "balanced"):
            self.assertEqual(call(-5, "target", stable, mode=mode)["decision"], "ineligible")
        self.assertNotIn("delta_pct", call(-5, "target", stable, mode="mixed"))
        self.assertRaises(ValueError, pub.verdict, observations(1)[1:], "protected", True,
                          "performance", "performance", stable)

    def test_inputs(self):
        from tempfile import TemporaryDirectory
        import fixtures as f
        with TemporaryDirectory() as temp:
            root = Path(temp) / "new"
            pcm = Path(temp) / "clip.bin"
            pcm.write_bytes(b"bad")
            self.assertRaises(ValueError, f.write, root, pcm)
            pcm.write_bytes(bytes(176000 * 2))
            f.write(root, pcm)
            self.assertRaises(FileExistsError, f.write, root)
            names = [*f.fixtures(), "jfk.wav"]
            args = ["@bm/inputs/" + name for name in names]
            jobs = {"test": {"args": args + [11, "@bm/assets"]}}
            inputs = {name: f.digest(root / name) for name in names}
            self.assertEqual(inputs["red-wide.ppm"],
                             "f5701e7102969441fb491994e6ab3314aaf7c736862bccb01e25e001c106567d")
            paths = f.validate(inputs, jobs)
            self.assertEqual(set(f.check(root, inputs, paths).values()), {"ok"})
            (root / "red.txt").write_bytes(b"edited")
            self.assertEqual(f.check(root, inputs, paths)["red.txt"], "mismatch")
            self.assertEqual(f.check(root, {}, ["missing.txt"]), {"missing.txt": "missing"})
            self.assertRaises(ValueError, f.validate, dict(inputs, extra="1"*64), jobs)
            self.assertRaises(ValueError, f.validate, {**inputs, "red.txt": "0"*64}, jobs)
            self.assertRaises(ValueError, f.check, root, {}, ["../clip.bin"])
            args.append("@bm/inputs/other/red.txt")
            self.assertRaises(ValueError, f.validate, inputs, {"test": {"args": args}})

    def test_power_cohorts_and_units(self):
        import bench_tables as tables
        rows = [dict(job(), mode=mode, metrics={"token": [ms, 50, "token"]})
                for mode, ms in [("balanced", 500), ("performance", 100), ("mixed", 10),
                                 ("unknown", 5), ("performance", 200)]]
        rows.append(dict(job(), state="failed"))
        groups = list(tables.split(rows))
        self.assertEqual([(k, len(g)) for k, g in groups],
                         [("balanced", 1), ("performance", 2), ("excluded (3)", 0)])
        self.assertEqual(tables.column(groups[0][1], "/token"), "100")
        self.assertEqual(tables.column(groups[1][1], "/token"), "375 [250, 500]")
        self.assertEqual(tables.column(groups[1][1], "token"), "3 [2, 4]")
        self.assertEqual(tables.column(groups[2][1], "token"), "—")

    def test_command_templates(self):
        from unittest.mock import patch
        import pairs

        recipe = dict(script="pairs", state="collected",
                      args=["--a", "@exe:Ccli", "--b", "@exe:Ccli",
                            "--pairs", "6", "--scratch-bytes", 1024])
        argv = pub.commands(recipe)
        # Exercise the actual CLI parser without starting either executable.
        with patch.object(pairs, "collect") as collect, patch.object(pairs, "summarize") as summary:
            for verb in ("collect", "replay"):
                with patch.object(sys, "argv", argv[verb][2:]):
                    pairs.main()
            collect.assert_called_once()
            self.assertEqual(collect.call_args.args[0].out, Path("@out"))
            self.assertEqual(summary.call_count, 2)
            summary.assert_called_with(Path("@out"))
        self.assertIsNone(pub.commands(dict(recipe, state="failed")))
        tiny = pub.commands(dict(recipe, script="tiny", args=["--steps", 100]))
        self.assertEqual(tiny["collect"][3:], ["--out", "@out", "--steps", "100"])
        self.assertEqual(tiny["replay"][3:], ["--out", "@out"])
        draft = pub.commands(dict(recipe, script="llm", args=["--control", "@prior:greedy"]))
        self.assertEqual(draft["replay"][3:], ["@out", "--control", "@prior:greedy"])

    def test_completion_counts(self):
        row = job()
        row.update(script="align", args=["--algo", "grpo", "--steps", 1])
        values = dict(rollouts=4, steps=1, updates=1, generated=48, labels=48, ended_eos=3)
        for i, length in enumerate((24, 22, 1, 1)):
            values[f"rollout.{i}.length"] = length
            values[f"rollout.{i}.eos"] = int(i != 0)
        row["values"] = values
        pub.check_job(row, {})
        for key, bad in [("labels", 184), ("rollouts", 3), ("rollout.1.eos", 0),
                         ("rollout.2.length", 0), ("rollout.3.eos", 2),
                         ("rollout.4.length", 8), ("ended_eos", 4)]:
            self.assertRaises(ValueError, pub.check_job, dict(row, values={**values, key: bad}), {})
        del values["rollout.0.eos"]
        self.assertRaises(ValueError, pub.check_job, row, {})

    def test_builtin_tables(self):
        import copy
        from bench_tables import builtin_tables
        from protocol import SUITE
        data = pub.baseline()
        graph, training = builtin_tables(data)
        self.assertNotEqual(graph, training)
        self.assertEqual(graph.count(" | stable |"), len(SUITE))
        self.assertEqual(len(training.splitlines()), len(SUITE) + 2)
        first = "cli-recovery", next(iter(SUITE))
        changed = copy.deepcopy(data["comparisons"][first])
        data["comparisons"][first]["mode"] = "mixed"
        with self.assertRaises(ValueError):
            builtin_tables(data)
        data["comparisons"][first] = changed
        name = "train-1-builtin-resnet"
        data["jobs"][name]["metrics"]["pipeline"][1] -= 1
        with self.assertRaises(ValueError):
            builtin_tables(data)

    def test_evidence(self):
        info = pub.baseline()
        self.assertEqual(len(info["previous"]), 869)
        original = pub.inspect(info, "legacy", "PR16:QF64T8192H1B")
        self.assertEqual(original["decision"], "over")
        self.assertAlmostEqual(original["delta_pct"], 3.75227061)
        self.assertEqual(len(info["requested"]), 1796)
        self.assertGreater(len(info["jobs"]), 500)
        for job in info["jobs"].values():
            template = pub.commands(job)
            if job["state"] != "collected":
                self.assertIsNone(template)
                continue
            for argv in template.values():
                self.assertEqual(argv[:2], ["python", "-B"])
                self.assertEqual(argv.count("@out"), 1)
                self.assertTrue((pub.ROOT / argv[2]).is_file())


if __name__ == "__main__":
    unittest.main()
