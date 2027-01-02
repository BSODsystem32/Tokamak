"""Exercise whole-workload replay without spawning any benchmark processes."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/bench"))

import decision
import full
import train
from protocol import digest, write
import json


def archive(path, *, same=True, bad=False):
    sources = {name: "0" * 64 for name in ("train.cu", "native.py", "bench_utils.cuh", "libtkm.a")}

    def binary(tag):
        return dict(path=tag, receipt="5" * 64,
                    build=dict(sm="86", files=sources, exit_code=0, executable=tag * 64,
                               revision=tag * 40, toolkit="CUDA"))
    sides = {"A": binary("a"), "B": binary("a" if same else "b")}
    recipe = train.recipe("moe16")
    plan = dict(adapter={}, task="train", kind="full", version=1, sides=sides,
                device=dict(sm_major=8, sm_minor=6), pairs=6, recipe=recipe, allowed_cpus=[4],
                cache="new directories per process", environment={}, host="host", probe="test")
    path.mkdir()
    write(path / "plan.json", plan)
    hashes = {"plan.json": digest(path / "plan.json")}
    time = 100 if same else 1000
    for i, order, side, name in full.directories(plan):
        sub = path / name
        sub.mkdir(parents=True)
        which = plan["sides"][side]
        exe = which["path"]
        row = dict(schema=1, sm=86, strict=False, precision="fp16", batch=16, steps=100, warmup=2,
                   tokens=51200, samples=1600, optimizer="AdamW", updates=100, warmup_updates=2,
                   pipeline_ms=500, call_ms=490, lr=.001, reloaded=True, weight_delta_l1=1,
                   grad_sq_sum=31, loss=[1.5] * 100, save_ms=1, load_ms=2, init_ms=40, warmup_ms=10)
        if bad and side == "B":
            row["loss"][50] += .2
        data = dict(version=1, argv=[exe], assets={exe: exe * 64, "build.json": which["receipt"],
                                                  "graph": "4" * 64}, recipe=recipe,
                    cache=dict(TKM_CACHE_DIR=name + "/t", CUDA_CACHE_PATH=name + "/c",
                               TKM_NO_CACHE="0", CUDA_CACHE_DISABLE="0"))
        write(sub / "plan.json", data)
        write(sub / "result.json", row)
        (sub / "stdout.log").write_text("TKM_WORK " + json.dumps(row) + "\n", encoding="ascii")
        (sub / "stderr.log").write_bytes(b"")
        receipt = dict(plan=digest(sub / "plan.json"), exit_code=0, start_ns=time, end_ns=time + 2,
                       start_utc_ns=time, end_utc_ns=time + 2)
        for key in ("stdout.log", "stderr.log"):
            receipt[key] = digest(sub / key)
        write(sub / "process.json", receipt)
        for key in ("process.json", "result.json"):
            hashes[name + "/" + key] = digest(sub / key)
        time += 10
    write(path / "complete.json", hashes)
    return plan


class WholeTest(unittest.TestCase):
    def test_replay(self):
        with tempfile.TemporaryDirectory() as td:
            control, study = Path(td) / "aa", Path(td) / "ab"
            archive(control)
            plan = archive(study, same=False, bad=True)
            a, b = decision.decode(control), decision.decode(study)
            self.assertTrue(a["quality"])
            self.assertFalse(b["quality"])
            summary = decision.compare(b, a, [(1, "performance"), (3000, "performance")], ([], []))
            for case in summary["runs"].values():
                self.assertEqual(case["summary"]["decision"], "incomparable")
                self.assertEqual(case["control"]["decision"], "stable")
            plan["sides"]["B"]["build"]["sm"] = "90"
            self.assertRaises(ValueError, full.verify, plan)
            (study / "pair-002/B/result.json").write_bytes(b"{}")
            self.assertRaises(ValueError, decision.decode, study)

    def test_different_reference_between_stable_groups(self):
        with tempfile.TemporaryDirectory() as td:
            control, study = Path(td) / "aa", Path(td) / "ab"
            archive(control)
            archive(study, same=False)
            a, b = decision.decode(control), decision.decode(study)
            for r in b["results"].values():
                r["loss"][99] = 1.502
            self.assertTrue(full.quality(b["first_result"], next(iter(b["results"].values())), "train"))
            result = decision.compare(b, a, [(1, "performance"), (3000, "performance")], ([], []))
            self.assertFalse(result["comparable"])
            for r in result["residuals"].values():
                self.assertEqual(r["first_loss_outside"], 100)
                self.assertEqual(r["outside"], ["loss"])
            for case in result["runs"].values():
                self.assertEqual(case["summary"]["decision"], "incomparable")

    def test_fixed_denominator(self):
        row = dict(decisions=5, decode_ms=8.0, prefill_ms=9.0, quality_ids=[4], stop="limit",
                   nll=.3, vocab=256, prompt=[1], output=[33], weights=[123])
        self.assertEqual(full.clocks("fixed", row),
                         {"decode": 2000, "prefill": 9000, "generation": 17000})
        self.assertFalse(full.quality(row, dict(row, output=[32]), "fixed"))
        self.assertFalse(full.quality(row, dict(row, nll=.4), "fixed"))
        self.assertRaises(ValueError, full.clocks, "fixed", dict(row, decisions=1))


if __name__ == "__main__":
    unittest.main()
