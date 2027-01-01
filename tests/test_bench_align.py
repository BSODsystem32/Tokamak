from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "bench"))
import align


class TestAlign(unittest.TestCase):
    def setUp(self):
        self.case = dict(algo="dpo", steps=2, examples=2, model="q")
        self.obs = dict(labels=12, tokens=40, call_ms=10, prepare_ms=.2, objective=.4,
                        metric=1.2, rollout_ms=0, rollouts=[])
        self.raw = dict(steps=2, updates=2, measured=[self.obs] * 2, warmup=self.obs,
                        algo="dpo", batch=1, seq=96, sm=86, rank=8, params=16, examples=2,
                        reloaded=True, w4=8, init_ms=1, checkpoint_check_ms=1, delta_l1=1,
                        pipeline_ms=22, image_tokens=0, image_ms=0)

    def test_complete(self):
        align.check(self.raw, self.case)
        for bad in (dict(updates=1), dict(seq=64), dict(reloaded=False), dict(delta_l1=0),
                    dict(w4=0), dict(examples=3), dict(pipeline_ms=11),
                    dict(warmup=dict(self.obs, objective=float("nan")))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                align.check({**self.raw, **bad}, self.case)

    def test_no_silent_fallback(self):
        vlm = dict(self.case, model=align.VLM)
        with self.assertRaises(ValueError):
            align.check(dict(self.raw, seq=192), vlm)
        align.check(dict(self.raw, seq=192, image_tokens=64, image_ms=3), vlm)
        with self.assertRaises(ValueError):
            align.collect(None, None, "synthetic", 2, "missing")

    def test_rollouts(self):
        case = dict(self.case, algo="grpo")
        obs = dict(self.obs, rollout_ms=6, rollouts=[[3, 1]] * 4)
        row = dict(self.raw, algo="grpo", seq=128, warmup=obs, measured=[obs, obs])
        align.check(row, case)
        for patch in (dict(rollouts=[[3, 0]] * 4), dict(rollouts=[[4, 1]] * 3),
                      dict(rollout_ms=11), dict(labels=11)):
            with self.assertRaises(ValueError):
                align.check(dict(row, warmup={**obs, **patch}), case)

    def test_pairs(self):
        self.assertEqual(align.pairs(align.DATA / "preferences.tsv", "dpo"), 2)
        self.assertEqual(align.pairs(align.DATA / "rollout.tsv", "grpo"), 1)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "empty.tsv"
            for text in ("", "Q\tY\tY", "Q\tX\t", "Q\tA\tB\n\n", "Q\tA\tB\tC"):
                p.write_text(text, encoding="utf8")
                with self.assertRaises(ValueError):
                    align.pairs(p, "sft")


if __name__ == "__main__":
    unittest.main()
