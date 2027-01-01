"""Negative format controls for language, cache and speculation runs."""

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "bench"))
import llm
from work import execute, replay


class Language(unittest.TestCase):
    def setUp(self):
        self.case = dict(model="x", quant="w4a16", kv="int4", revision="v",
                         steps=4, mode="natural", binary="same")
        self.row = dict(sm=86, precision="fp16", weights=[2, 10, 0, 0, 0], graph=True,
                        init_ms=42, vocab=1024, kv=2, prompt=[4] * 128, quality_ids=[5] * 48,
                        nll=1.4, output=[8, 4, 5, 7], decisions=4, target_ms=1, prefill_ms=2,
                        decode_ms=10, stop="limit", accepted=0, proposed=0, spec_calls=0)

    def test_bad_timings_terminal_and_ids(self):
        self.assertEqual(llm.validate(self.row, self.case), "storage-checked")
        for patch in (dict(stop="eos"), dict(output=[]), dict(decisions=3), dict(graph=False),
                      dict(output=[3, 4, 5, 1024]), dict(quality_ids=[-1]*48), dict(nll=float("nan")),
                      dict(kv=1), dict(precision="bf16"), dict(target_ms=3), dict(prefill_ms=True),
                      dict(decode_ms=float("inf")), dict(spec_calls=1), dict(weights=[8, 0, 0, 0, 0])):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                llm.validate({**self.row, **patch}, self.case)
        eos = dict(self.row, output=[2, 3], decisions=3, stop="eos")
        llm.validate(eos, self.case)
        with self.assertRaises(ValueError):
            llm.validate(eos, dict(self.case, mode="fixed"))

    def test_speculation_requires_work_and_identical_sequence(self):
        ctl = self.row, self.case, {"exit_code": 0}
        for mode in ("ngram", "draft"):
            case = dict(self.case, mode=mode)
            with self.assertRaises(ValueError):
                llm.validate(self.row, case)
            row = dict(self.row, proposed=3, accepted=1, spec_calls=1)
            llm.validate(row, case)
            llm.lossless(ctl, (row, case, ctl[2]))
            for a, b in ((dict(row, output=[8, 4, 5, 9]), case), (row, dict(case, kv="fp16")),
                         (dict(row, prompt=[9]), case), (row, dict(case, revision="wrong"))):
                with self.assertRaises(ValueError):
                    llm.lossless(ctl, (a, b, ctl[2]))

    def test_forward_fallback_and_full_count(self):
        case = dict(self.case, mode="forward", kv="fp16", quant="fp8_e4m3", model="scale91")
        row = dict(self.row, weights=[3, 0, 0, 6, 0], outputs=128 * 1024, kv=-1,
                   iterations=4, logit_sq_sum=33, forward_ms=1)
        self.assertEqual(llm.validate(row, case), "dequant-fallback")
        self.assertEqual(llm.validate(dict(row, sm=90), case), "fp8-dispatch-unverified")
        with self.assertRaises(ValueError):
            llm.validate(dict(row, outputs=1024), case)
        self.assertIn("kv_quant: int8", llm.dsl("scale787", "fp16", "int8"))
        self.assertIn("SoftmaxCE", llm.dsl("scale91", "bf16", "fp16", True))

    def test_false_receipts(self):
        import json
        with tempfile.TemporaryDirectory() as temp:
            a, b = Path(temp) / "invalid", Path(temp) / "good"
            exe = Path(sys.executable)
            with self.assertRaises(ValueError):
                execute(a, exe, ["-c", """print('TKM_WORK {"schema":true}')"""], {})
            execute(b, exe, ["-c", """print('TKM_WORK {"schema":1}')"""], {})
            p = b / "process.json"
            raw = json.loads(p.read_text(encoding="utf8"))
            for update in (dict(end_utc_ns=raw["start_utc_ns"]), dict(exit_code=False),
                           dict(outputs={"extra": "missing"})):
                p.write_text(json.dumps(dict(raw, **update)), encoding="utf8")
                self.assertRaises(ValueError, replay, b)

    def test_mutated_artifact(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "trial"
            program = ('from pathlib import Path\nPath("obj").write_bytes(b"{}")\n'
                       'print(\'TKM_WORK {"schema":1}\')')
            execute(p, Path(sys.executable), ["-c", program], {}, outputs=("obj",))
            replay(p)
            (p / "obj").write_bytes(b'{"x":2}')
            with self.assertRaises(ValueError):
                replay(p)


if __name__ == "__main__":
    unittest.main()
