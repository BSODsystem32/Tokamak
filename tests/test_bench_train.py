"""Check the training matrix, actual updates, checkpoint and token accounting."""

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/bench"))
import tiny
import train


class TrainingTest(unittest.TestCase):
    def setUp(self):
        self.row = dict(steps=3, batch=16, warmup=2, warmup_updates=2, updates=3, tokens=1536,
                        init_ms=5, warmup_ms=30, call_ms=3, pipeline_ms=4, samples=48, load_ms=0.1,
                        optimizer="AdamW", loss=[5, 4, 3], weight_delta_l1=3, grad_sq_sum=2,
                        reloaded=True, lr=1e-4, save_ms=0.2, sm=86, strict=False, precision="fp16")

    def test_matrix(self):
        models = {p.stem for p in (train.ROOT / "models").glob("*.tkm")}
        self.assertEqual(models, {model for key, (model, *_) in train.CASES.items()
                                  if not key.startswith("builtin-")})
        for name in train.SUITE:
            self.assertIn("SoftmaxCE", train.embedded(name))
        self.assertGreater(len(train.embedded("corpus")), 64)
        self.assertGreater(train.LLAMA_BYTES, 13 * 1024**3)
        self.assertEqual(len({train.recipe(k)["source"] for k in train.CASES}), 4)

    def test_synthetic_is_not_a_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            for name in ("cifar", "mnist", "llama3-8b"):
                with self.subTest(case=name), self.assertRaises(ValueError):
                    train.collect(name, None, Path(temp) / name, vram=6 * 1024**3)
            self.assertEqual(list(Path(temp).iterdir()), [])

    def test_updates_and_tokens(self):
        recipe = train.recipe("moe16", True)
        train.validate(self.row, recipe)
        for field, value in (("updates", 2), ("warmup_updates", 1), ("tokens", 0), ("batch", 8),
                             ("weight_delta_l1", 0), ("grad_sq_sum", float("inf")),
                             ("reloaded", False), ("optimizer", "SGD"), ("loss", [3.0]),
                             ("loss", [1, 2, float("nan")]), ("call_ms", 8)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                train.validate(dict(self.row, **{field: value}), recipe)
        with self.assertRaises(ValueError):
            train.validate(self.row, train.recipe("moe16", False))

    def test_inference(self):
        measured = dict(self.row, optimizer="none", updates=0, loss=None, batch=2,
                        tokens=0, samples=6, outputs=2048, output_sq_sum=13)
        train.validate(measured, train.recipe("encoder", True))
        with self.assertRaises(ValueError):
            train.validate(dict(measured, output_sq_sum=0), train.recipe("encoder", True))

    def test_tiny_trainer(self):
        row = dict(batch=8, steps=3, tokens=1536, steady_tokens=1024, lr_warmup=10,
                   first_loss=5.6, last_loss=5.1, train_ms=30, steady_ms=2)
        tiny.check(row, 3, 8)
        for key, value in (("tokens", 1024), ("steady_tokens", 1536),
                           ("last_loss", float("nan")), ("steady_ms", 30)):
            with self.subTest(field=key), self.assertRaises(ValueError):
                tiny.check(dict(row, **{key: value}), 3, 8)

    def test_checkpoint_replay(self):
        from unittest.mock import patch
        row = dict(batch=8, steps=3, tokens=1536, steady_tokens=1024, lr_warmup=10,
                   first_loss=5.6, last_loss=5.1, train_ms=30, steady_ms=2)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("train", "resume"):
                (root / name).mkdir()
            ckpt = root / "trained.safetensors"
            ckpt.write_bytes(b"training result")
            checksum = tiny.digest(ckpt)
            tiny.write(root / "train/plan.json", dict(argv=["trainer", "--save", str(ckpt)], assets={}))
            tiny.write(root / "resume/plan.json", dict(argv=["trainer", "--resume", str(ckpt)],
                                                       assets={str(ckpt): checksum}))
            tiny.write(root / "result.json", dict(training=row, resumed=row, checkpoint=checksum))
            a = dict(id="tiny_llm_train", steps=3, batch=8)
            b = dict(a, id="tiny_llm_resume")
            with patch.object(tiny, "replay", side_effect=[(row, a, {}), (row, b, {})] * 2):
                self.assertEqual(tiny.review(root)["checkpoint"], checksum)
                ckpt.write_bytes(b"different")
                with self.assertRaisesRegex(ValueError, "changed checkpoint"):
                    tiny.review(root)


def check_tiny_inputs(exe):
    """Exercise the executable explicitly, without invoking it in host-only CI."""
    import subprocess
    model = "input: tokens 64\nflow:\n  embed: Embedding(vocab=256, dim=16)\n  head: "
    cases = {
        "absent": None,
        "labels": model + "Flatten -> FC(256) -> SoftmaxCE\n",
        "vocab": model + "FC(8) -> SoftmaxCE\n",
        "input": "input: 1x64x1\nflow:\n  head: FC(256) -> SoftmaxCE\n",
    }
    with tempfile.TemporaryDirectory() as temp:
        for name, dsl in cases.items():
            path = Path(temp) / (name + ".tkm")
            if dsl is not None:
                path.write_text(dsl, encoding="ascii")
            result = subprocess.run([str(exe), "--bench-train", "--steps", "4", "--tkm", str(path)],
                                    cwd=temp, capture_output=True, timeout=90)
            if (result.returncode != 1 or b"Failed to compile Tiny-Llama runtime" not in result.stderr
                    or b"TKM_WORK" in result.stdout):
                raise AssertionError(f"{name} must fail before timing (exit {result.returncode})")
            print(f"Rejected {name} before timing")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--check-tiny":
        check_tiny_inputs(Path(sys.argv[2]).resolve(strict=True))
    else:
        unittest.main()
