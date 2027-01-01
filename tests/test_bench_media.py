from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "bench"))
import media
import train


def png(n):
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data +
                struct.pack(">I", zlib.crc32(kind + data)))
    header = struct.pack(">2I5B", n, n, 8, 2, 0, 0, 0)
    raw = (b"\0" + b"\xff\0\0" * n) * n
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw)) +
            chunk(b"IEND", b""))


class MediaTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.spec = dict(mode="speech", quant="fp16", samples=16000, warmup=1, gpu_mel=1,
                         reference_ids=[media.digest_words([w]) for w in ("hello", "world")],
                         reference_words=media.digest_words(["hello", "world"]))
        self.row = dict(mode="speech", init_ms=3, output=[12, 54], decisions=3, stop="eos",
                        w4=0, w8=0, warmup=1, frames=3000, samples=16000, bins=80, gpu_mel=1,
                        total_ms=40, mel_ms=1, encoder_ms=5, decoder_ms=33)
        (self.base / "text.txt").write_text("Hello, WORLD!", encoding="utf8")

    def test_training_geometry(self):
        for name in ("dit", "unet"):
            a, b = (train.recipe(name + batch) for batch in ("16", "32"))
            self.assertEqual(a["model"], b["model"])
            self.assertEqual((a["batch"], b["batch"]), (16, 32))
            self.assertEqual((a["steps"], b["steps"]), (100, 100))

    def test_unrelated_options(self):
        from argparse import Namespace
        for mode, other in (("speech", dict(split=True)), ("vision", dict(gpu_mel=True)),
                            ("tiny", dict(width=512)), ("sd", dict(updates=0))):
            with self.assertRaises(ValueError):
                media.options(Namespace(mode=mode, **other))
        opts = Namespace(mode="sd", tile=0)
        media.options(opts)
        self.assertEqual((opts.width, opts.batch, opts.quant), (512, 1, "fp16"))

    def test_audio(self):
        self.assertEqual(media.word_errors(["a", "b"], ["b", "c", "d"]), 3)
        self.assertEqual(media.word_errors(["a", "b"], ["a"]), 1)
        self.assertEqual(media.word_errors(["a"], ["a", "b"]), 1)
        self.assertEqual(media.check(self.row, self.spec, self.base)["word_errors"], 0)
        self.assertEqual(media.check(self.row, self.spec, self.base)["rtf"], .04)
        for patch in (dict(gpu_mel=0), dict(total_ms=30), dict(samples=32000), dict(decisions=2),
                      dict(w4=5), dict(frames=0), dict(encoder_ms=float("inf"))):
            with self.assertRaises(ValueError):
                media.check({**self.row, **patch}, self.spec, self.base)
        (self.base / "text.txt").write_text("Goodbye", encoding="utf8")
        with self.assertRaises(ValueError):
            media.check(self.row, self.spec, self.base)

    def test_vision(self):
        spec = dict(self.spec, mode="vision", split=1)
        row = dict(self.row, mode="vision", split=1, prompt=220, image_tokens=192, vision_ms=17,
                   prefill_ms=12, decode_ms=10)
        media.check(row, spec, self.base)
        with self.assertRaises(ValueError):
            media.check(dict(row, image_tokens=64), spec, self.base)

    def test_count_each_batch_once(self):
        spec = dict(mode="sd", batch=2, steps=20, warmup=0, width=512, staged=1, tile=0, quant="fp16")
        row = dict(**spec, init_ms=1, generate_ms=250, validate_png_ms=10)
        with self.assertRaises(ValueError):
            media.check(row, spec, self.base)
        data = png(512)
        for name in ("image-0.png", "image-1.png"):
            (self.base / name).write_bytes(data)
        self.assertEqual(media.check(row, spec, self.base)["images_per_second"], 8)
        with self.assertRaises(ValueError):
            media.check(dict(row, batch=1), spec, self.base)
        (self.base / name).write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        with self.assertRaises(ValueError):
            media.check(row, spec, self.base)


if __name__ == "__main__":
    unittest.main()
