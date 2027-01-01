"""Strict single-segment Whisper, SmolVLM and image generation benchmarks."""

import argparse
import json
from pathlib import Path
import re
import shutil
import struct
import wave
import zlib

from inventory import DATA, models, require
from llm import asset
from protocol import digest, finite, write
from work import execute, replay


MODELS = {"speech": "openai/whisper-tiny", "vision": "HuggingFaceTB/SmolVLM-256M-Instruct",
          "sd": "stable-diffusion-v1-5/stable-diffusion-v1-5"}


def words(s):
    return re.findall(r"\w+", s.casefold())


def png(path, width):
    # The driver also decodes each saved image and checks the original pixels.
    with path.open("rb") as f:
        require(f.read(8) == b"\x89PNG\r\n\x1a\n", "not PNG")
        chunks = []
        while True:
            size, name = struct.unpack(">I4s", f.read(8))
            require(size <= 16 * 1024 * 1024, "oversized chunk")
            data = f.read(size)
            require(len(data) == size and zlib.crc32(name + data) == struct.unpack(">I", f.read(4))[0],
                    "damaged PNG")
            if not chunks:
                require(name == b"IHDR" and len(data) == 13 and struct.unpack(">II", data[:8])
                        == (width, width) and data[8:10] == b"\x08\x02", "unexpected geometry")
            chunks.append(name)
            if name == b"IEND":
                require(not size and b"IDAT" in chunks and not f.read(1), "incomplete or trailing PNG")
                return


def positive(row, keys):
    require(all(finite(row[k]) and row[k] > 0 for k in keys), "invalid media timing")


def word_errors(a, b):
    prev = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        row = [i]
        for j, right in enumerate(b, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (left != right)))
        prev = row
    return prev[-1]


def check(row, spec, folder):
    mode = spec["mode"]
    require(row["mode"] == mode and row["warmup"] == spec["warmup"], "recipe mismatch")
    positive(row, ("init_ms",))
    if mode in ("speech", "vision"):
        ids = row["output"]
        require(ids and all(type(t) is int and t >= 0 for t in ids)
                and row["decisions"] == len(ids) + 1 and row["stop"] == "eos", "incomplete generation")
        for k, typ in (("w4", "w4a16"), ("w8", "w8a16")):
            require(type(row[k]) is int and row[k] >= 0 and (row[k] > 0) == (spec["quant"] == typ),
                    "unexpected weight storage")
        if mode == "speech":
            keys = ("mel_ms", "encoder_ms", "decoder_ms")
            require(row["gpu_mel"] == spec["gpu_mel"] and row["frames"] == 3000
                    and row["samples"] == spec["samples"] and row["bins"] == 80, "wrong Mel path")
        else:
            keys = ("vision_ms", "prefill_ms", "decode_ms")
            require(row["split"] == spec["split"] and row["prompt"] > row["image_tokens"] > 0
                    and row["image_tokens"] % 64 == 0 and (row["image_tokens"] > 64) == bool(row["split"]),
                    "wrong number of crops or missing image")
        positive(row, (*keys, "total_ms"))
        require(sum(row[k] for k in keys) <= row["total_ms"] * (1 + 1e-9), "time counted twice")
        actual = words((folder / "text.txt").read_text(encoding="utf8"))
        if mode == "speech":
            units = spec["reference_ids"]
            require(units and actual, "empty reference or transcript")
            errors = word_errors(units, [digest_words([w]) for w in actual])
            require(errors == 0, f"transcript mismatch ({errors} edits, {len(units)} reference words)")
        require(actual and digest_words(actual) == spec["reference_words"], "reference text mismatch")
        if mode == "speech":
            return dict(milliseconds=row["total_ms"], rtf=row["total_ms"] * 16 / row["samples"],
                        tokens=len(ids), reference_words=len(units), word_errors=errors, wer=errors / len(units))
        return dict(milliseconds=row["total_ms"], generated=len(ids), image_tokens=row["image_tokens"])
    require(mode in ("sd", "tiny") and row["batch"] == spec["batch"] and row["width"] == spec["width"]
            and row["steps"] == (20 if mode == "sd" else 25), "wrong batch or sampling steps")
    positive(row, ("generate_ms", "validate_png_ms"))
    if mode == "tiny":
        positive(row, ("train_ms",))
        require(row["train_batch"] == 8 and row["updates"] == spec["updates"] == len(row["loss"])
                and all(finite(v) and v >= 0 for v in row["loss"]), "incomplete training")
    else:
        require(all(row[k] == spec[k] for k in ("tile", "staged", "quant")), "diffusion mode mismatch")
    paths = [folder / f"image-{i}.png" for i in range(row["batch"])]
    require(set(paths) == set(folder.glob("image-*.png")), "missing or extra image")
    for path in paths:
        png(path, row["width"])
    return dict(batch_ms=row["generate_ms"], images=row["batch"],
                images_per_second=1000 * row["batch"] / row["generate_ms"])


def digest_words(tokens):
    import hashlib
    return hashlib.sha256(" ".join(tokens).encode("utf-8")).hexdigest()


def options(o):
    """Reject switches from a different workload, including explicit default values."""
    allowed = {"tiny": {"arch", "updates"},
               "sd": {"assets", "staged", "width", "batch", "tile", "warm", "quant"},
               "speech": {"assets", "input", "reference", "warm", "gpu_mel", "quant"},
               "vision": {"assets", "input", "reference", "warm", "split", "quant"}}
    require(o.mode in allowed, "choose a workload")
    for field, value in vars(o).items():
        if field not in {"folder", "exe", "mode"} | allowed[o.mode]:
            require(value is None or value is False, f"unexpected {field} for {o.mode}")
    for field, value in dict(width=512, batch=1, updates=300, tile=0, quant="fp16").items():
        if getattr(o, field, None) is None:
            setattr(o, field, value)


def collect(o):
    options(o)
    folder = o.folder.resolve()
    mode = o.mode
    spec = dict(mode=mode, warmup=int(o.warm))
    if mode == "tiny":
        require(o.arch in ("dit", "unet") and 2 <= o.updates <= 4096 and not o.warm, "tiny training recipe")
        path = DATA / ("flow-" + o.arch + ".tkm")
        spec.update(arch=o.arch, batch=4, width=16, warmup=1, updates=o.updates)
        files = [path]
        command = [mode, path, o.updates]
    else:
        require(o.assets, "supply the pinned model directory")
        root = o.assets.resolve(strict=True)
        path, files, rev = asset(MODELS[mode], root, shutil.disk_usage(root).free, models(DATA / "models.csv"))
        spec.update(model=MODELS[mode], revision=rev, quant=o.quant)
        if mode == "sd":
            require(o.width in (512, 768) and o.quant in ("fp16", "w4a16") and 1 <= o.batch <= 4
                    and o.tile in (0, 256, 512) and o.tile < o.width, "invalid diffusion recipe")
            spec.update(staged=int(o.staged), tile=o.tile, batch=o.batch, width=o.width)
            command = [mode, path, o.quant, o.width, spec["staged"], o.tile, o.batch, spec["warmup"]]
        else:
            require(o.input and o.reference, "need an input and a reference text file")
            source = o.input.resolve(strict=True)
            ref = o.reference.resolve(strict=True)
            tokens = words(ref.read_text(encoding="utf8"))
            require(tokens, "empty reference")
            spec.update(reference_words=digest_words(tokens), input=digest(source))
            files.extend([source, ref])
            if mode == "speech":
                spec["reference_ids"] = [digest_words([w]) for w in tokens]
                with wave.open(str(source), "rb") as wav:
                    require(wav.getnchannels() == 1 and wav.getsampwidth() == 2 and wav.getframerate() == 16000
                            and 0 < wav.getnframes() <= 480000, "expected 16 kHz mono PCM16, <= 30 s")
                    spec["samples"] = wav.getnframes()
                flag = spec["gpu_mel"] = int(o.gpu_mel)
            else:
                flag = spec["split"] = int(o.split)
            command = [mode, path, source, o.quant, flag, spec["warmup"]]
    outputs = (["text.txt"] if mode in ("speech", "vision")
               else [f"image-{i}.png" for i in range(spec["batch"])])
    execute(folder, o.exe, command, spec, files, outputs=outputs)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    for option in ("exe", "assets", "input", "reference"):
        ap.add_argument("--" + option, type=Path)
    for option in ("warm", "staged", "gpu-mel", "split"):
        ap.add_argument("--" + option, action="store_true")
    ap.add_argument("--mode", choices=("tiny", *MODELS))
    ap.add_argument("--arch", choices=("dit", "unet"))
    ap.add_argument("--quant", choices=("fp16", "w4a16", "w8a16"))
    for option in ("width", "batch", "updates", "tile"):
        ap.add_argument("--" + option, type=int)
    o = ap.parse_args()
    if o.exe:
        collect(o)
    else:
        require(all(k == "folder" or v is None or v is False for k, v in vars(o).items()),
                "replay uses the saved recipe")
    row, spec, _ = replay(o.folder)
    result = check(row, spec, o.folder)
    if o.exe:
        write(o.folder / "result.json", result)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
