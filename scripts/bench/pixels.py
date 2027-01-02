"""Compare saved RGB outputs from two checked diffusion receipts, without a GPU."""
import argparse
import json
from pathlib import Path
import struct
import zlib

from inventory import require
import media
from protocol import read
import work


def predict(f, a, b, c):
    if f < 4:
        return (0, a, b, (a + b) // 2)[f]
    p = a + b - c
    return min((a, b, c), key=lambda v: abs(p - v))


def pixels(path, width):
    media.png(path, width)
    decoder = zlib.decompressobj()
    stride = 3 * width
    limit = width * (stride + 1)
    scanlines = bytearray()
    with path.open("rb") as f:
        f.seek(8)
        while True:
            size, kind = struct.unpack(">I4s", f.read(8))
            buf = f.read(size)
            if kind == b"IHDR":
                require(buf[10:] == bytes(3), "need standard non-interlaced PNG")
            if kind == b"IDAT":
                scanlines.extend(decoder.decompress(buf, limit - len(scanlines) + 1))
                require(len(scanlines) <= limit and not decoder.unconsumed_tail, "oversized raster")
            f.seek(4, 1)
            if kind == b"IEND":
                break
    require(decoder.eof and not decoder.unused_data and len(scanlines) == limit, "truncated or trailing data")
    rgb = bytearray()
    for i in range(0, limit, stride + 1):
        kind = scanlines[i]
        require(kind <= 4, "unsupported filter")
        for j in range(stride):
            a = rgb[-3] if j >= 3 else 0
            b = rgb[-stride] if i else 0
            c = rgb[-stride-3] if i and j >= 3 else 0
            rgb.append((scanlines[i+j+1] + predict(kind, a, b, c)) % 256)
    return rgb


def snapshot(folder):
    row, recipe, receipt = work.replay(folder)
    require(recipe["mode"] in ("sd", "tiny"), "not a diffusion output")
    require(media.check(row, recipe, folder) == read(folder / "result.json"), "changed summary")
    plan = read(folder / "plan.json")
    require(set(receipt["outputs"]) == {f"image-{i}.png" for i in range(row["batch"])},
            "unbound images")
    settings = {k: v for k, v in recipe.items() if k not in ("staged", "tile", "quant", "warmup")}
    identity = dict(settings=settings, steps=row["steps"],
                    hashes=sorted(plan["assets"].values()))
    return identity, recipe


def compare(left, right):
    ref, settings = snapshot(left)
    other, _ = snapshot(right)
    require(ref == other and settings.get("quant", "fp16") == "fp16", "different setup or no FP16 control")
    results = []
    for i in range(settings["batch"]):
        name = f"image-{i}.png"
        a, b = (pixels(p / name, settings["width"]) for p in (left, right))
        delta = bytearray(abs(x - y) for x, y in zip(a, b))
        results.append(dict(index=i, channels=len(delta), maximum=max(delta),
                            absolute_sum=sum(delta), square_sum=sum(x*x for x in delta)))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.candidate)))
