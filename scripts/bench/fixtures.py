"""Rebuild small public fixtures or check supplied data against the measured input hashes."""
import argparse
import hashlib
from pathlib import Path
import wave

from inventory import require
from protocol import digest


def pixels(width):
    require(width in (512, 1024), "unknown image size")
    height = width // 2
    data = bytearray(f"P6\n{width} {height}\n255\n".encode("ascii"))
    # Each of the 32 rows is repeated. Keep the same green range at both sizes.
    for green in range(32):
        row = b"".join(bytes((196 + x % 60, green, x % 20)) for x in range(width))
        data.extend(row * (height // 32))
    return bytes(data)


def fixtures():
    # Reference for Whisper's public JFK test clip, also the short byte-training corpus.
    return {"red.ppm": pixels(512), "red-wide.ppm": pixels(1024), "red.txt": b"red\r\n",
            "jfk.txt": (b"And so my fellow Americans, ask not what your country can do for you, "
                        b"ask what you can do for your country.\r\n")}


def write(root, pcm=None):
    samples = None
    if pcm is not None:
        require(pcm.is_file() and pcm.stat().st_size == 176000 * 2, "expected mono s16le at 16000 Hz")
        samples = pcm.read_bytes()
    root.mkdir(parents=True, exist_ok=False)
    (root / "vision").mkdir()
    for key, value in fixtures().items():
        (root / key).write_bytes(value)
    if samples is not None:
        with wave.open(str(root / "jfk.wav"), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(samples)


def validate(inputs, jobs):
    required = {s.removeprefix("@bm/inputs/") for job in jobs.values() for s in job["args"]
                if isinstance(s, str) and s.startswith("@bm/inputs/")}
    names = {Path(path).name for path in required}
    require(names == inputs.keys() and len(required) == len(names), "incomplete or ambiguous inputs")
    for name, raw in fixtures().items():
        if name in names:
            require(inputs[name] == hashlib.sha256(raw).hexdigest(), "fixture mismatch: " + name)
    return required


def check(root, inputs, paths):
    result = {}
    for name in sorted(paths):
        path = root / name
        require(path.resolve().is_relative_to(root.resolve()), "path escapes input directory")
        if not path.is_file():
            result[name] = "missing"
        else:
            result[name] = "ok" if digest(path) == inputs[path.name] else "mismatch"
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("--create", action="store_true", help="create a new directory and stop")
    cli.add_argument("--pcm", type=Path, help="optional raw JFK clip, for --create only")
    opts = cli.parse_args()
    if opts.create:
        write(opts.inputs, opts.pcm)
        print("Created fixtures. Supply the external inputs before checking.")
        return
    if opts.pcm:
        cli.error("--pcm requires --create")
    from publish import baseline
    data = baseline()
    inputs = data["manifest"]["inputs"]
    status = check(opts.inputs, inputs, validate(inputs, data["jobs"]))
    for name, state in status.items():
        print(state, name)
    require(status and set(status.values()) == {"ok"}, "inputs missing or changed")


if __name__ == "__main__":
    main()
