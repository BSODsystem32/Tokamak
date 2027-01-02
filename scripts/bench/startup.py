"""Measure process restarts, edits and first/steady execution with isolated caches."""
import argparse
import hashlib
import math
import os
from pathlib import Path
import re
import struct

from inventory import require
from pairs import invoke
from protocol import digest, finite, parse, read, write


PROGRAMS = ("basic", "norm", "gdn", "hook", "mix", "state", "fluid")
# (process name, cache directory, Tokamak off, CUDA off, source versions, expected TKM misses)
CASES = (
    ("cold", "persistent", 0, 0, "1", "1"),
    ("restart", "persistent", 0, 0, "1", "0"),
    ("edit", "persistent", 0, 0, "2", "1"),
    ("edited-restart", "persistent", 0, 0, "2", "0"),
    ("tkm-off", "driver", 1, 0, "1", "1"),
    ("tkm-off-restart", "driver", 1, 0, "1", "1"),
    ("both-off", "disabled", 1, 1, "1", "1"),
    ("cuda-off", "tkm", 0, 1, "1", "1"),
    ("cuda-off-restart", "tkm", 0, 1, "1", "0"),
    ("resident", "resident", 0, 0, "1" + "2"*10, "11" + "0"*9),
)


def model(program, version):
    require(program in PROGRAMS and version in ("1", "2"), "invalid source")
    factor = version + ".0"
    body = "input: 1x9x64\nflow:\n"
    if program in ("basic", "norm"):
        suffix = "" if program == "basic" else " -> FC(64) -> RMSNorm"
        return f"defop PhaseScale(x) = x * {factor}\n{body}  x: PhaseScale{suffix}\n"
    gdn = "  s: GatedDeltaNet(heads=1, d=64, decay=SameDecay)\n"
    if program == "gdn":
        return f"defop SameDecay(a) = sigmoid(a * {factor})\n{body}{gdn}"
    gqa = ("  a: { q: FC(64), k: FC(64), v: FC(64) } -> "
           "GQA(q=1, kv=1, d=64, causal=false, score=PhaseScale)\n")
    scale = factor if program in ("hook", "mix") else "2.0"
    prefix = f"defop PhaseScale(s) = s * {scale}\n"
    if program == "hook":
        return prefix + body + "  p: RMSNorm\n" + gqa
    step = "0.5" if program == "mix" else factor if program == "fluid" else "1.0"
    decay = "a" if program == "mix" else "a * " + (factor if program == "state" else "1.0")
    prefix += f"defop TinyStep(x) = x * {step}\ndefop SameDecay(a) = sigmoid({decay})\n"
    return prefix + body + "  u: SiLU -> FC(64) -> RMSNorm -> FC(64) -> TinyStep -> FC(64)\n" + gqa + gdn


def payload(path):
    """Validate the v1 header and return the identity of the image after the header."""
    header = struct.Struct("<IIIIQ32s")
    with path.open("rb") as f:
        buf = f.read(header.size)
        require(len(buf) == header.size, "short header")
        magic, version, cubin, _, length, checksum = header.unpack(buf)
        require((magic, version) == (0x544A4954, 1) and cubin in (0, 1), "wrong header")
        require(0 < length <= 256 << 20 and path.stat().st_size == length + header.size,
                "invalid image size")
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
        require(checksum == h.digest(), "invalid image checksum")
    return dict(kind="cubin" if cubin else "ptx", bytes=length, sha256=h.hexdigest())


def images(folder):
    return {p.name: payload(p) for p in sorted(folder.glob("*.tkmjit"))}


def validate(row, miss, cpu, count):
    require(row["cpu"] == cpu and row["warmup"] == 3 and row["iterations"] == count, "wrong run")
    for name in ("context_ms", "parse_ms", "plan_ms", "codegen_ms", "ignite_ms", "ready_ms",
                 "load_ms", "first_ms", "steady_ms", "output_l2_sq", "dx_l2_sq"):
        require(finite(row[name]) and row[name] > 0, "invalid " + name)
    for name in ("hits", "misses", "load_calls", "compile_calls"):
        require(type(row[name]) is int and row[name] >= 0, "bad counter")
    require(row["hits"] == 1-miss and row["misses"] == miss and row["load_calls"] == 1,
            "cache or load counters disagree")
    require(finite(row["compile_ms"]) and row["compile_ms"] >= 0, "invalid compile clock")
    require((row["compile_calls"] > 0 and row["compile_ms"] > 0) if miss
            else (row["compile_calls"] == 0 and row["compile_ms"] == 0), "compile mismatch")
    stages = sum(row[s + "_ms"] for s in ("parse", "plan", "codegen", "ignite"))
    require(row["compile_ms"] + row["load_ms"] <= row["ignite_ms"] + 1e-6
            and stages <= row["ready_ms"] + 1e-6, "double-counted or inconsistent phases")


def policies(root, group, off, cuda):
    root = root / "cache"
    return dict(TKM_CACHE_DIR=str(root / group / "tokamak"), CUDA_CACHE_PATH=str(root / group / "cuda"),
                TKM_NO_CACHE=str(off), CUDA_CACHE_DISABLE=str(cuda))


def argv(root, plan, versions):
    return [plan["exe"], str(plan["cpu"]), str(plan["iterations"]),
            *(str(root / (v + ".tkm")) for v in versions)]


def collect(root, exe, program, cpu, count):
    require(1 <= count <= 10000, "invalid repeat count")
    exe = exe.resolve(strict=True)
    build = read(exe.with_name("build.json"))
    require(build["executable"] == digest(exe) and build["exit_code"] == 0 and
            {"startup.cu", "tkm_nvrtc.cu"} <= {Path(k).name for k in build["files"]}, "wrong build")
    root.mkdir(parents=True, exist_ok=False)
    plan = dict(version=1, root=str(root), exe=str(exe), build=build,
                program=program, cpu=cpu, iterations=count, adapter=digest(Path(__file__)))
    write(root / "plan.json", plan)
    for v in "12":
        (root / (v + ".tkm")).write_bytes(model(program, v).encode("ascii"))
    for name, group, off, cuda, versions, misses in CASES:
        cache = policies(root, group, off, cuda)
        for key in ("TKM_CACHE_DIR", "CUDA_CACHE_PATH"):
            Path(cache[key]).mkdir(parents=True, exist_ok=True)
        folder = Path(cache["TKM_CACHE_DIR"])
        before = images(folder)
        dest = root / name
        require(build["executable"] == digest(exe), "changed executable")
        invoke(dest, argv(root, plan, versions), dict(os.environ, **cache), 600)
        write(dest / "images.json", dict(before=before, after=images(folder)))
        require(build["executable"] == digest(exe), "changed executable")
    write(root / "complete.json", {p: digest(root / p) for p in files()})


def files():
    yield from ("plan.json", "1.tkm", "2.tkm")
    for name, *_ in CASES:
        for p in ("stdout.log", "stderr.log", "process.json", "images.json", "tensors.f32"):
            yield name + "/" + p


def tensors(path, count):
    block = struct.Struct("<1152f")
    require(path.stat().st_size == block.size * count, "missing output or gradient")
    with path.open("rb") as f:
        for _ in range(count):
            raw = f.read(block.size)
            values = block.unpack(raw)
            require(all(map(math.isfinite, values)), "non-finite tensor")
            yield (hashlib.sha256(raw).hexdigest(),
                   sum(v*v for v in values[:576]), sum(v*v for v in values[576:]))


def replay(root):
    require(read(root / "complete.json") == {p: digest(root / p) for p in files()}, "changed archive")
    plan = read(root / "plan.json")
    require(plan["version"] == 1 and plan["build"]["exit_code"] == 0 and
            re.fullmatch("[0-9a-f]{40}", plan["build"]["revision"]), "invalid build")
    for v in "12":
        require((root / (v + ".tkm")).read_bytes() == model(plan["program"], v).encode("ascii"),
                "different workload")
    original = Path(plan["root"])
    previous, hashes, results = {}, {}, []
    hardware, last = None, 0
    for name, group, off, cuda, versions, misses in CASES:
        folder = root / name
        proc = read(folder / "process.json")
        require(type(proc["exit_code"]) is int and proc["exit_code"] == 0
                and proc["argv"] == argv(original, plan, versions)
                and proc["cache"] == policies(original, group, off, cuda)
                and last <= proc["start_ns"] < proc["end_ns"], "worker failure or policy mismatch")
        last = proc["end_ns"]
        images_now = read(folder / "images.json")
        before, after = images_now["before"], images_now["after"]
        require(before == previous.get(group, {}) and before.items() <= after.items()
                and len(after) == len(before) + (0 if off else misses.count("1")), "cache inventory drift")
        previous[group] = after
        with (folder / "stdout.log").open(encoding="utf-8", errors="replace") as f:
            rows = [parse(s[7:]) for s in f if s.startswith("@bench ")]
        require(len(rows) == len(versions), "incomplete worker")
        data = tensors(folder / "tensors.f32", len(rows))
        for i, (row, version, miss, (h, y, dx)) in enumerate(zip(rows, versions, misses, data)):
            validate(row, int(miss), plan["cpu"], plan["iterations"])
            current = row["sm"], row["driver"], row["nvrtc"]
            hardware = current if hardware is None else hardware
            require(current == hardware and str(row["sm"]) == plan["build"]["sm"].rstrip("af"),
                    "different device or runtime")
            require(hashes.setdefault(version, h) == h, "different output or gradient")
            require(math.isclose(y, row["output_l2_sq"], rel_tol=1e-9)
                    and math.isclose(dx, row["dx_l2_sq"], rel_tol=1e-9), "bad tensor digest")
            results.append(dict(row, process=name, invocation=i, source_version=version,
                                tensor_sha256=h, per_forward_ms=row["steady_ms"]/row["iterations"]))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--program", choices=PROGRAMS, default="gdn")
    parser.add_argument("--cpu", type=int, default=-1)
    parser.add_argument("--steps", type=int, default=25)
    args = parser.parse_args()
    root = args.directory.resolve()
    if args.exe:
        collect(root, args.exe, args.program, args.cpu, args.steps)
    for result in replay(root):
        print("{process} {invocation} hits={hits} misses={misses} ready={ready_ms:.5g} ms "
              "first={first_ms:.5g} ms steady={per_forward_ms:.5g} ms".format(**result))


if __name__ == "__main__":
    main()
