"""Create the same checked community report from either shell."""
import argparse
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from inventory import require
from protocol import digest, doctor, read, suite, timings, write


def resolve_binary(value):
    candidate = Path(value)
    if not candidate.is_file() and value == candidate.name:
        found = shutil.which(value)
        if found:
            candidate = Path(found)
    require(candidate.is_file(), f"tkm executable not found: {value}")
    return candidate.resolve()


def cell(value):
    return str(value).replace("|", r"\|").replace("`", "'")


def collect(binary, folder):
    exe = resolve_binary(binary)
    signature = digest(exe)
    env = os.environ.copy()
    env["CUDA_CACHE_DISABLE"] = env.get("CUDA_CACHE_DISABLE") or "1"
    require(env["CUDA_CACHE_DISABLE"] in {"0", "1"}, "invalid CUDA_CACHE_DISABLE")
    # Every report starts with private, empty compiler caches.
    for key in ("TKM_CACHE_DIR", "CUDA_CACHE_PATH"):
        path = folder / key
        path.mkdir()
        env[key] = str(path)
    options = {k: env.get(k) for k in
               ("TKM_CACHE_DIR", "CUDA_CACHE_PATH", "CUDA_CACHE_DISABLE", "TKM_NO_CACHE")}
    write(folder / "executable.json", dict(path=str(exe), sha256=signature, cache=options))

    def run(command, *args):
        require(digest(exe) == signature, "executable changed between commands")
        argv = [str(exe), command, *map(str, args)]
        with (folder / (command + ".out")).open("xb") as out, \
                (folder / (command + ".err")).open("xb") as err:
            proc = subprocess.run(argv, cwd=folder, env=env, stdout=out, stderr=err,
                                  check=False, timeout=600)
        write(folder / (command + ".json"), dict(argv=argv, exit_code=proc.returncode))
        require(proc.returncode == 0, f"{command} exited with {proc.returncode}")

    run("doctor", "--json")
    meta = doctor(read(folder / "doctor.out"))
    require(type(meta.get("cache_enabled")) is bool, "missing cache state")
    run("bench", "--timing-json", folder / "timing.json")
    require(digest(exe) == signature, "executable changed while measuring")
    rows = timings(read(folder / "timing.json"), suite())
    os_name = platform.system() + " " + platform.release() + " " + platform.machine()
    cache = "enabled" if meta["cache_enabled"] else "disabled"
    fields = [
        ("Tokamak Version", meta["version"]),
        ("Executable SHA-256", signature),
        ("GPU", f"{meta['gpu_name']} (sm_{meta['sm_major']}{meta['sm_minor']}, "
                f"{meta['sm_count']} SMs, {meta['vram_total_mb']} MiB VRAM)"),
        ("CUDA Driver / NVRTC", f"{meta['cuda_driver_version']} / {meta['nvrtc_version']}"),
        ("OS / Host", os_name),
        ("Cache", f"private directories, Tokamak {cache}, CUDA_CACHE_DISABLE={env['CUDA_CACHE_DISABLE']}"),
        ("Timing", "tokamak.timing.v1, synchronized steps, one warmup"),
    ]
    lines = ["### Tokamak Community Benchmark Report", "", "| Field | Value |", "| --- | --- |"]
    lines.extend(f"| {key} | {cell(value)} |" for key, value in fields)
    lines += ["", "| Architecture | Batch | Steps | Groups | Arena MiB | ms/step | Samples/s |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key in suite():
        row = rows[key]
        lines.append(f"| {key} | {row['batch']} | {row['steps']} | {row['groups']} | "
                     f"{row['arena_bytes'] / 1048576:.2f} | {row['ms_per_step']:.6g} | "
                     f"{row['samples_per_second']:.6g} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--evidence", type=Path, help="new private output directory")
    args = parser.parse_args()
    try:
        if args.evidence:
            folder = args.evidence.resolve()
            folder.mkdir(parents=True, exist_ok=False)
            print(collect(args.binary, folder))
        else:
            with tempfile.TemporaryDirectory() as folder:
                print(collect(args.binary, Path(folder).resolve()))
        return 0
    except (ValueError, OSError, KeyError, TypeError, OverflowError, subprocess.TimeoutExpired) as err:
        print(f"Benchmark report failed: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
