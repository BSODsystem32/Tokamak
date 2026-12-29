"""Time sequential CI phases across steps without wrapping the commands under test."""
import argparse
import json
import os
import platform
import re
import subprocess
import time
from pathlib import Path


def cpu_description(cpuinfo=Path("/proc/cpuinfo")):
    """Record the processor family without a host name or machine identifier."""
    if platform.system() == "Linux":
        try:
            with cpuinfo.open(encoding="utf-8", errors="replace") as data:
                for line in data:
                    name, _, model = line.partition(":")
                    if name.strip() == "model name" and model.strip():
                        return " ".join(model.split())
        except OSError:
            pass
    return " ".join(platform.processor().split()) or "unavailable"


def compiler_version(root):
    if not root:
        return "unavailable"
    exe = Path(root) / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")
    try:
        text = subprocess.check_output([str(exe), "--version"], timeout=10, text=True)
    except (OSError, subprocess.SubprocessError):
        return "unavailable"
    match = re.search(r"\bV(\d+\.\d+\.\d+)\b", text)
    return match[1] if match else "unavailable"


def summary(events, end, status, cache_hit, version, source=""):
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    restored = "exact hit" if cache_hit == "true" else "no exact hit"
    if source:
        restored += f" ({source})"
    lines = [
        f"### {platform.system()} {platform.machine()} / {cpus} CPUs / nvcc {version}",
        f"Runner CPU: {cpu_description()}",
        "",
        f"CUDA cache: {restored}. Job status before summary: {status}.",
        "", "| Phase | Elapsed (s) |", "| --- | ---: |",
    ]
    for i, (label, start) in enumerate(events):
        stop = events[i + 1][1] if i + 1 < len(events) else end
        if stop < start:
            raise ValueError("CI phase clock moved backwards")
        lines.append(f"| {label} | {(stop - start) / 1e9:.2f} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("begin", "phase", "report"))
    parser.add_argument("label", nargs="?")
    args = parser.parse_args()
    path = Path(os.environ["RUNNER_TEMP"]) / "tokamak-ci-timing.jsonl"
    now = time.monotonic_ns()
    if args.action != "report":
        if not args.label or not re.fullmatch(r"[\w +/().-]+", args.label):
            parser.error("expected a phase name")
        with path.open("w" if args.action == "begin" else "a", encoding="utf-8") as out:
            print(json.dumps([args.label, now]), file=out)
        print(f"[CI] {args.label}")
        return

    # A failed job may have reached only part of its normal sequence.
    with path.open(encoding="utf-8") as inp:
        events = [json.loads(line) for line in inp]
    report = summary(events, now, os.getenv("CI_JOB_STATUS", "unknown"),
                     os.getenv("CI_CUDA_CACHE_HIT", ""),
                     compiler_version(os.getenv("CUDA_HOME") or os.getenv("CUDA_PATH")),
                     os.getenv("CI_CUDA_SOURCE", ""))
    print(report, end="")
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as out:
        out.write(report)


if __name__ == "__main__":
    main()
