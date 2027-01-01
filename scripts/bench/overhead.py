"""Six interleaved control/sampling pairs with one fixed GPU benchmark suite."""

import argparse
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from inventory import require
from pairs import environment
from protocol import digest, read, suite, timings, write
from telemetry import capture


def summarize(root):
    plan = read(root / "plan.json")
    result = read(root / "complete.json")
    require(result["plan"] == digest(root / "plan.json") and plan["pairs"] == 6
            and plan["order"] == ["AB", "BA"] * 3 and plan["cache"] == "isolated",
            "changed sampling plan")
    changes = {key: [] for key in [*suite(), "suite"]}
    for i in range(6):
        pair = {}
        order = "AB" if i % 2 == 0 else "BA"
        before = None
        for side in order:
            folder = root / f"{i}-{side}"
            for file in ("timing.json", "trace/telemetry.json"):
                require(digest(folder / file) == result[folder.name][file], "changed evidence")
            receipt = read(folder / "trace/telemetry.json")
            require(type(receipt["exit_code"]) is int and receipt["exit_code"] == 0
                    and not receipt["errors"] and receipt["gpu_index"] == plan["gpu"]
                    and receipt["control"] is (side == "A") and receipt["period"] == plan["period"]
                    and receipt["samples_sha256"] == digest(folder / "trace/samples.jsonl"),
                    "invalid sampling receipt")
            require(receipt["start_ns"] < receipt["end_ns"] and
                    (before is None or before <= receipt["start_ns"]), "invalid order")
            before = receipt["end_ns"]
            if side == "B":
                require(receipt["samples"] > 0 and receipt["providers"], "no sampler")
            rows = timings(read(folder / "timing.json"), suite())
            pair[side] = {k: v["elapsed_ms"] for k, v in rows.items()}
            pair[side]["suite"] = sum(pair[side].values())
        for key in changes:
            changes[key].append(100 * (pair["B"][key] / pair["A"][key] - 1))
    for key, values in changes.items():
        print(f"{key} n=6 median={median(values):+.3f}% "
              f"range=[{min(values):+.3f}%, {max(values):+.3f}%]")
    return changes


def collect(root, exe, period, index):
    exe = exe.resolve(strict=True)
    root.mkdir(parents=True, exist_ok=False)
    binary = digest(exe)
    write(root / "plan.json", dict(binary=binary, period=period, gpu=index, pairs=6,
                                   order=["AB", "BA"] * 3, cache="isolated"))
    result = dict(plan=digest(root / "plan.json"))
    for i in range(6):
        for side in ("AB" if i % 2 == 0 else "BA"):
            folder = root / f"{i}-{side}"
            env = environment(folder / "cache", "isolated")
            command = [str(exe), "bench", "--timing-json", "timing.json"]
            opts = SimpleNamespace(out=folder / "trace", control=side == "A",
                                   command=command, period=period, gpu_index=index)
            require(digest(exe) == binary, "executable changed")
            with (folder / "child.log").open("xb") as log:
                status = capture(opts, cwd=folder, env=env, stdout=log, stderr=log, timeout=600)
            require(status == 0 and digest(exe) == binary, "benchmark or telemetry failure")
            timings(read(folder / "timing.json"), suite())
            result[folder.name] = {p: digest(folder / p)
                                   for p in ("timing.json", "trace/telemetry.json")}
    write(root / "complete.json", result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--exe", type=Path, help="omit to replay")
    ap.add_argument("--period", type=float, default=0.25)
    ap.add_argument("--gpu-index", type=int, default=0)
    args = ap.parse_args()
    if args.exe:
        collect(args.directory.resolve(), args.exe, args.period, args.gpu_index)
    summarize(args.directory)
