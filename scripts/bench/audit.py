"""Run or replay the complete three-case GPU audit benchmark."""

import argparse
import json
from pathlib import Path
import re
import subprocess

from inventory import require
from protocol import digest, finite, parse, read, write


# case, input, warmups, iterations, columns, maximum permitted error
MEL = ("L1.23", "chirp", 1, 1, 1, 1e-4)
DOWN = ("L1.23b", "nonzero", 1, 60, 2, 1e-2)
QW = ("L1.23b", "nonzero", 1, 40, 2, 1e-2)
FA = ("L1.23c", "zero+nonzero-control", 3, 20, 4, 5e-3)
EXPECTED = {
    "480000x3000x128": MEL,
    "w128-4864x896": DOWN,
    "w128-8960x1536": DOWN,
    "qw-896x151936": QW,
    "qw-1536x151936": QW,
    "qw-896x9728": QW,
    "B2 S512  H12/4 HD64  FP16": FA,
    "B2 S512  H12/4 HD128 FP16": FA,
    "B2 S1024 H8/2  HD128 BF16": FA[:-1] + (2.5e-2,),
}


def check(output, exit_code):
    require(type(exit_code) is int and exit_code == 0, "benchmark failed")
    require("Mode=Full Hardware GPU" in output, "GPU execution required")
    require(not re.search(r"\[(SKIP|PARTIAL|FAIL|ERROR)\]|\[Coverage\]", output),
            "incomplete benchmark")
    summaries = re.findall(r"(?m)^>>> \[AUDIT RESULT: ([A-Z]+)\] (.*)$", output)
    require(len(summaries) == 1 and summaries[0][0] == "PASS"
            and summaries[0][1].startswith("0 failures across 3 case(s) in "),
            "missing or incomplete summary")
    data = {}
    for line in output.splitlines():
        if not line.startswith("TKM_BENCH "):
            continue
        row = parse(line.removeprefix("TKM_BENCH "))
        shape = row["shape"]
        require(shape in EXPECTED and shape not in data, "unknown or duplicated shape")
        case, source, warmup, iterations, columns, tol = EXPECTED[shape]
        require(type(row["version"]) is int and row["version"] == 1 and row["case"] == case
                and row["input"] == source and row["verified"] is True, "wrong input or control")
        require(type(row["iterations"]) is int and row["iterations"] == iterations
                and type(row["warmup"]) is int and row["warmup"] == warmup, "wrong denominator")
        times = row["event_ms"]
        require(isinstance(times, list) and len(times) == columns
                and all(finite(t) and t > 0 for t in times), "invalid event timing")
        error = row["max_error"]
        require(finite(error) and 0 <= error <= tol, "numerical error exceeds threshold")
        data[shape] = row
    require(data.keys() == EXPECTED.keys(), "missing benchmark shapes")
    return data


def run(exe, root):
    root.mkdir(parents=True, exist_ok=False)
    cmd = [str(exe.resolve(strict=True)), "--benchmark", "--fail-on-skip", "--verbose"]
    path = root / "audit.log"
    record = dict(argv=cmd, sha256=digest(exe), exit_code=None)
    try:
        with path.open("xb") as log:
            record["exit_code"] = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                                                  timeout=600, check=False).returncode
        require(record["sha256"] == digest(exe), "executable changed")
        record["log_sha256"] = digest(path)
    finally:
        write(root / "process.json", record)


def replay(root):
    record = read(root / "process.json")
    path = root / "audit.log"
    require(record["log_sha256"] == digest(path), "changed log")
    return check(path.read_text(encoding="utf8"), record["exit_code"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--exe", type=Path, help="collect a new run before replay")
    args = parser.parse_args()
    if args.exe:
        run(args.exe, args.directory)
    print(json.dumps(replay(args.directory), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
