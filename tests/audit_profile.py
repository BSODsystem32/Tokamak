# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
"""Summarize one complete verbose baseline log. Does not run tests or infer exit status."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

from audit_contract import GPU, HOST, MATH

HEADER = re.compile(r"\(Mode=(Full Hardware GPU|Headless CI \(Compiler\+NVRTC\+FP64\))"
                    r" \| NVRTC=(Default --use_fast_math|Strict IEEE-754) \| Jobs=([1-9]\d*)\)")
ROW = re.compile(r"^\s*\[(PASS|PARTIAL|SKIP)\]\s+\(\s*(\d+\.\d+) ms\)\s+(L\d\S*)\s+")
END = re.compile(r"\[AUDIT RESULT: PASS\] 0 failures across (\d+) case\(s\) in (\d+\.\d+)s!")


def inventory(lines, *, gpu=False, layer1=False, expected=None, filter_name=None):
    """Check measured top-level cases, not individual operator or branch coverage."""
    if expected is None:
        expected = (GPU if gpu else HOST) | (set() if layer1 else MATH)
    filters = []
    header = result = None
    records = {}
    sha = hashlib.sha256()
    for number, raw in enumerate(lines, 1):
        sha.update(raw)
        line = raw.decode("utf-8", errors="replace")
        if "Active Filter:" in line:
            filters.append(line.strip())
        if any(t in line for t in ("[FAIL]", "[ERROR]", "[AUDIT RESULT: FAIL]")):
            raise ValueError(f"filtered or failed audit at line {number}")
        # The target probe can report a coverage gap inside a passing callback.
        if "[L1.40 PARTIAL]" in line:
            raise ValueError(f"incomplete L1.40 target coverage at line {number}")
        if "(Mode=" in line:
            if header or not (header := HEADER.search(line)):
                raise ValueError(f"ambiguous header at line {number}")
        row = ROW.match(line)
        if row:
            status, ms, case = row.groups()
            if not header or result or case in records or not math.isfinite(float(ms)):
                raise ValueError(f"invalid or duplicate row at line {number}")
            records[case] = {"ms": float(ms), "status": status}
        if "[AUDIT RESULT:" in line:
            if result or not (result := END.search(line)):
                raise ValueError(f"ambiguous result at line {number}")
    if filters != ([f"Active Filter: '{filter_name}'"] if filter_name else []):
        raise ValueError("filtered or unexpected audit selection")
    if not header or not result or (header[1] == "Full Hardware GPU") != gpu:
        raise ValueError("missing result or unexpected hardware mode")
    skipped = sum(v["status"] == "SKIP" for v in records.values())
    if set(records) != expected or int(result[1]) != len(records) - skipped:
        raise ValueError(f"unexpected inventory: missing={expected-records.keys()}, extra={records.keys()-expected}")
    seconds = float(result[2])
    if not math.isfinite(seconds):
        raise ValueError("invalid total duration")
    phases = {layer: round(sum(v["ms"] for k, v in records.items() if k.startswith(layer+".")), 1)
              for layer in ("L1", "L2")}
    return dict(schema=1, log_sha256=sha.hexdigest(), mode=header[1], nvrtc=header[2],
                jobs=int(header[3]), audit_seconds=seconds, layer_ms=phases,
                registered=len(records), passed=sum(v["status"] == "PASS" for v in records.values()),
                skipped=skipped, partial=sum(v["status"] == "PARTIAL" for v in records.values()),
                cases=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--gpu", action="store_true", help="expect a hardware inventory")
    parser.add_argument("--layer1", action="store_true", help="expect Layer 1 alone")
    args = parser.parse_args()
    try:
        with args.log.open("rb") as stream:
            print(json.dumps(inventory(stream, gpu=args.gpu, layer1=args.layer1), indent=2, sort_keys=True))
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
