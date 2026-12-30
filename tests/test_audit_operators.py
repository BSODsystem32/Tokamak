# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
"""Compare measured graph membership with the independent public registry."""
import argparse
from collections import Counter
from pathlib import Path
import os
import re

from audit_contract import command

ROW = re.compile(r"(?m)^  \[FD64 row\] (\S+) (\w+) single=(\d+) composite=(\d+)$")
TOTAL = re.compile(r"\[FD64 inventory\] registered=(\d+) single=(\d+) composite_only=(\d+) "
                   r"coord=(\d+) meta=(\d+) absent=(\d+)")


def check(listing, log):
    entries = [(name, mode) for name, mode in re.findall(r"(?m)^(\w+)\s+\|\s+(\w+)\s+\|", listing)
               if name != "Operator"]
    registry = dict(entries)
    if not entries or len(entries) != len(registry):
        raise AssertionError("empty or duplicate public registry entry")
    rows = ROW.findall(log)
    if len(rows) != log.count("[FD64 row]") or log.count("[FD64 inventory]") != 1:
        raise AssertionError("malformed or duplicate FD64 records")
    counts = Counter(kind for _, kind, _, _ in rows)
    if len(rows) != len(registry) + 2 or len(set(r[0] for r in rows)) != len(rows):
        raise AssertionError("missing or repeated operator")
    if {r[0] for r in rows} != set(registry) | {"Input", "None"}:
        raise AssertionError("registry identity drift")
    for name, kind, direct, graphs in rows:
        expected = ("meta" if name not in registry else "coord" if registry[name] == "Coord"
                    else "single" if int(direct) else "composite" if int(graphs) else "absent")
        if kind != expected or (kind in ("coord", "meta") and (int(direct) or int(graphs))):
            raise AssertionError(f"incorrect evidence for {name}")
    expected = (len(rows), *(counts[k] for k in ("single", "composite", "coord", "meta", "absent")))
    if TOTAL.findall(log) != [tuple(map(str, expected))] or not all(expected[1:5]):
        raise AssertionError("incorrect inventory total")
    if not re.search(r"\[FD64 row\] RMSNorm single single=1 ", log) or "All 98 operators" in log:
        raise AssertionError("missing direct evidence or inflated summary")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    ext = ".exe" if os.name == "nt" else ""
    listing = command(Path("tkm" + ext).resolve(strict=True), "list-ops")
    log = command(Path("tkm_audit" + ext).resolve(strict=True),
                  "--headless", "--case", "L2.Host.FD64", "--verbose")
    rows = check(listing, log)
    for bad in (ROW.sub("", log, count=1), log.replace("RandShift coord", "RandShift single"),
                log + "  [FD64 row] Conv", log + "  [FD64 inventory] registered=",
                log + ROW.search(log)[0] + "\n",
                log.replace("registered=", "registered=999")):
        try:
            check(listing, bad)
        except AssertionError:
            continue
        raise AssertionError("corrupt inventory accepted")
    try:
        check(listing + "\n" + listing, log)
    except AssertionError:
        pass
    else:
        raise AssertionError("duplicate registry accepted")
    if args.gpu:
        gpu = command(Path("tkm_audit" + ext).resolve(strict=True),
                      "--require-gpu", "--case", "L2.Coord", "--verbose", timeout=300)
        expected = {name for name, kind, *_ in rows if kind == "coord"} | {"RGB", "Mono", "Split"}
        records = re.findall(r"(?m)^  \[L2\.Coord PASS\] (\w+) rng=(\w+) groups=(\d+) max_abs=(\S+)$", gpu)
        if {name for name, *_ in records} != expected or len(records) != len(expected):
            raise AssertionError("coordinate coverage does not match registry")
        rngs = {"RGB": "philox", "Mono": "pcg32", "Split": "xorshift32"}
        for name, rng, groups, error in records:
            if rng != rngs.get(name, "wang") or int(groups) != (2 if name == "Split" else 1):
                raise AssertionError(f"unexpected coordinate fixture for {name}")
            if not 0 <= float(error) <= 3e-4 * int(groups):
                raise AssertionError(f"invalid coordinate error for {name}")
    if args.table:
        print("| Operator | FD64 evidence | Standalone graphs | Composite graphs |")
        print("|---|---|---:|---:|")
        for row in rows:
            print("| " + " | ".join(row) + " |")
    else:
        print(f"Checked {len(rows)} operator inventory rows")
