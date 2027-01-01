"""Public Paged KV microbenchmarks with a replayed greedy output control."""

import argparse
import json
from pathlib import Path

from inventory import require
from protocol import finite, positive_int, write
from work import execute, replay


FIELDS = ("batch", "cap", "history", "steps", "pages", "prefix", "int8", "sample")


def check(row, recipe):
    require(all(type(row[k]) is int and row[k] == recipe[k] for k in FIELDS), "wrong case")
    b, n = row["batch"], row["steps"]
    require(b in (1, 4, 8) and positive_int(n) and row["warmup"] == 4
            and row["history"] + n + 4 <= row["cap"], "invalid history")
    require(positive_int(row["sm"]) and row["boundary_checked"] is True
            and row["greedy_checked"] == b * (n + 4) and row["tokens"] == b*n, "incomplete run")
    require(0 < row["used"] <= row["pages"] and row["free"] + row["used"] == row["pages"],
            "page accounting")
    require(0 <= row["cached"] <= b * row["history"] and (row["prefix"] or not row["cached"]),
            "prefix accounting")
    if row["prefix"] and b > 1 and row["history"] > 16:
        require(row["cached"] > 0, "prefix reuse not exercised")
    require(all(finite(row[k]) and row[k] > 0 for k in ("ms", "norm")), "bad timing or logits")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--exe", type=Path)
    for key, value in dict(batch=8, cap=256, history=64, steps=64, pages=256).items():
        ap.add_argument("--" + key, type=int, default=value)
    for key in ("prefix", "int8", "sample"):
        ap.add_argument("--" + key, action="store_true")
    o = ap.parse_args()
    if o.exe:
        spec = {k: int(getattr(o, k)) for k in FIELDS}
        execute(o.folder, o.exe, list(spec.values()), spec)
    row, spec, _ = replay(o.folder)
    check(row, spec)
    if o.exe:
        write(o.folder / "result.json", row)
    print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()
