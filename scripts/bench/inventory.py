"""Validate the immutable reference sets before joining any new measurements."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "benchmarks"
VERSION = 1
BASE = "d86ed253ad5e088f4dcd7e2e25588a4ef6314b9f"
HEAD = "dab739b175f1c22fd905a3c8d47b953eb1cfa974"
SOURCE_HASH = "e9a7d7380817ba5ff08a160541e9a35db3afe67283d6573f7e92bbf27753d39a"
COVERAGE_HASH = "e7d449e1daaff41b9072d0512444624e183d6f204f5dd44c1617bd1738f434a0"
REQUIREMENTS = dict(entry=30, recipe=44, external=57, historical=22, functional=2)
STATUS = dict(clear=802, uncertain=66, over=1, not_measured=1720)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        require(reader.fieldnames == columns.split(), f"{path.name}: unexpected columns")
        for row in reader:
            require(None not in row and None not in row.values(),
                    f"{path.name}:{reader.line_num}: malformed row")
            yield row


def text_hash(path):
    # Git may have checked out either LF or CRLF.
    digest = hashlib.sha256()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            digest.update(line.encode("utf-8"))
    return digest.hexdigest()


def history(path, source):
    require(text_hash(source) == SOURCE_HASH, "wrong historical document or revision")
    result = {}
    names = set()
    for row in read_csv(path, "group first last requirement owners"):
        name = row["group"]
        require(re.fullmatch(r"[a-z0-9-]+", name) and name not in names, f"bad group {name}")
        names.add(name)
        require(re.fullmatch(r"BM(?:0[1-9]|1[0-9])(?: BM(?:0[1-9]|1[0-9]))*", row["owners"]),
                f"{name}: missing or invalid owner")
        first, last = int(row["first"]), int(row["last"])
        require(1 <= first <= last <= 308, f"{name}: invalid source range")
        for number in range(first, last + 1):
            require(number not in result, f"overlap at L{number}")
            result[number] = dict(id=f"legacy-{number:03}", group=name,
                                  requirement=row["requirement"], owners=row["owners"].split())
    # Independently enumerate the actual table bodies and the four console rows.
    expected = set(range(19, 23))
    in_table = False
    with source.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.startswith("|"):
                in_table = False
            elif re.match(r"^\|\s*:?-{2,}", line):
                in_table = True
            elif in_table:
                expected.add(number)
    require(result.keys() == expected, f"unmatched source rows {result.keys() ^ expected}")
    require(Counter(r["requirement"] for r in result.values()) == REQUIREMENTS,
            "historical requirements changed")
    return result


def coverage(path):
    points = {}
    for row in read_csv(path, "family workload scope baseline_status"):
        key = row["family"], row["workload"]
        require(all(key) and key not in points, f"invalid or repeated point {key}")
        require(row["scope"] in {"protected", "target"}, f"invalid scope at {key}")
        require(row["baseline_status"] in STATUS, f"unknown observation at {key}")
        points[key] = row
    require(Counter(r["baseline_status"] for r in points.values()) == STATUS,
            "unexpected coverage totals")
    require(text_hash(path) == COVERAGE_HASH, "wrong comparison set")
    return points


def models(path):
    result = {}
    for row in read_csv(path, "model revision filename bytes sha256"):
        name, rev, file = row["model"], row["revision"], row["filename"]
        require(re.fullmatch(r"[\w-]+/[\w.-]+", name) and re.fullmatch("[0-9a-f]{40}", rev),
                f"invalid snapshot {name}")
        require(re.fullmatch(r"[\w.-]+(?:/[\w.-]+)*", file)
                and not {".", ".."}.intersection(file.split("/"))
                and PurePosixPath(file).suffix in {".json", ".txt", ".safetensors", ".gguf"},
                f"invalid asset path {file}")
        entry = result.setdefault(name, {"revision": rev, "files": {}})
        size = int(row["bytes"])
        require(rev == entry["revision"] and file not in entry["files"] and size > 0,
                f"inconsistent asset {name}/{file}")
        if row["sha256"] or file.endswith((".safetensors", ".gguf")):
            require(re.fullmatch("[0-9a-f]{64}", row["sha256"]), f"missing digest {file}")
        entry["files"][file] = {"bytes": size, "sha256": row["sha256"] or None}
    for name, entry in result.items():
        files = entry["files"]
        if not any(f.endswith(".gguf") for f in files):
            require(any(f.endswith(".safetensors") for f in files), f"{name}: missing weights")
            if "unet/config.json" not in files:
                require({"config.json", "tokenizer.json"} <= files.keys(), f"{name}: missing config")
        entry["bytes"] = sum(v["bytes"] for v in files.values())
    require(result, "empty asset catalog")
    return result


def inventory():
    source = ROOT / "docs" / "BENCHMARKS-14.4.md"
    return {"schema": VERSION, "reference": BASE, "candidate": HEAD,
            "history": history(DATA / "history.csv", source),
            "points": list(coverage(DATA / "coverage.csv").values()),
            "assets": models(DATA / "models.csv")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit the complete inventory")
    args = parser.parse_args()
    info = inventory()
    if args.json:
        print(json.dumps(info, sort_keys=True))
    else:
        print(f"{len(info['history'])} historical rows, {len(info['points'])} reference points,"
              f" {len(info['assets'])} candidate model snapshots")
        print("Reference status:", dict(Counter(r["baseline_status"] for r in info["points"])))
