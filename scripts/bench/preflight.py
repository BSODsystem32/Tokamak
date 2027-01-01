"""Offline checks for a batch of local models. This module never downloads files."""
import argparse
import json
import shutil
from pathlib import Path

from inventory import DATA, models, require
from protocol import digest, read


def capacity(free, additional):
    # Include simultaneously live worktrees, weights and temporary files in additional.
    for value in (free, additional):
        require(type(value) is int and value >= 0, "invalid byte estimate")
    return free * 5 >= additional * 6


def inspect(directory, entry, free, scratch, authorized=True):
    require(type(scratch) is int and scratch >= 0, "invalid working set")
    if not authorized:
        return {"status": "blocked", "reason": "additional authorization required"}
    paths = {name: directory / name for name in entry["files"]}
    missing = [name for name, path in paths.items() if not path.is_file()]
    required = scratch + sum(entry["files"][name]["bytes"] for name in missing)
    if not capacity(free, required):
        return {"status": "blocked", "reason": "insufficient space",
                "free_bytes": free, "additional_bytes": required}
    if missing:
        return {"status": "blocked", "reason": "missing files", "missing": missing}
    hashes = {}
    for name, path in paths.items():
        spec = entry["files"][name]
        require(path.stat().st_size == spec["bytes"], f"size mismatch for {name}")
        hashes[name] = digest(path)
        require(not spec["sha256"] or spec["sha256"] == hashes[name],
                f"hash mismatch for {name}")
        if name.endswith(".json"):
            obj = read(path)
            if name.endswith(".safetensors.index.json"):
                shards = {p for p in paths if p.endswith(".safetensors")}
                require(set(obj["weight_map"].values()) == shards, "shard index mismatch")
    return {"status": "ready", "revision": entry["revision"], "sha256": hashes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing publisher model basenames")
    parser.add_argument("--model", action="append", help="full publisher/model name, repeatable")
    parser.add_argument("--scratch-bytes", type=int, required=True)
    args = parser.parse_args()
    require(args.scratch_bytes >= 0, "negative size")
    entries = models(DATA / "models.csv")
    results = {}
    for name in args.model or entries:
        require(name in entries and name not in results, "unknown or repeated model")
        try:
            results[name] = inspect(args.root / name.split("/")[1], entries[name],
                                    shutil.disk_usage(args.root).free, args.scratch_bytes)
        except (ValueError, KeyError, TypeError, OSError) as error:
            results[name] = {"status": "error", "reason": str(error)}
    print(json.dumps(results, sort_keys=True, indent=2))
    statuses = {v["status"] for v in results.values()}
    return 1 if "error" in statuses else 2 if "blocked" in statuses else 0


if __name__ == "__main__":
    raise SystemExit(main())
