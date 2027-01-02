"""Replay the frozen integration archive without executing any historical code."""
import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import math
from pathlib import Path
import re

from inventory import BASE, DATA, HEAD, require
from paired import classify, estimate
from protocol import digest, read, write
from startup import payload

INDEX = "5efae1cdf980a78c097cfb28835f7d5b2d741711990ac93860dff5123c2135c2"
IMAGES = "93a72e2ef105506e6a5e87f158a7745a2a8be26abc8b363a81719c0bf4a748fb"
RECEIPTS = "43d2d725136f7fb8f8f2c5da9288cc54f23d786aa4d1f3f23b3bae326a99e3b2"


def records(path, checksum=None):
    if checksum:
        require(digest(path) == checksum, f"changed {path.name}")
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def archive(root, index):
    receipts = sorted({r["receipt"] for r in index}, key=lambda p: p.lower().split("/"))
    evidence = hashlib.sha256()
    groups = {}
    for path in receipts:
        require(re.fullmatch(r"benchmarks/[a-zA-Z0-9_-]+/ab\.json", path), "invalid receipt")
        folder = (root / path).parent
        require(folder.resolve().is_relative_to(root.resolve()), "outside archive")
        for p in (folder / "ab.json", folder / "raw.json"):
            evidence.update(p.relative_to(root).as_posix().encode() + b"\0")
            evidence.update(bytes.fromhex(digest(p)))
        rec, raw = read(root / path), read(folder / "raw.json")
        require(datetime.fromisoformat(rec["complete"]) >= datetime.fromisoformat(rec["start"]),
                "incomplete receipt")
        for s, sha in (("A", BASE), ("B", HEAD)):
            build = rec["data"][s]
            require(build["sha"] == build["patch"] == sha and len(build["objects"]) == 20
                    and re.fullmatch("[0-9a-f]{64}", build["exe"]), "inconsistent source or build")
        require(rec["data"]["A"]["source"] == rec["data"]["B"]["source"], "different drivers")
        groups[path] = (rec, raw)
    require(len(groups) == 51 and evidence.hexdigest() == RECEIPTS, "archive drift")
    return groups


def observations(raw, name):
    if isinstance(raw, dict):
        return [(p["order"], p["A"], p["B"]) for p in raw[name]]
    return [(p["order"], p["A"]["results"][name], p["B"]["results"][name]) for p in raw]


def validate(summary, row):
    stats = dict(parent_us=summary["a"], candidate_us=summary["b"], lower_sign=summary["lower"],
                 upper_sign=summary["upper"], delta_percent=summary["delta_pct"],
                 coverage_percent=summary["coverage_pct"], MAD_pp=summary["mad_pp"],
                 AB_median=summary["by_order"]["AB"], BA_median=summary["by_order"]["BA"])
    # Old text exports use up to five decimals for distribution columns.
    require(all(math.isclose(float(row[k]), v, rel_tol=0, abs_tol=5.01e-6)
                for k, v in stats.items()), "raw observations disagree with archived summary")
    require(summary["pairs"] == int(row["pairs"])
            and math.isclose(float(row["limit"]), -3 if row["scope"] == "target" else 2)
            and classify(summary, row["scope"]) == row["decision"], "decision mismatch")


def compare_images(root, reported):
    seen = {}
    for r in records(root / "integrated-qknorm-cache.csv", IMAGES):
        key = ("PR16", r["case"])
        require(key in reported and key not in seen
                and reported[key]["series"] == r["series"], "invalid image association")
        for side in "AB":
            path = root / r[side + "_file"]
            require(path.resolve().is_relative_to(root.resolve()), "outside cache")
            image = payload(path)
            require(image == dict(kind="cubin", bytes=int(r[side + "_image_bytes"]),
                                  sha256=r[side + "_cubin_sha256"]), "changed image")
        same = r["A_cubin_sha256"] == r["B_cubin_sha256"]
        require(int(r["same_image"]) == int(same), "invalid image comparison")
        seen[key] = same
        reported[key]["images"] = dict(same=same, a=r["A_cubin_sha256"], b=r["B_cubin_sha256"])
    require(len(seen) == 181 and sum(seen.values()) == 36, "missing QKNorm evidence")


def replay(root):
    inventory = records(DATA / "coverage.csv")
    previous = {(r["family"], r["workload"]): r for r in inventory}
    require(len(previous) == len(inventory) == 2589, "invalid inventory")
    index = records(root / "integrated.csv", INDEX)
    groups = archive(root, index)
    reported = {}
    for r in index:
        key = r["item"], r["workload"]
        require(key in previous and key not in reported and r["case"] == key[1]
                and previous[key]["scope"] == r["scope"] and r["A_revision"] == BASE
                and r["B_revision"] == HEAD and r["power_profile"] == "performance"
                and r["receipt"] == f"benchmarks/{r['effective']}/ab.json", "identity mismatch")
        rec, raw = groups[r["receipt"]]
        pairs = observations(raw, r["case"])
        # Preserve the historical binary64 division, including borderline 2% cases.
        summary = estimate(pairs, legacy=True)
        validate(summary, r)
        require(previous[key]["baseline_status"] == r["decision"], "coverage mismatch")
        reported[key] = dict(family=key[0], workload=key[1], series=r["effective"],
                             source=rec["data"]["A"]["source"], scope=r["scope"],
                             mode=r["power_profile"], decision=r["decision"], summary=summary,
                             raw_us=pairs)
    require(sum(len(r["raw_us"]) for r in reported.values()) == 9368, "missing pairs")
    compare_images(root, reported)
    missing = [k for k in previous if k not in reported]
    require(all(previous[k]["baseline_status"] == "not_measured" for k in missing), "lost result")
    counts = Counter(r["decision"] for r in reported.values())
    counts["not_measured"] = len(missing)
    require(counts == dict(clear=802, uncertain=66, over=1, not_measured=1720), "unexpected scope")
    return dict(base=BASE, head=HEAD, receipts=RECEIPTS, counts=counts, missing=missing,
                rows=list(reported.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = replay(args.archive)
    if args.out:
        write(args.out, result)
    print(dict(result["counts"]))
