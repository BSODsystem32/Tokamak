"""Offline job-seconds from one GitHub Actions run and all jobs of its attempt."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import re

from inventory import require
from protocol import digest, read, write


def stamp(raw):
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    require(dt.utcoffset() is not None, "need an offset-aware time")
    return dt.astimezone(timezone.utc)


def summarize(run, pages):
    sha, attempt = run["head_sha"], run["run_attempt"]
    require(re.fullmatch("[0-9a-f]{40}", sha) and type(attempt) is int and attempt > 0
            and run["status"] == "completed" and run["conclusion"], "incomplete workflow")
    require(pages and pages[0]["total_count"] > 0, "missing jobs")
    jobs = [j for page in pages for j in page["jobs"]]
    require(all(p["total_count"] == len(jobs) for p in pages)
            and len({j["id"] for j in jobs}) == len(jobs), "incomplete or duplicate job pages")
    # Reruns can include long gaps after the original event. Do not count those as queue time.
    start = stamp(run["created_at" if attempt == 1 else "run_started_at"])
    active, rows = [], []
    for j in jobs:
        require(j["run_id"] == run["id"] and j["head_sha"] == sha and j["run_attempt"] == attempt,
                "mixed runs, revisions or attempts")
        status = j["conclusion"]
        require(j["status"] == "completed" and status, "unfinished job")
        row = dict(name=j["name"], id=j["id"], conclusion=status, seconds=None)
        if status != "skipped":
            a, b = stamp(j["started_at"]), stamp(j["completed_at"])
            require(start <= a <= b, "invalid job interval")
            row["seconds"] = (b - a).total_seconds()
            active.append((a, b))
        rows.append(row)
    require(active, "no measured jobs")
    return dict(name=run["name"], event=run["event"], sha=sha, id=run["id"], attempt=attempt,
                conclusion=run["conclusion"], jobs=rows, from_utc=start.isoformat(),
                from_event=attempt == 1, to_utc=max(b for _, b in active).isoformat(),
                seconds_to_last_job=(max(b for _, b in active) - start).total_seconds(),
                job_seconds=sum((b - a).total_seconds() for a, b in active))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("jobs", type=Path, nargs="+")
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    result = summarize(read(args.run), [read(p) for p in args.jobs])
    result["sources"] = [digest(p) for p in [args.run, *args.jobs]]
    write(args.out, result)
    print(result["name"], result["conclusion"], result["seconds_to_last_job"], result["job_seconds"])
