"""Run one native workload in a fresh directory. Keep receipts on all paths."""

from pathlib import Path
import subprocess
import time

from inventory import require
from pairs import CACHE_KEYS, environment
from protocol import digest, parse, read, write


def execute(folder, exe, args, description, assets=(), timeout=900, outputs=()):
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    exe = exe.resolve(strict=True)
    build = exe.with_name("build.json")
    env = environment(folder / "cache", "isolated")
    files = [exe, *assets]
    if build.is_file():
        files.append(build)
        require(read(build)["executable"] == digest(exe), "wrong executable")
    require(len(set(outputs)) == len(outputs) and
            all(Path(s).name == s and s not in ("", ".", "..") for s in outputs),
            "expected a local output file")
    plan = dict(version=1, outputs=list(outputs), argv=[str(exe), *map(str, args)], recipe=description,
                assets={str(p): digest(p) for p in files},
                cache={k: env[k] for k in CACHE_KEYS})
    write(folder / "plan.json", plan)
    evidence = dict(plan=digest(folder / "plan.json"), exit_code=None)
    try:
        with (folder / "stdout.log").open("xb") as out, (folder / "stderr.log").open("xb") as err:
            evidence.update(start_utc_ns=time.time_ns(), start_ns=time.perf_counter_ns())
            try:
                run = subprocess.run(plan["argv"], cwd=folder, env=env, timeout=timeout,
                                     stdout=out, stderr=err, check=False)
                evidence["exit_code"] = run.returncode
            finally:
                evidence.update(end_ns=time.perf_counter_ns(), end_utc_ns=time.time_ns())
        for name in ("stdout.log", "stderr.log"):
            evidence[name] = digest(folder / name)
        require(run.returncode == 0, f"exit {run.returncode}, see {folder}")
        evidence["outputs"] = {s: digest(folder / s) for s in outputs}
        require(all(digest(p) == h for p, h in plan["assets"].items()), "changed inputs")
    except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
        evidence["error"] = str(exc)
        raise
    finally:
        write(folder / "process.json", evidence)
    return replay(folder)


def replay(folder):
    record = read(folder / "process.json")
    require(type(record["exit_code"]) is int and record["exit_code"] == 0
            and "error" not in record, "failed workload")
    for clock, end in (("start_ns", "end_ns"), ("start_utc_ns", "end_utc_ns")):
        require(type(record[clock]) is type(record[end]) is int and 0 < record[clock] < record[end],
                "invalid process duration")
    require(digest(folder / "plan.json") == record["plan"], "plan changed")
    plan = read(folder / "plan.json")
    require(type(plan["version"]) is int and plan["version"] == 1
            and plan["argv"][0] in plan["assets"], "bad plan")
    names = plan.get("outputs", [])
    require(len(set(names)) == len(names) and set(names) == set(record.get("outputs", {})),
            "different artifact set")
    for name in names:
        require(Path(name).name == name and record["outputs"][name] == digest(folder / name),
                "generated artifact changed")
    for key in ("stdout.log", "stderr.log"):
        require(record[key] == digest(folder / key), "log changed")
    with (folder / "stdout.log").open(encoding="utf-8", errors="replace") as stream:
        rows = [parse(s.removeprefix("TKM_WORK ")) for s in stream if s.startswith("TKM_WORK ")]
    require(len(rows) == 1 and type(rows[0]["schema"]) is int and rows[0]["schema"] == 1,
            "need one workload result")
    return rows[0], plan["recipe"], record
