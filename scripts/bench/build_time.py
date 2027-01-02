"""Isolated build observation. Rebuild only in a new copy of tracked files."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from inventory import require
from native import revision
from protocol import digest, read, write


CASES = (("full", None), ("noop", None), ("c", "src/tkm_registry.c"),
         ("cuda", "src/tkm_flash_attn_fwd.cu"))


def snapshot(work):
    objs = [p for p in (work / "build").rglob("*") if p.suffix in (".obj", ".o")]
    return {p.relative_to(work).as_posix(): [p.stat().st_mtime_ns, p.stat().st_size, digest(p)]
            for p in objs}


def verify(row, previous):
    require(type(row["exit_code"]) is int and row["exit_code"] == 0
            and row["stop_ns"] > row["start_ns"], "unsuccessful build")
    after = row["objects"]
    require(after and all(len(v) == 3 and v[1] > 0 and re.fullmatch("[a-f0-9]{64}", v[2])
                          for v in after.values()), "missing object evidence")
    units = {p for p, state in after.items() if state != previous.get(p)}
    if row["case"] == "full":
        require(not previous and len(units) >= 10 and all(
            any(Path(f).name.split(".")[0] == Path(src).stem for f in units)
            for _, src in CASES if src), "incomplete clean build")
    else:
        require(previous.keys() == after.keys(), "different object inventory")
        src = dict(CASES)[row["case"]]
        if src:
            require(len(units) == 1 and Path(next(iter(units))).name.split(".")[0] == Path(src).stem,
                    "wrong rebuilt object")
        else:
            require(not units, "unexpected no-op rebuild")
    return sorted(units)


def copy_tree(source, work):
    paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=source).decode().split("\0")
    hashes = {}
    for name in filter(bool, paths):
        path = source / name
        require(not path.is_symlink() and path.resolve().is_relative_to(source)
                and path.is_file(), "unsupported source entry")
        target = work / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashes[name] = digest(path)
        require(digest(target) == hashes[name], "copy failed")
    return hashes


def collect(source, root, jobs):
    require(not root.is_relative_to(source), "choose a new directory outside the checkout")
    require(1 <= jobs <= 256, "invalid job count")
    sha = revision(source)
    root.mkdir(parents=True, exist_ok=False)
    work = root / "tree"
    files = copy_tree(source, work)
    require(revision(source) == sha and not snapshot(work), "source changed or dirty build")
    cmd = (["cmd.exe", "/d", "/c", "build.bat", "core"] if os.name == "nt"
           else ["make", "-j" + str(jobs), "all"])
    env = dict(os.environ, JOBS=str(jobs))
    record = dict(version=1, revision=sha, files=files, argv=cmd, jobs=jobs,
                  nvcc=subprocess.check_output(["nvcc", "--version"], text=True),
                  options={k: env.get(k) for k in ("ARCH", "CFLAGS", "NVCCFLAGS", "CC_LAUNCHER",
                                                    "NVCC_LAUNCHER", "JOBS")})
    write(root / "plan.json", record)
    previous = {}
    for case, src in CASES:
        if src:
            with (work / src).open("ab") as f:
                f.write(b"\n/* Incremental build probe */\n")
        log = root / (case + ".log")
        row = dict(case=case, source=src, changed_sha256=digest(work / src) if src else None,
                   exit_code=None, utc_ns=time.time_ns(), start_ns=time.perf_counter_ns())
        try:
            with log.open("xb") as stream:
                proc = subprocess.run(cmd, cwd=work, env=env, stdout=stream,
                                      stderr=subprocess.STDOUT, timeout=1800)
            row["exit_code"] = proc.returncode
        finally:
            row.update(stop_ns=time.perf_counter_ns(), end_utc_ns=time.time_ns(),
                       log=digest(log), objects=snapshot(work))
            write(root / (case + ".json"), row)
        verify(row, previous)
        previous = row["objects"]
    require(revision(source) == sha, "source changed")
    write(root / "complete.json", {p.name: digest(p) for p in root.glob("*.json")})


def replay(root):
    plan = read(root / "plan.json")
    require(plan["version"] == 1 and re.fullmatch("[a-f0-9]{40}", plan["revision"]),
            "invalid build plan")
    names = ["plan.json"] + [k + ".json" for k, _ in CASES]
    require(read(root / "complete.json") == {k: digest(root / k) for k in names}, "changed run")
    previous, last, data = {}, 0, []
    for case, src in CASES:
        row = read(root / (case + ".json"))
        require((row["case"], row["source"]) == (case, src) and row["start_ns"] >= last
                and digest(root / (case + ".log")) == row["log"], "wrong target or log")
        if src:
            require(row["changed_sha256"] != plan["files"][src]
                    and re.fullmatch("[a-f0-9]{64}", row["changed_sha256"]), "missing edit")
        units = verify(row, previous)
        duration = (row["stop_ns"] - row["start_ns"]) / 1e9
        data.append(dict(case=case, seconds=duration, objects=units))
        previous, last = row["objects"], row["stop_ns"]
    return data


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--source", type=Path, help="clean trusted git checkout to copy and build")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    if args.source:
        collect(args.source.resolve(strict=True), args.directory.resolve(), args.jobs)
    for row in replay(args.directory):
        print(row["case"], row["seconds"], "s", len(row["objects"]), "objects")
