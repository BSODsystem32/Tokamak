# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
"""Run independent nvcc invocations for the opt-in Linux spill sweep."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def capacity(proc=Path("/proc"), group=Path("/sys/fs/cgroup")):
    """Conservatively bound parallelism by CPU affinity and cgroup v2."""
    try:
        cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        with (proc / "meminfo").open(encoding="ascii") as inp:
            free = next(int(line.split()[1]) * 1024 for line in inp if line.startswith("MemAvailable:"))
        if (group / "cpu.max").is_file():
            budget, period = (group / "cpu.max").read_text().split()
            if budget != "max":
                cpus = min(cpus or 1, int(budget) // int(period))
        if (group / "memory.max").is_file():
            limit = (group / "memory.max").read_text().strip()
            if limit != "max":
                free = min(free, int(limit) - int((group / "memory.current").read_text()))
    except (OSError, ValueError, StopIteration, IndexError, ZeroDivisionError):
        return 1, 0
    return cpus or 1, free


def schedule(root, sources, command, jobs, stopping):
    # The shell consumes per-file logs in original order. A slow earlier
    # compilation must not hold the slot of a later, completed one.
    pending = iter(enumerate(sources, 1))
    active = {}
    failed = False
    finished = 0
    try:
        while finished < len(sources):
            while len(active) < jobs and not stopping():
                task = next(pending, None)
                if task is None:
                    break
                index, src = task
                path = root / str(index)
                path.mkdir()
                env = dict(os.environ, TMPDIR=str(path.resolve()))
                with (path / "nvcc.log").open("xb") as output:
                    child = subprocess.Popen([*command, "-c", src, "-o", str(path / "out.o")],
                                             env=env, start_new_session=True,
                                             stdout=output, stderr=subprocess.STDOUT)
                active[child] = path
            if stopping():
                return 1
            for child, path in list(active.items()):
                code = child.poll()
                if code is not None:
                    del active[child]
                    (path / "status").write_text(f"{code}\n", encoding="ascii")
                    failed |= code != 0
                    finished += 1
            if active and (len(active) == jobs or finished + len(active) == len(sources)):
                time.sleep(0.025)
    finally:
        # Each compiler is the leader of its own group, including ptxas.
        for child in active:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for child in active:
            child.wait()
    return int(failed)


def main(args, stopping):
    root, jobs, count, *args = args
    count = int(count)
    jobs = int(jobs)
    sources, command = args[:count], args[count:]
    threads = int(command[command.index("--threads") + 1])
    if not sources or jobs < 2 or threads < 1:
        raise ValueError("expected a bounded parallel sweep")
    cpus, free = capacity()
    if cpus < jobs * threads or free < jobs * 1024**3:
        # Hand back to the original serial path before launching a compiler.
        print(f"[SCHEDULE] serial fallback, cpus={cpus} available_MiB={free // 1024**2}", flush=True)
        (Path(root) / "serial").touch(exist_ok=False)
        return int(stopping())
    print(f"[SCHEDULE] jobs={jobs} threads={threads} cpus={cpus} available_MiB={free // 1024**2}", flush=True)
    return schedule(Path(root), sources, command, jobs, stopping)


if __name__ == "__main__":
    interrupted = False

    def stop(signum, frame):
        global interrupted
        interrupted = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, stop)
    sys.exit(main(sys.argv[1:], lambda: interrupted))
