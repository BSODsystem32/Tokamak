"""Time a command while collecting optional read-only sensor samples."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from inventory import require
from protocol import digest, finite, write
from sensors import LinuxCpu, Nvml, WindowsCpu, PTR, U32, bind, windows_cores

FIELDS = ("cpu_c", "cpu_w", "cpu_mhz", "cpu_thermal", "cpu_power_cap", "gpu_c",
          "gpu_power_mw", "gpu_sm_mhz", "gpu_mem_mhz", "gpu_thermal", "gpu_power_cap")


def affinity(pid):
    """Return allowed logical processors, not an assertion of actual residency."""
    if hasattr(os, "sched_getaffinity"):
        try:
            return sorted(os.sched_getaffinity(pid))
        except OSError:
            return None
    if os.name != "nt":
        return None
    kernel = ct.WinDLL("kernel32")
    handle = bind(kernel, "OpenProcess", PTR, U32, ct.c_int, U32)(0x1000, False, pid)
    if handle:
        try:
            mask, system = ct.c_size_t(), ct.c_size_t()
            if bind(kernel, "GetProcessAffinityMask", ct.c_int, PTR, PTR, PTR)(
                    handle, ct.byref(mask), ct.byref(system)):
                return [i for i in range(mask.value.bit_length()) if mask.value & (1 << i)]
        finally:
            bind(kernel, "CloseHandle", ct.c_int, PTR)(handle)
    return None


def counter_delta(start, end):
    if not finite(start) or not finite(end) or end < start:
        return None
    return end - start


def power_mode(records, start_ns, end_ns, max_gap_ns=8_000_000_000):
    """Use direct mode observations only. Bounds are inclusive UTC nanoseconds."""
    if not records or start_ns >= end_ns:
        return "unknown"
    if any(a[0] >= b[0] for a, b in zip(records, records[1:])):
        return "unknown"
    before = [i for i, r in enumerate(records) if r[0] <= start_ns]
    end = next((i for i, r in enumerate(records) if r[0] >= end_ns), None)
    if not before or end is None:
        return "unknown"
    # A transition between polls cannot be assigned to either side.
    times = records[before[-1]:end+1]
    if any(not 0 < b[0] - a[0] <= max_gap_ns for a, b in zip(times, times[1:])):
        return "unknown"
    states = {r[1] for r in times}
    if not states <= {"performance", "balanced"}:
        return "unknown"
    return next(iter(states)) if len(states) == 1 else "mixed"


def open_sources(index):
    sources, missing = {}, {}
    for key, factory in (("cpu", WindowsCpu if os.name == "nt" else LinuxCpu),
                         ("gpu", lambda: Nvml(index))):
        try:
            sources[key] = factory()
        except (OSError, AttributeError, ValueError) as exc:
            missing[key] = type(exc).__name__
    return sources, missing


def sample(sources):
    start = time.perf_counter_ns()
    data = dict.fromkeys(FIELDS)
    data.update(utc_ns=time.time_ns(), monotonic_ns=start)
    for key, source in sources.items():
        try:
            data.update(source.sample())
        except (OSError, ValueError) as exc:
            data[key + "_error"] = type(exc).__name__
    data["read_ns"] = time.perf_counter_ns() - start
    return data


def capture(opts, *, cwd=None, env=None, stdout=None, stderr=None, timeout=None):
    require(opts.command and finite(opts.period) and 0.1 <= opts.period <= 10,
            "expected a command and a 0.1–10 second sampling period")
    require(0 <= opts.gpu_index < 65536, "bad NVML device index")
    root = opts.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    sources, missing = ({}, {}) if opts.control else open_sources(opts.gpu_index)
    data = dict(argv=opts.command, period=opts.period, control=opts.control,
                gpu_index=opts.gpu_index, providers=list(sources), missing=missing,
                pid=None, exit_code=None, errors=[], windows_cores=windows_cores(),
                scripts={p: digest(Path(__file__).with_name(p)) for p in
                         ("telemetry.py", "sensors.py")})
    path = root / "samples.jsonl"
    stop = threading.Event()

    def acquire(handle):
        ticks = 0
        next_poll = time.perf_counter()
        try:
            while not stop.is_set():
                point = sample(sources)
                handle.write(json.dumps(point, allow_nan=False) + "\n")
                ticks += 1
                next_poll += opts.period
                if next_poll <= time.perf_counter():
                    next_poll = time.perf_counter() + opts.period
                stop.wait(max(0, next_poll - time.perf_counter()))
        except Exception as exc:
            data["errors"].append(str(exc))
        finally:
            data["samples"] = ticks

    try:
        with path.open("x", encoding="utf-8") as handle:
            data["collector_start_ns"] = time.time_ns()
            reader = threading.Thread(target=acquire, args=(handle,)) if not opts.control else None
            cpu_start = time.process_time_ns()
            if reader:
                reader.start()
            try:
                data["start_utc_ns"] = time.time_ns()
                data["start_ns"] = time.perf_counter_ns()
                with subprocess.Popen(opts.command, cwd=cwd, env=env, stdout=stdout, stderr=stderr) as proc:
                    data["pid"] = proc.pid
                    data["allowed_cpus"] = affinity(proc.pid)
                    try:
                        data["exit_code"] = proc.wait(timeout=timeout)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        data["exit_code"] = proc.wait()
                        data["errors"].append("timeout")
                        raise
                    finally:
                        data["end_ns"] = time.perf_counter_ns()
                        data["end_utc_ns"] = time.time_ns()
            finally:
                stop.set()
                if reader:
                    reader.join()
                data["collector_end_ns"] = time.time_ns()
                data["collector_cpu_ns"] = time.process_time_ns() - cpu_start
    finally:
        for source in sources.values():
            source.close()
        if path.exists():
            data["samples_sha256"] = digest(path)
        write(root / "telemetry.json", data)
    return data["exit_code"] or int(bool(data["errors"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu-index", type=int, default=0, help="physical NVML index")
    parser.add_argument("--period", type=float, default=0.25)
    parser.add_argument("--control", action="store_true", help="same wrapper with sampling off")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    opts = parser.parse_args()
    if opts.command[:1] == ["--"]:
        opts.command = opts.command[1:]
    return capture(opts)


if __name__ == "__main__":
    sys.exit(main())
