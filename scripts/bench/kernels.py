"""Collect alternating pairs from two persistent, never concurrent GPU workers."""
import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import queue
import re
import statistics
import subprocess
import threading
import time

from attention import catalog as attention
import operators
from inventory import require
from protocol import digest, finite, parse, read, write


def catalog():
    return {**attention(), **operators.operators()}


def command(recipe):
    if "dsl" not in recipe:
        return operators.instruction(recipe)
    head = "net {route} {direction} {warmup} {iterations} {calls} {context}".format(**recipe)
    return head + "\n" + recipe["dsl"].replace("\n", "|")


def same_norm(a, b, field, rel=0.005):
    x, y = a[field], b[field]
    require(finite(x) and finite(y) and min(x, y) > 0 and math.isclose(x, y, rel_tol=rel),
            f"invalid or mismatched {field}")


def controls(case, a, b, phase, initial=None):
    if "dsl" not in case:
        return operators.check(case, a, b, phase)
    for value in (a, b):
        require(value["kind"] == phase, "wrong worker state")
    for field in ("output_l2_sq", "dx_l2_sq"):
        same_norm(a, b, field)
        if initial:
            same_norm(initial["A"], a, field)
            same_norm(initial["B"], b, field)
    if phase == "ready":
        for field in ("input_l2_sq", "dy_l2_sq"):
            same_norm(a, b, field, 0)
        for row in (a, b):
            require(row["route"] == case["route"], "unexpected dispatch")
            for field in ("bf16", "elements", "window", "causal"):
                require(type(row[field]) is int and row[field] == case[field], "wrong " + field)
            for field in ("hits", "misses", "nodes"):
                require(type(row[field]) is int and row[field] >= 0, "invalid " + field)
            require((row["nodes"] >= 4 and row["nodes"] % 4 == 0)
                    if case["calls"] == 4 else row["nodes"] == 0, "bad capture")


def microseconds(row, case):
    require(row["kind"] == "tick" and row["clock"] == case["clock"], "wrong boundary")
    for field in ("iterations", "warmup", "calls"):
        require(type(row[field]) is int and row[field] == case[field], "wrong " + field)
    times = row["interval_us"]
    size = {"event": 9, "wall": 5, "submit": 19, "first": case["iterations"]}[case["clock"]]
    require(isinstance(times, list) and len(times) == size
            and all(finite(x) and x > 0 for x in times), "invalid intervals")
    if case["clock"] == "submit":
        full = row["completed_us"]
        require(isinstance(full, list) and len(full) == size
                and all(finite(x) and x >= y for x, y in zip(full, times)), "bad submit")
    if case["clock"] == "first":
        return statistics.median(times)
    return statistics.median(times) / (row["iterations"] * row["calls"])


def identify(exe):
    record = read(exe.with_name("build.json"))
    require(record["exit_code"] == 0 and record["executable"] == digest(exe), "unverified worker")
    require(re.fullmatch("[a-f0-9]{40}", record["revision"]), "missing engine revision")
    harness = {Path(k).name: h for k, h in record["files"].items()
               if Path(k).name in {"kernel.cu", "intervals.cuh", "bench_utils.cuh", "native.py"}
               or Path(k).name.startswith("kernel_")}
    require({"kernel.cu", "intervals.cuh", "bench_utils.cuh", "native.py"} <= harness.keys(),
            "incomplete driver source identity")
    require(any(Path(k).name in ("tkm_static.lib", "libtkm.a") for k in record["files"]),
            "missing engine library")
    return dict(path=str(exe), build=record, harness=harness)


class Worker:
    def __init__(self, folder, exe, cpu):
        folder.mkdir()
        env = os.environ.copy()
        for key in ("TKM_NO_CACHE", "CUDA_CACHE_DISABLE", "CUDA_LAUNCH_BLOCKING"):
            require(env.get(key, "0") == "0", f"unset {key} for this protocol")
            env.pop(key, None)
        for key in ("TKM_CACHE_DIR", "CUDA_CACHE_PATH"):
            place = folder / key
            place.mkdir()
            env[key] = str(place)
        self.replies = queue.Queue()
        self.start_ns = time.time_ns()
        with (folder / "stderr.log").open("xb") as err:
            self.proc = subprocess.Popen([str(exe), str(cpu)], cwd=folder, env=env,
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err)
        self.reader = threading.Thread(target=self.pump, args=(folder,), daemon=True)
        self.reader.start()

    def pump(self, folder):
        try:
            with (folder / "stdout.log").open("xb") as log:
                for line in self.proc.stdout:
                    log.write(line)
                    if line.startswith(b"@bench "):
                        self.replies.put(line[7:].decode("ascii"))
        finally:
            self.replies.put(None)

    def request(self, message=None):
        if message:
            self.send(message)
        value = self.replies.get(timeout=300)
        require(value is not None, "worker died, inspect its logs")
        return parse(value)

    def send(self, message):
        self.proc.stdin.write((message + "\n").encode("ascii"))
        self.proc.stdin.flush()

    def finish(self):
        if self.proc.poll() is None:
            self.proc.kill()
        rc = self.proc.wait(timeout=30)
        self.reader.join(timeout=10)
        self.proc.stdout.close()
        self.proc.stdin.close()
        return dict(argv=self.proc.args, start_ns=self.start_ns, end_ns=time.time_ns(), exit_code=rc)


def observe(worker, case):
    utc = time.time_ns()
    mono = time.perf_counter_ns()
    result = worker.request("go")
    stop = time.perf_counter_ns()
    end = time.time_ns()
    return dict(start_ns=utc, end_ns=end, start_mono_ns=mono, end_mono_ns=stop, result=result,
                us=microseconds(result, case))


def sequence(pairs):
    return ["AB" if i % 2 == 0 else "BA" for i in range(pairs)]


def run(root, exes, cases, pairs, cpu):
    root = root.resolve()
    require(cases and pairs in (1, 3, 6, 12), "empty or unsupported trial")
    ids = {s: identify(p) for s, p in exes.items()}
    root.mkdir(parents=True, exist_ok=False)
    plan = dict(version=1, sides=ids, cpu=cpu, pairs=pairs, cases=cases,
                driver=digest(Path(__file__)), cache="isolated, reused within side")
    compatible(plan)
    write(root / "plan.json", plan)
    workers, receipts = {}, {}
    finished = False
    try:
        with (root / "pairs.jsonl").open("x", encoding="utf-8", newline="\n") as f:
            def save(obj):
                print(json.dumps(obj, allow_nan=False, separators=(",", ":")), file=f, flush=True)
            devices = {}
            for s in "AB":
                workers[s] = Worker(root / s, exes[s], cpu)
                devices[s] = workers[s].request()
            check_device(devices, plan)
            save(devices)
            for i, case in enumerate(cases):
                print(i, case["family"], case["workload"], flush=True)
                begin = {s: workers[s].request(command(case)) for s in "AB"}
                controls(case, begin["A"], begin["B"], "ready")
                save(dict(index=i, ready=begin))
                for k, order in enumerate(sequence(pairs)):
                    values = {s: observe(workers[s], case) for s in order}
                    save(dict(index=i, pair=k, order=order, **values))
                end = {s: workers[s].request("end") for s in "AB"}
                controls(case, end["A"], end["B"], "end", begin)
                save(dict(index=i, end=end))
            for worker in workers.values():
                worker.send("quit")
                require(worker.proc.wait(timeout=60) == 0, "worker failed")
            require(ids == {s: identify(p) for s, p in exes.items()}, "changed build")
            finished = True
    finally:
        for s, worker in workers.items():
            receipts[s] = worker.finish()
        raw = ("plan.json", "pairs.jsonl", "A/stdout.log", "B/stdout.log", "A/stderr.log", "B/stderr.log")
        write(root / "process.json", dict(finished=finished, workers=receipts,
                                         files={p: digest(root / p) for p in raw if (root / p).is_file()}))


def compatible(plan):
    a, b = plan["sides"]["A"], plan["sides"]["B"]
    require(plan["version"] == 1 and plan["pairs"] in (1, 3, 6, 12)
            and type(plan["pairs"]) is int and plan["cases"], "invalid plan")
    require(a["harness"] == b["harness"] and a["build"]["sm"] == b["build"]["sm"]
            and a["build"]["toolkit"] == b["build"]["toolkit"], "different driver or toolkit")
    for side in (a, b):
        build = side["build"]
        require(build["exit_code"] == 0 and re.fullmatch("[a-f0-9]{40}", build["revision"])
                and re.fullmatch("[a-f0-9]{64}", build["executable"]), "bad build proof")
        require(set(side["harness"].values()) <= set(build["files"].values()), "bad source proof")


def check_device(devices, plan):
    d = devices["A"]
    require(d == devices["B"] and d["kind"] == "start" and d["cpu"] == plan["cpu"]
            and str(d["sm"]) == plan["sides"]["A"]["build"]["sm"].rstrip("af")
            and d["driver"] > 0 and d["runtime"] > 0, "device or binding mismatch")


def frames(root, side):
    with (root / side / "stdout.log").open("rb") as f:
        for line in f:
            if line.startswith(b"@bench "):
                yield parse(line[7:].decode("ascii"))


def replay(root):
    receipt = read(root / "process.json")
    required = {"plan.json", "pairs.jsonl", "A/stdout.log", "A/stderr.log",
                "B/stdout.log", "B/stderr.log"}
    require(receipt["finished"] is True and required == receipt["files"].keys(), "partial run")
    require(all(h == digest(root / p) for p, h in receipt["files"].items()), "changed evidence")
    plan = read(root / "plan.json")
    compatible(plan)
    expected = catalog()
    selections = [(r["family"], r["workload"]) for r in plan["cases"]]
    require(len(set(selections)) == len(selections)
            and [expected[k] for k in selections] == plan["cases"], "case drift")
    for s in "AB":
        worker = receipt["workers"][s]
        require(worker["argv"] == [plan["sides"][s]["path"], str(plan["cpu"])]
                and type(worker["exit_code"]) is int and worker["exit_code"] == 0,
                "failed worker or wrong command")
    result = []
    with (root / "pairs.jsonl").open(encoding="utf-8") as f, contextlib.ExitStack() as stack:
        logs = {s: stack.enter_context(contextlib.closing(frames(root, s))) for s in "AB"}

        def take():
            line = f.readline()
            require(line, "truncated pairs")
            return parse(line)

        def check(data):
            for s in "AB":
                require(next(logs[s], None) == data[s], "worker transcript mismatch")

        devices = take()
        check(devices)
        check_device(devices, plan)
        last = 0
        for i, case in enumerate(plan["cases"]):
            init = take()
            require(init["index"] == i, "out of order case")
            begin = init["ready"]
            check(begin)
            controls(case, begin["A"], begin["B"], "ready")
            pairs = []
            for k, order in enumerate(sequence(plan["pairs"])):
                data = take()
                require((data["index"], data["pair"], data["order"]) == (i, k, order), "pair order")
                check({s: data[s]["result"] for s in "AB"})
                for s in order:
                    row = data[s]
                    proc = receipt["workers"][s]
                    require(proc["start_ns"] <= row["start_ns"] < row["end_ns"] <= proc["end_ns"]
                            and last <= row["start_mono_ns"] < row["end_mono_ns"], "timing overlap")
                    last = row["end_mono_ns"]
                    require(microseconds(row["result"], case) == row["us"], "incorrect denominator")
                pairs.append(data)
            final = take()
            require(final["index"] == i, "wrong end")
            end = final["end"]
            check(end)
            controls(case, end["A"], end["B"], "end", begin)
            result.append(dict(case=case, pairs=pairs, ready=begin, end=end))
        require(not f.read(1) and all(next(g, None) is None for g in logs.values()), "extra data")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--a", type=Path, help="first kernel worker")
    parser.add_argument("--b", type=Path, help="second worker, omit for A/A")
    parser.add_argument("--cpu", type=int, default=-1, help="optional per-worker logical CPU")
    parser.add_argument("--pairs", type=int, choices=[1, 3, 6, 12], default=6)
    parser.add_argument("--case", action="append", help="family:workload, repeatable")
    parser.add_argument("--family")
    parser.add_argument("--gaps", action="store_true", help="only missing integration points")
    args = parser.parse_args()
    if args.a:
        require(bool(args.case) != bool(args.family), "select exact cases or one family")
        options = catalog()
        if args.case:
            cases = [options[tuple(k.split(":", 1))] for k in args.case]
            require(len(set(args.case)) == len(args.case), "duplicate case")
        else:
            cases = [case for (f, _), case in options.items() if f == args.family]
        if args.gaps:
            cases = [case for case in cases if case["baseline_status"] == "not_measured"]
        run(args.directory, dict(A=args.a.resolve(), B=(args.b or args.a).resolve()), cases,
            args.pairs, args.cpu)
    else:
        require(not (args.b or args.case or args.family or args.gaps), "collection needs --a")
    for row in replay(args.directory):
        case = row["case"]
        t = [statistics.median(p[s]["us"] for p in row["pairs"]) for s in "AB"]
        print(case["family"], case["workload"], case["clock"], "us/call", *t)


if __name__ == "__main__":
    main()
