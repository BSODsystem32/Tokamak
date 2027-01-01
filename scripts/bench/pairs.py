"""Collect interleaved CLI pairs or audit an existing run entirely offline."""
import argparse
import datetime
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath, PureWindowsPath

from inventory import require
from preflight import capacity
from protocol import digest, doctor, finite, positive_int, read, suite, timings, write

VERSION = "tokamak.pairs.v1"
FILES = ("stdout.log", "stderr.log", "timing.json")
CACHE_KEYS = ("TKM_CACHE_DIR", "CUDA_CACHE_PATH", "TKM_NO_CACHE", "CUDA_CACHE_DISABLE")


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def environment(root, mode):
    paths = {k: root / k for k in CACHE_KEYS[:2]}
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=False)
    return dict(os.environ, **{k: str(v) for k, v in paths.items()},
                TKM_NO_CACHE=str(int(mode == "disabled")),
                CUDA_CACHE_DISABLE=str(int(mode == "disabled")))


def invoke(folder, args, env, timeout):
    """Always leave a receipt, including on launch failures and timeouts."""
    folder.mkdir(parents=True, exist_ok=False)
    receipt = dict(argv=list(map(str, args)), cache={k: env[k] for k in CACHE_KEYS},
                   start=stamp(), start_ns=time.perf_counter_ns(), exit_code=None)
    try:
        with (folder / "stdout.log").open("xb") as out, (folder / "stderr.log").open("xb") as err:
            result = subprocess.run(receipt["argv"], stdout=out, stderr=err, cwd=folder,
                                    env=env, timeout=timeout, check=False)
        receipt["exit_code"] = result.returncode
        require(result.returncode == 0, f"{folder}: exit {result.returncode}")
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        receipt["error"] = str(error)
        raise
    finally:
        receipt.update(end=stamp(), end_ns=time.perf_counter_ns())
        write(folder / "process.json", receipt)


def identify(binary, folder, timeout):
    path = Path(binary).resolve(strict=True)
    sha = subprocess.check_output(["git", "-C", path.parent, "rev-parse", "HEAD"],
                                  text=True).strip()
    require(re.fullmatch("[0-9a-f]{40}", sha), "no source commit")
    dirty = subprocess.check_output(["git", "-C", path.parent, "status", "--porcelain", "-uno"])
    require(not dirty, "build from a clean checkout before collecting")
    tool_hash = digest(path)
    invoke(folder / "doctor", [path, "doctor", "--json"],
           environment(folder / "probe", "isolated"), timeout)
    meta = doctor(read(folder / "doctor" / "stdout.log"))
    libraries = {f.name: digest(f) for f in (path.parent / "tkm_static.lib", path.parent / "libtkm.a")
                 if f.is_file()}
    return dict(path=str(path), sha=sha, sha256=tool_hash, libraries=libraries,
                device={k: meta[k] for k in ("gpu_name", "sm_major", "sm_minor", "sm_count",
                                              "cuda_driver_version", "cuda_runtime_version",
                                              "nvrtc_version", "vram_total_mb")})


def make_plan(opts, root):
    require(positive_int(opts.pairs) and opts.pairs % 2 == 0, "need an even number of pairs")
    require(finite(opts.timeout) and opts.timeout > 0, "invalid timeout")
    require(capacity(shutil.disk_usage(root).free, opts.scratch_bytes), "insufficient disk")
    sides = {s: identify(exe, root / s, opts.timeout) for s, exe in zip("AB", (opts.a, opts.b))}
    require(sides["A"]["device"] == sides["B"]["device"], "different devices/toolkits")
    model = None
    if opts.model:
        path = opts.model.resolve(strict=True)
        require(positive_int(opts.batch) and positive_int(opts.steps) and opts.mode in ("train", "infer"),
                "a model needs positive batch and step counts and an explicit mode")
        model = dict(path=str(path), sha256=digest(path))
        expected = {"run": [opts.batch, opts.steps, 0, opts.mode]}
    else:
        require(opts.mode is opts.batch is opts.steps is None, "model options require --model")
        expected = {key: list(value) for key, value in suite().items()}
    driver = {name: digest(Path(__file__).with_name(name))
              for name in ("pairs.py", "inventory.py", "protocol.py", "preflight.py")}
    return dict(version=VERSION, sides=sides, pairs=opts.pairs, cache=opts.cache,
                expected=expected, model=model, timeout=opts.timeout,
                driver=driver, host=platform.platform(), os=os.name, python=platform.python_version(),
                environment={key: os.getenv(key) for key in
                             ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "CUDA_LAUNCH_BLOCKING")})


def command(plan, side, folder):
    args = [plan["sides"][side]["path"]]
    if plan["model"]:
        batch, steps, _, mode = plan["expected"]["run"]
        args.extend(["run", plan["model"]["path"], "--batch", str(batch),
                     "--steps", str(steps), "--" + mode])
    else:
        args.append("bench")
    return args + ["--timing-json", str(folder / "timing.json")]


def hashes(folder):
    return {name: digest(folder / name) for name in (*FILES, "process.json")}


def check_pair(folder, plan, number, checksum):
    record = read(folder / "complete.json")
    order = "AB" if number % 2 == 0 else "BA"
    require(record["order"] == order and record["plan"] == checksum
            and record["number"] == number, "wrong pair identity")
    result = {}
    last = None
    for side in order:
        work = folder / side
        require(record["files"][side] == hashes(work), f"modified evidence at {work}")
        process = read(work / "process.json")
        require(type(process["exit_code"]) is int and process["exit_code"] == 0
                and "error" not in process, "failed process")
        require(process["end_ns"] > process["start_ns"]
                and (last is None or process["start_ns"] >= last), "invalid execution order")
        last = process["end_ns"]
        flavor = PureWindowsPath if plan["os"] == "nt" else PurePosixPath
        origin = flavor(record["directory"]) / side
        require(process["argv"] == command(plan, side, origin), "command differs from plan")
        for key in CACHE_KEYS[:2]:
            require(process["cache"][key] == str(origin.parent / ("cache-" + side) / key),
                    "wrong cache namespace")
        for key in CACHE_KEYS[2:]:
            require(process["cache"][key] == str(int(plan["cache"] == "disabled")), "wrong cache mode")
        result[side] = timings(read(work / "timing.json"), plan["expected"])
    for key in plan["expected"]:
        require(result["A"][key]["optimizer"] == result["B"][key]["optimizer"],
                f"optimizer mismatch at {key}")
    return result


def collect(opts):
    root = opts.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    try:
        plan = make_plan(opts, root)
        write(root / "plan.json", plan)
        checksum = digest(root / "plan.json")
        prior = opts.resume_from.resolve() if opts.resume_from else None
        if prior:
            require(digest(prior / "plan.json") == checksum, "different plan, cannot resume")
        completed = {}
        for number in range(plan["pairs"]):
            folder = root / f"pair-{number:03d}"
            old = prior / folder.name if prior else None
            if old and (old / "complete.json").is_file():
                check_pair(old, plan, number, checksum)
                for side in "AB":
                    (folder / side).mkdir(parents=True)
                    for name in (*FILES, "process.json"):
                        shutil.copyfile(old / side / name, folder / side / name)
                shutil.copyfile(old / "complete.json", folder / "complete.json")
            else:
                order = "AB" if number % 2 == 0 else "BA"
                files = {}
                for side in order:
                    tool = plan["sides"][side]
                    require(digest(tool["path"]) == tool["sha256"], "executable changed")
                    if plan["model"]:
                        require(digest(plan["model"]["path"]) == plan["model"]["sha256"],
                                "input changed")
                    env = environment(folder / ("cache-" + side), plan["cache"])
                    work = folder / side
                    invoke(work, command(plan, side, work), env, plan["timeout"])
                    require(digest(tool["path"]) == tool["sha256"], "executable changed during run")
                    if plan["model"]:
                        require(digest(plan["model"]["path"]) == plan["model"]["sha256"],
                                "input changed during run")
                    timings(read(work / "timing.json"), plan["expected"])
                    files[side] = hashes(work)
                write(folder / "complete.json", dict(number=number, plan=checksum, order=order,
                                                    directory=str(folder), files=files))
            check_pair(folder, plan, number, checksum)
            completed[folder.name] = digest(folder / "complete.json")
        require(digest(root / "plan.json") == checksum, "plan changed during collection")
        write(root / "complete.json", dict(plan=checksum, pairs=completed,
                                           resumed_from=str(prior) if prior else None))
    except Exception as error:
        write(root / "failure.json", dict(at=stamp(), reason=str(error)))
        raise


def observations(root):
    require(not (root / "failure.json").exists(), "failed run")
    final = read(root / "complete.json")
    plan = read(root / "plan.json")
    require(final["plan"] == digest(root / "plan.json") and plan["version"] == VERSION,
            "wrong plan or version")
    require(positive_int(plan["pairs"]) and plan["pairs"] % 2 == 0
            and len(final["pairs"]) == plan["pairs"], "incomplete run")
    require(bool(plan["expected"]), "empty plan")
    optimizers = {}
    result = {key: [] for key in plan["expected"]}
    for number in range(plan["pairs"]):
        folder = root / f"pair-{number:03d}"
        require(final["pairs"][folder.name] == digest(folder / "complete.json"), "pair hash mismatch")
        rows = check_pair(folder, plan, number, final["plan"])
        for key, pairs in result.items():
            optimizer = rows["A"][key]["optimizer"]
            require(optimizers.setdefault(key, optimizer) == optimizer,
                    f"optimizer changed between pairs at {key}")
            left, right = (rows[s][key]["ms_per_step"] for s in "AB")
            pairs.append((left, right))
    return result


def summarize(root):
    for key, pairs in observations(root).items():
        changes = [100 * (b / a - 1) for a, b in pairs]
        require(all(math.isfinite(v) for v in changes), "non-finite change")
        median = statistics.median
        print(f"{key}: n={len(pairs)} elapsed change {median(changes):+.3f}% "
              f"AB {median(changes[::2]):+.3f}% BA {median(changes[1::2]):+.3f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    p = actions.add_parser("collect")
    for flag in ("--a", "--b", "--out"):
        p.add_argument(flag, type=Path, required=True)
    p.add_argument("--pairs", type=int, default=6)
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("--scratch-bytes", type=int, required=True)
    p.add_argument("--cache", choices=("isolated", "disabled"), default="isolated")
    p.add_argument("--resume-from", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--mode", choices=("train", "infer"))
    p.add_argument("--batch", type=int)
    p.add_argument("--steps", type=int)
    actions.add_parser("summary").add_argument("out", type=Path)
    opts = parser.parse_args()
    if opts.action == "collect":
        collect(opts)
    summarize(opts.out)


if __name__ == "__main__":
    main()
