"""Measure paired whole-graph training or fixed-token generation with one driver."""
import argparse
import contextlib
import os
from pathlib import Path
import platform
import re

from inventory import require
import llm
import pairs
from protocol import digest, finite, read, write
from telemetry import affinity
import train
import work


def basename(value):
    return str(value).replace("\\", "/").rsplit("/", 1)[-1]


def identify(path):
    binary = path.resolve(strict=True)
    build = binary.with_name("build.json")
    report = read(build)
    require(report["executable"] == digest(binary), "changed executable")
    return dict(path=str(binary), build=report, receipt=digest(build))


def driver(side, task):
    build = side["build"]
    hashes = {basename(key): value for key, value in build["files"].items()}
    source = "train.cu" if task == "train" else "llm.cu"
    required = {source, "bench_utils.cuh", "native.py"}
    require(required <= hashes.keys() and ({"tkm_static.lib", "libtkm.a"} & hashes.keys()),
            "missing driver or library")
    require(type(build["exit_code"]) is int and build["exit_code"] == 0
            and re.fullmatch("[0-9a-f]{40}", build["revision"])
            and all(re.fullmatch("[0-9a-f]{64}", h) for h in
                    [side["receipt"], build["executable"], *hashes.values()]), "invalid build")
    return dict(sources={k: hashes[k] for k in required}, sm=build["sm"], toolkit=build["toolkit"])


def verify(plan):
    require(plan["kind"] == "full" and plan["version"] == 1 and plan["task"] in ("train", "fixed")
            and type(plan["pairs"]) is int and plan["pairs"] in (1, 3, 6, 12), "bad series")
    a, b = (driver(plan["sides"][s], plan["task"]) for s in "AB")
    gpu = plan["device"]
    require(a == b and a["sm"].rstrip("af") == str(gpu["sm_major"]) + str(gpu["sm_minor"]),
            "different drivers, targets or toolkit")
    return a


def deviations(reference, row, task):
    """Return numeric residuals and failing checks without copying any token text."""
    failures = []
    residual = {"outside": failures}
    if task == "fixed":
        failures.extend(k for k in ("prompt", "output", "decisions", "stop", "quality_ids", "weights", "vocab")
                        if reference[k] != row[k])
        residual["abs_nll"] = abs(reference["nll"] - row["nll"])
        if residual["abs_nll"] > 1e-3:
            failures.append("nll")
        return residual
    if row["optimizer"] == "none":
        fields = ("output_sq_sum",)
    else:
        require(len(row["loss"]) == len(reference["loss"]) > 0, "different training step counts")
        delta = [abs(a - b) for a, b in zip(reference["loss"], row["loss"])]
        residual.update(max_abs_loss=max(delta),
                        first_loss_outside=next((i for i, v in enumerate(delta, 1) if v > 1e-3), None))
        if residual["first_loss_outside"] is not None:
            failures.append("loss")
        fields = ("weight_delta_l1", "grad_sq_sum")
    for k in fields:
        change = abs(reference[k] - row[k])
        base = abs(reference[k])
        residual["abs_" + k] = change
        residual["reference_" + k] = base
        if change > .01 * base:
            failures.append(k)
    return residual


def quality(reference, row, task):
    return not deviations(reference, row, task)["outside"]


def comparison_checks(data, control):
    """Check every run against the original control, including the first A of A/B."""
    reference = (control or data)["first_result"]
    return {name: deviations(reference, row, data["meta"]["task"]) for name, row in data["results"].items()}


def clocks(task, row):
    if task == "train":
        return {"pipeline": 1000 * row["pipeline_ms"] / row["steps"],
                "api": 1000 * row["call_ms"] / row["steps"]}
    n = row["decisions"]
    require(n > 1, "no decode tokens")
    return {"prefill": 1000 * row["prefill_ms"],
            "decode": 1000 * row["decode_ms"] / (n - 1),
            "generation": 1000 * (row["prefill_ms"] + row["decode_ms"])}


def directories(plan):
    for i in range(plan["pairs"]):
        order = "BA" if i % 2 else "AB"
        for s in order:
            yield i, order, s, f"pair-{i:03d}/{s}"


def collect(root, o):
    require(o.doctor and (bool(o.case) != bool(o.model)), "supply doctor and one case or model")
    root.mkdir(parents=True, exist_ok=False)
    task = "train" if o.case else "fixed"
    if o.case:
        require(o.case in train.CASES and not (o.assets or o.quant or o.kv or o.steps),
                "wrong training options")
        recipe = train.recipe(o.case)
    else:
        require(not o.data and o.model and o.free_vram_bytes is None, "wrong generation options")
        recipe = dict(model=o.model, mode="fixed", quant=o.quant or "fp16", kv=o.kv or "fp16",
                      steps=128 if o.steps is None else o.steps)
    sides = {k: identify(v) for k, v in zip("AB", (o.a, o.b or o.a))}
    probe = pairs.identify(o.doctor, root / "device", 120)
    plan = dict(version=1, kind="full", task=task, recipe=recipe, sides=sides, pairs=o.pairs,
                device=probe["device"], probe=probe["sha256"], host=platform.platform(),
                cache="new directories per process", allowed_cpus=affinity(os.getpid()),
                environment={k: os.getenv(k) for k in ("CUDA_VISIBLE_DEVICES", "CUDA_LAUNCH_BLOCKING",
                                                       "CUDA_DEVICE_ORDER", "CUDA_MODULE_LOADING")},
                adapter={p: digest(Path(__file__).with_name(p)) for p in
                         ("full.py", "work.py", "train.py", "llm.py", "pairs.py", "protocol.py")})
    verify(plan)
    write(root / "plan.json", plan)
    hashes = {"plan.json": digest(root / "plan.json")}
    for i, order, side, name in directories(plan):
        dest = root / name
        exe = Path(sides[side]["path"])
        require(identify(exe) == sides[side], "changed build")
        print(i, order, side, flush=True)
        with contextlib.redirect_stdout(None):
            if o.case:
                train.collect(o.case, exe, dest, o.data, vram=o.free_vram_bytes)
            else:
                llm.collect(dest, exe, o.model, o.assets, recipe["quant"], recipe["kv"],
                            "fixed", recipe["steps"])
        require(affinity(os.getpid()) == plan["allowed_cpus"], "changed launcher affinity")
        for f in ("process.json", "result.json"):
            hashes[name + "/" + f] = digest(dest / f)
    write(root / "complete.json", hashes)


def evidence(root, plan, side):
    row, spec, receipt = work.replay(root)
    require(read(root / "result.json") == row, "different saved result")
    info = read(root / "plan.json")
    stub = plan["sides"][side]
    exe = stub["path"]
    build = stub["build"]
    files = info["assets"].copy()
    require(info["argv"][0] == exe and files.pop(exe) == build["executable"], "wrong executable")
    manifest, = [key for key in files if basename(key) == "build.json"]
    require(files.pop(manifest) == stub["receipt"] and files, "wrong build or missing input")
    require(str(row["sm"]) == build["sm"].rstrip("af"), "unexpected SM")
    key = plan["recipe"]
    if plan["task"] == "train":
        require(spec == key and not spec["smoke"], "inconsistent training recipe")
        train.validate(row, spec)
    else:
        require(spec["binary"] == build["executable"] and
                {k: v for k, v in spec.items() if k not in ("binary", "revision")} == key,
                "inconsistent generation recipe")
        llm.validate(row, spec)
    cache = info["cache"]
    require(cache["TKM_NO_CACHE"] == cache["CUDA_CACHE_DISABLE"] == "0", "unexpected cache policy")
    data = dict(recipe=key, inputs=sorted(files.values()), revision=spec.get("revision"),
                sm=row["sm"], precision=row["precision"], strict=row.get("strict"))
    return row, data, receipt, [cache[k] for k in ("TKM_CACHE_DIR", "CUDA_CACHE_PATH")]


def decode(root):
    plan = read(root / "plan.json")
    compiled = verify(plan)
    sides = plan["sides"]
    complete = read(root / "complete.json")
    checksums = {"plan.json": digest(root / "plan.json")}
    task = plan["task"]
    last = 0
    reference = inputs = None
    qualified = True
    results = {}
    caches = set()
    points = {}
    for i, order, side, name in directories(plan):
        folder = root / name
        for f in ("process.json", "result.json"):
            checksums[name + "/" + f] = digest(folder / f)
        row, data, proc, paths = evidence(folder, plan, side)
        for p in paths:
            require(p and p not in caches, "cache reuse")
            caches.add(p)
        if reference is None:
            inputs, reference = data, row
        require(inputs == data, "different inputs, math or device")
        results[name] = row
        qualified &= quality(reference, row, task)
        start, end = proc["start_utc_ns"], proc["end_utc_ns"]
        require(type(start) is type(end) is int and last <= start < end, "overlap or clock reset")
        last = end
        for clock, time in clocks(task, row).items():
            require(finite(time) and time > 0, "invalid time")
            series = points.setdefault(clock, [])
            if side == order[0]:
                series.append(dict(order=order))
            series[i][side] = dict(start_ns=start, end_ns=end, time=time, checked=True)
    require(complete == checksums, "incomplete or changed receipts")
    label = plan["recipe"].get("id", plan["recipe"]["model"])
    runs = {f"{label}:{k}": (dict(clock=k, scope="protected"), series) for k, series in points.items()}
    ids = {s: dict(sha=item["build"]["revision"], sha256=item["build"]["executable"])
           for s, item in sides.items()}
    meta = {k: plan[k] for k in ("device", "probe", "cache", "environment", "host", "adapter", "allowed_cpus")}
    meta.update(compiled=compiled, task=task, inputs=inputs)
    sources = {p: digest(root / p) for p in ("plan.json", "complete.json")}
    return dict(runs=runs, identity=ids, source=sources, meta=meta, quality=qualified,
                first_result=reference, results=results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    for name in ("a", "b", "doctor", "assets"):
        cli.add_argument("--" + name, type=Path)
    cli.add_argument("--case", choices=train.CASES)
    cli.add_argument("--model")
    cli.add_argument("--data", type=Path, action="append", default=[])
    cli.add_argument("--quant", choices=llm.QUANT[:3])
    cli.add_argument("--kv", choices=llm.KV)
    cli.add_argument("--steps", type=int)
    cli.add_argument("--free-vram-bytes", type=int)
    cli.add_argument("--pairs", type=int, default=6)
    opts = cli.parse_args()
    if opts.a:
        collect(opts.folder.resolve(), opts)
    elif opts.b or opts.case or opts.model:
        cli.error("supply --a to collect")
    report = decode(opts.folder)
    print("Verified", len(report["runs"]), "clocks. Controls comparable:", report["quality"])
