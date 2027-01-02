"""Verify the published snapshot without starting a process or reading private evidence."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from fixtures import validate as validate_fixtures
from inventory import BASE, DATA, HEAD, ROOT, inventory, read_csv, require, text_hash
from paired import classify, estimate
from protocol import SUITE, finite, parse, read

SCHEMA = "tokamak.public.v1"
MODES = {"balanced", "performance", "mixed", "unknown"}
KNOWN = {"balanced", "performance"}
PROGRAMS = {"overhead", "pairs", "audit", "train", "tiny", "full", "llm", "align",
            "media", "paged", "service", "startup", "kernels", "build_time"}
STATES = {"collected", "failed", "blocked", "not-applicable", "interrupted"}
UNITS = {"step", "token", "request", "sample", "image", "batch", "process", "launch",
         "restart", "build", "update", "decision", "prefix", "clip", "series"}
FILES = {"requests.jsonl", "legacy.jsonl", "series.jsonl", "pairs.jsonl"}


def exact(data, columns):
    require(isinstance(data, dict) and data.keys() == set(columns.split()), "unexpected record fields")


def checksum(s, size=64):
    require(isinstance(s, str) and re.fullmatch("[0-9a-f]{%d}" % size, s), "invalid digest")


def token(s):
    require(isinstance(s, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", s),
            "invalid key")


def read_lines(path):
    with path.open(encoding="utf8") as f:
        for s in f:
            yield parse(s)


def history_files(info):
    groups = {r["group"] for r in info["history"].values()}
    rows = list(read_csv(DATA / "history-links.csv", "group entry_points scope"))
    require(len(rows) == len(groups) == 45 and groups == {r["group"] for r in rows}
            and all(r["entry_points"] and r["scope"] for r in rows), "missing historical mapping")
    notes = list(read_csv(DATA / "history-notes.csv", "source first last subject archive version scope"))
    require(len(notes) == 21 and {int(r["first"]) for r in notes if r["source"] == "README.MD"}
            == set(range(105, 117)), "missing historical notes")
    require(all(int(r["last"]) >= int(r["first"]) > 0 and all(r.values()) for r in notes)
            and len({r["subject"] for r in notes}) == len(notes), "invalid historical note")


def historical(rows, points):
    previous = {}
    for item in rows:
        exact(item, "key raw")
        key = item["key"]
        require(key in points and key not in previous, "unexpected historical point")
        result = estimate(item["raw"], legacy=True)
        verdict = classify(result, points[key]["scope"])
        require(verdict == points[key]["baseline_status"], "historical result changed: " + key)
        previous[key] = dict(result, decision=verdict)
    require({k for k, p in points.items() if p["baseline_status"] != "not_measured"} == previous.keys(),
            "incomplete historical observations")
    require(sum(r["pairs"] for r in previous.values()) == 9368, "historical pair count")
    return previous


def metric(values):
    require(type(values) is list and len(values) == 3, "expected elapsed ms, units, name")
    ms, count, unit = values
    require(finite(ms) and ms > 0 and type(count) is int and count > 0 and unit in UNITS,
            "invalid timing or denominator")
    return ms / count


def arguments(argv):
    require(type(argv) is list and argv, "no command arguments")
    for item in argv:
        require(type(item) is int or (isinstance(item, str) and len(item) <= 150
                and re.fullmatch(r"[-a-zA-Z0-9_+.@/:, ]+", item) and ".." not in item
                and not re.search(r"^/|^[a-zA-Z]:|hf_[a-zA-Z0-9]{16}|gh[pousr]_", item)),
                "expected portable recipe arguments")


def value(args, key):
    return args[args.index(key) + 1] if key in args else None


def check_rollouts(job):
    values = job["values"]
    keys = {k for k in values if k.startswith("rollout.")}
    steps = int(value(job["args"], "--steps"))
    require(steps > 0 and values["updates"] == values["steps"] == steps
            and values["rollouts"] == steps * 4, "wrong GRPO update count")
    generated = stops = 0
    for i in range(steps * 4):
        prefix = f"rollout.{i}."
        fields = {prefix + "length", prefix + "eos"}
        require(fields <= keys, "missing completion")
        keys -= fields
        length, eos = values[prefix + "length"], values[prefix + "eos"]
        require(type(length) is int and 1 <= length <= 24
                and type(eos) is int and eos in (0, 1) and (length == 24 or eos),
                "unexpected GRPO stop")
        generated += length
        stops += eos
    require(not keys and generated == values["generated"] == values["labels"]
            and values["ended_eos"] == stops, "inconsistent GRPO token counts")


def check_job(item, earlier):
    exact(item, "name group script args control depends state reason exit receipt period mode metrics values")
    name, script = item["name"], item["script"]
    token(name)
    token(item["group"])
    require(name not in earlier and script in PROGRAMS and item["mode"] in MODES, "bad job " + name)
    arguments(item["args"])
    deps = item["depends"]
    require(isinstance(deps, list) and set(deps) <= earlier.keys() and len(set(deps)) == len(deps),
            "broken dependency")
    control = item["control"]
    require(control is None or control in deps, "control not declared")
    require(item["state"] in STATES and type(item["metrics"]) is dict and type(item["values"]) is dict,
            "missing job state")
    if item["receipt"] is not None:
        checksum(item["receipt"])
    if item["state"] != "collected":
        token(item["reason"])
        require(not item["metrics"] and not item["values"], "rejected sample published")
        if item["state"] == "failed":
            require(item["receipt"] and type(item["exit"]) is int, "missing failure evidence")
        else:
            require(item["exit"] is None, "unexpected exit status")
        return
    require(item["receipt"] and item["reason"] is None and type(item["exit"]) is int
            and item["exit"] == 0 and finite(item["period"]) and item["period"] in (0, .25, 1)
            and all(earlier[k]["state"] == "collected" for k in deps), "unverified job " + name)
    for k, v in item["values"].items():
        token(k)
        require(finite(v), "bad numeric context")
    for k, v in item["metrics"].items():
        token(k)
        metric(v)
    if script not in ("full", "kernels", "pairs"):
        require(item["metrics"], "missing measurements")
    if script == "align" and value(item["args"], "--algo") == "grpo":
        check_rollouts(item)
    if script == "service":
        total = item["values"]["completed"]
        require(total == int(value(item["args"], "--requests")) and
                all(total >= p for p, suffix in ((20, "p95"), (100, "p99"))
                    for k in item["metrics"] if k.endswith(suffix)), "missing requests or unsupported percentile")


def calibration(jobs):
    for name, rate in [("overhead", .25), ("overhead-slow", 1.)]:
        job = jobs[name]
        if job["state"] != "collected":
            require(job["state"] == "failed", "missing observer check")
            continue
        require(job["period"] == rate, "different sampling rate")
        observed = []
        for pair in range(6):
            def suite_ms(side):
                keys = [f"p{pair}.{side}.{k}" for k in SUITE]
                return sum(metric(job["metrics"][k]) for k in keys)
            observed.append(100 * (suite_ms("B") / suite_ms("A") - 1))
        valid = job["mode"] in KNOWN and job["values"]["valid_windows"] == 6 and max(observed) <= 1
        if valid:
            if name == "overhead":
                require(jobs["overhead-slow"]["state"] == "not-applicable", "unexpected calibration retry")
            return rate, job["mode"]
    return 0, None


def read_series(rows):
    jobs = {}
    for job in rows:
        check_job(job, jobs)
        jobs[job["name"]] = job
    period, mode = calibration(jobs)
    for job in jobs.values():
        if job["state"] == "collected" and job["script"] not in ("overhead", "build_time"):
            require(job["period"] == period, "different observer")
    return jobs, mode


def requested(job):
    args = job["args"]
    if job["script"] == "pairs":
        return set(SUITE)
    if job["script"] == "kernels":
        keys = [args[i+1] for i, v in enumerate(args) if v == "--case"]
        require(keys and len(set(keys)) == len(keys), "bad case list")
        return set(keys)
    if job["script"] == "full":
        key = value(args, "--case") or value(args, "--model")
        clocks = ("api", "pipeline") if "--case" in args else ("prefill", "decode", "generation")
        return {key + ":" + k for k in clocks}
    return set()


def verdict(raw, scope, comparable, mode, observer, before):
    require(type(comparable) is bool, "missing correctness result")
    require(len(raw) in (6, 12), "unexpected sample size")
    stats = estimate(raw)
    if mode == "mixed":
        # Validate the rows, but do not publish a pooled estimate across power modes.
        return dict(pairs=len(raw), decision="ineligible" if comparable else "incomparable",
                    mode=mode, comparable=comparable)
    decision = classify(stats, scope)
    if not comparable or (before and not before["comparable"]):
        decision = "incomparable"
    elif mode not in KNOWN or (observer is not None and observer != mode):
        decision = "ineligible"
    elif scope != "control":
        if before is None or before["mode"] != mode:
            decision = "missing-control"
        elif before["decision"] != "stable":
            decision = "unstable"
    return dict(stats, decision=decision, mode=mode, comparable=comparable)


def normalized(job):
    args = job["args"]
    return [v for i, v in enumerate(args) if v not in ("--pairs", "--b")
            and (i == 0 or args[i - 1] not in ("--pairs", "--b"))]


def coverage_check(jobs, points):
    required = {}
    for name, job in jobs.items():
        keys = requested(job)
        if not keys:
            continue
        args = job["args"]
        a = value(args, "--a")
        b = value(args, "--b") or a
        control = job["control"]
        require(a and bool(control) == (a != b), "missing A/A or incorrect order")
        if control:
            prior = jobs[control]
            require(not prior["control"] and prior["script"] == job["script"]
                    and normalized(job) == normalized(prior), "changed control recipe")
        if job["script"] == "kernels" and control:
            for k in keys:
                require(k in points and k not in required, "unexpected or repeated key " + k)
                required[k] = name
                group = {"over": "original-over", "uncertain": "original-open",
                         "not_measured": "missing", "clear": "representative"}[points[k]["baseline_status"]]
                require(job["group"] == group and a == "@exe:Akernel" and b == "@exe:Bkernel", "wrong cohort")
    require({k for k, r in points.items() if r["baseline_status"] != "clear"} <= required.keys(),
            "gap or historical outlier is missing from the study")
    return required


def comparisons(rows, jobs, points, observer):
    expected = {(name, key) for name, job in jobs.items() if job["state"] == "collected"
                for key in requested(job)}
    results = {}
    for r in rows:
        exact(r, "name key clock scope raw modes comparable decision")
        key = r["name"], r["key"]
        require(key in expected and key not in results, "unexpected or duplicate series")
        name, case = key
        job = jobs[name]
        raw, modes = r["raw"], r["modes"]
        n = 12 if job["control"] and job["group"] in ("original-over", "original-open") else 6
        require(len(raw) == len(modes) == n == int(value(job["args"], "--pairs"))
                and all(mode in MODES for mode in modes), "missing pairs or modes")
        mode = modes[0] if len(set(modes)) == 1 else "mixed"
        token(r["clock"])
        scope = "control"
        before = None
        if job["control"]:
            scope = points[case]["scope"] if job["script"] == "kernels" else "protected"
            before = results.get((job["control"], case))
            require(before and before["scope"] == "control" and before["clock"] == r["clock"],
                    "invalid A/A control " + name)
        require(scope == r["scope"], "changed criterion")
        stats = verdict(raw, scope, r["comparable"], mode, observer, before)
        require(stats["decision"] == r["decision"], "reported verdict changed " + case)
        results[key] = dict(stats, clock=r["clock"], scope=scope)
        if job["script"] == "pairs" and mode in KNOWN:
            require(r["clock"] == "step" and value(job["args"], "--a") ==
                    (value(job["args"], "--b") or value(job["args"], "--a")),
                    "expected same-executable CLI control")
            results[key]["samples_ms"] = [us / 1000 for _, a, b in raw for us in (a, b)]
    require(results.keys() == expected, "incomplete paired evidence")
    return results


def check_http(jobs, rows):
    """Recompute the throughput denominator and quantiles from per-request values."""
    from service import distribution
    groups = {k: {} for k, j in jobs.items() if j["script"] == "service" and j["state"] == "collected"}
    for row in rows:
        exact(row, "name index prompt generated cached batch finish queue_ms ttft_ms elapsed_ms "
                   "start_ns body_ns end_ns first_ns last_ns")
        name, index = row["name"], row["index"]
        require(name in groups and type(index) is int and index not in groups[name], "unexpected HTTP request")
        groups[name][index] = row
    for name, requests in groups.items():
        job = jobs[name]
        args, v, metrics = job["args"], job["values"], job["metrics"]
        count = int(value(args, "--requests"))
        limit, batch = int(value(args, "--limit")), int(value(args, "--batch"))
        stream = "--stream" in args
        require(count > 0 and set(requests) == set(range(count)) and v["stream"] == int(stream)
                and count == v["completed"], "inconsistent HTTP workload")
        window = v["window_ns"]
        require(type(window) is int and window > 0, "invalid HTTP window")
        clocks = {"client": [], "server_queue": [], "server_first": []}
        if stream:
            clocks.update(client_first_content=[], client_last_content=[])
        for r in requests.values():
            a, b, c = r["start_ns"], r["body_ns"], r["end_ns"]
            require(all(type(r[k]) is int for k in ("prompt", "generated", "cached", "batch",
                                                    "start_ns", "body_ns", "end_ns"))
                    and 0 <= a < b <= c <= window, "HTTP timestamp out of bounds")
            require(r["prompt"] > 0 and 0 <= r["cached"] <= r["prompt"] and 1 <= r["batch"] <= batch
                    and 0 < r["generated"] <= limit and (r["finish"] == "stop" or
                    (r["finish"] == "length" and r["generated"] == limit)), "invalid HTTP response")
            require(all(finite(r[k]) for k in ("queue_ms", "ttft_ms", "elapsed_ms")) and
                    0 <= r["queue_ms"] <= r["ttft_ms"] <= r["elapsed_ms"] and r["ttft_ms"] > 0,
                    "invalid HTTP server timing")
            clocks["server_queue"].append(r["queue_ms"])
            clocks["server_first"].append(r["ttft_ms"])
            clocks["client"].append((b - a) / 1e6)
            first, last = r["first_ns"], r["last_ns"]
            if stream:
                require(type(first) is int and type(last) is int and a < first <= last <= b,
                        "invalid streaming interval")
                clocks["client_first_content"].append((first - a) / 1e6)
                clocks["client_last_content"].append((last - a) / 1e6)
            else:
                require(first is None and last is None, "unexpected streaming time")
        for token_type, counter in (("prompt", "prompt_tokens_total"), ("generated", "completion_tokens_total"),
                                    ("cached", "kv_prefix_cache_hits_total")):
            require(sum(r[token_type] for r in requests.values()) == v[counter], "HTTP counter mismatch")
        require(v["generated"] == v["completion_tokens_total"] and
                v["peak_batch"] == max(r["batch"] for r in requests.values()), "HTTP totals changed")
        elapsed = window / 1e9 * 1000
        expected = {"token": [elapsed, v["generated"], "token"], "request": [elapsed, count, "request"]}
        for clock, samples in clocks.items():
            for tag, ms in distribution(samples).items():
                if ms is not None and ms > 0:
                    expected[clock + "." + tag] = [ms, 1, "request"]
        require(metrics == expected, "HTTP distribution changed")


def summary_for(jobs, results, expected):
    counts = Counter(v["state"] for v in jobs.values())
    outcomes = Counter(result["decision"] for result in results.values() if result["scope"] != "control")
    kernel = Counter()
    for case, name in expected.items():
        if (name, case) in results:
            kernel[results[name, case]["decision"]] += 1
        else:
            kernel[jobs[name]["state"]] += 1
    return {"jobs": dict(counts), "comparisons": dict(outcomes), "kernels": dict(kernel)}


def load_public(root):
    directory = Path(root)
    manifest = read(directory / "manifest.json")
    exact(manifest, "schema refs system catalog files inputs binaries counts summary")
    require(manifest["schema"] == SCHEMA, "wrong schema")
    refs = manifest["refs"]
    exact(refs, "A B C")
    checksum(refs["C"], 40)
    require((refs["A"], refs["B"]) == (BASE, HEAD) and refs["C"] not in {BASE, HEAD}, "wrong source")
    checksum(manifest["catalog"])
    exact(manifest["system"], "gpu sm driver toolkit os compiler python cpu")
    for label in manifest["system"].values():
        require(isinstance(label, str) and re.fullmatch(r"[A-Za-z0-9 ._()+-]{1,80}", label),
                "invalid system field")
    for table in ("inputs", "binaries"):
        require(manifest[table], "empty build or input catalog")
        for key, sha in manifest[table].items():
            token(key)
            checksum(sha)
    require(manifest["files"].keys() == FILES, "wrong data files")
    for key, sha in manifest["files"].items():
        require(sha == text_hash(directory / key), "evidence changed: " + key)
    info = inventory()
    history_files(info)
    points = {r["family"] + ":" + r["workload"]: r for r in info["points"]}
    previous = historical(read_lines(directory / "legacy.jsonl"), points)
    jobs, observer = read_series(read_lines(directory / "series.jsonl"))
    for item in jobs.values():
        for arg in item["args"]:
            if str(arg).startswith("@exe:"):
                require(arg[5:] in manifest["binaries"], "binary missing from manifest")
    validate_fixtures(manifest["inputs"], jobs)
    check_http(jobs, read_lines(directory / "requests.jsonl"))
    expected = coverage_check(jobs, points)
    results = comparisons(read_lines(directory / "pairs.jsonl"), jobs, points, observer)
    counts = dict(jobs=len(jobs), pairs=len(results), historical=len(previous), registered=len(expected))
    require(manifest["counts"] == counts and len(previous) == 869, "unexpected snapshot size")
    require(summary_for(jobs, results, expected) == manifest["summary"], "published totals changed")
    return dict(manifest=manifest, jobs=jobs, comparisons=results, previous=previous, requested=expected)


def baseline():
    pointer = read(DATA / "baseline.json")
    exact(pointer, "sha manifest documents")
    checksum(pointer["sha"], 40)
    directory = DATA / "runs" / pointer["sha"][:12]
    require(text_hash(directory / "manifest.json") == pointer["manifest"], "unexpected manifest")
    data = load_public(directory)
    require(pointer["sha"] == data["manifest"]["refs"]["C"], "baseline changed")
    require(pointer["documents"].keys() ==
            {"docs/BENCHMARKS.md", "benchmarks/history-links.csv", "benchmarks/history-notes.csv"},
            "unexpected documentation set")
    for name, sha in pointer["documents"].items():
        require(text_hash(ROOT / name) == sha, f"{name} needs review against the baseline")
    from bench_tables import builtin_tables, render
    article = (ROOT / "docs/BENCHMARKS.md").read_text(encoding="utf8")
    for title, block in zip(("CUDA Graph Replay", "End-to-End Training"), builtin_tables(data)):
        section = article.partition("## " + title + "\n")[2].partition("\n## ")[0]
        require(block in section, "incorrect headline table for " + title)
    require((DATA / "RESULTS.md").read_text(encoding="utf8") == render(data),
            "tables disagree with the published observations")
    return data


def commands(job):
    """Display adapter argv as data. Paths are placeholders, never executed."""
    if job["state"] != "collected":
        return None
    name = job["script"]
    require(name in PROGRAMS, "unknown adapter")
    args = [str(arg) for arg in job["args"]]
    prefix = ["python", "-B", f"scripts/bench/{name}.py"]
    collect = replay = ["@out"]
    if name == "pairs":
        collect = ["collect", "--out", "@out"]
        replay = ["summary", "@out"]
    elif name == "tiny":
        collect = replay = ["--out", "@out"]
    elif name == "llm" and "--control" in args:
        replay = ["@out", "--control", value(args, "--control")]
    return {"collect": prefix + collect + args, "replay": prefix + replay}


def inspect(data, name, key):
    jobs, comparisons = data["jobs"], data["comparisons"]
    if name == "legacy":
        require(key in data["previous"], "missing historical key")
        return data["previous"][key]
    require(name in jobs, "unknown series")
    if key:
        require((name, key) in comparisons, "no such paired measurement")
        return comparisons[name, key]
    return {"job": jobs[name], "commands": commands(jobs[name]),
            "pairs": {k: v for (n, k), v in comparisons.items() if n == name}}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--job", help="job name or legacy")
    cli.add_argument("--key", help="exact comparison key")
    cli.add_argument("--list", action="store_true", help="list declared jobs and statuses")
    opts = cli.parse_args()
    if opts.key and not opts.job:
        cli.error("--key requires --job")
    if opts.list and opts.job:
        cli.error("--list cannot be combined with --job")
    data = baseline()
    if opts.list:
        for item in data["jobs"].values():
            print(item["name"], item["state"], item["reason"] or "-")
    elif opts.job:
        print(json.dumps(inspect(data, opts.job, opts.key), ensure_ascii=True, indent=2))
    else:
        print("Verified archived records", data["manifest"]["refs"])
        print(json.dumps(data["manifest"]["summary"], indent=2))
