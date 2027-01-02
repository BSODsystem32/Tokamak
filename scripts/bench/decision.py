"""Recompute paired CLI or resident comparisons with explicit control provenance."""
import argparse
import bisect
import csv
from datetime import datetime
from pathlib import Path
from statistics import median

from inventory import require
import kernels
from paired import evaluate
import pairs
from protocol import digest, finite, parse, read, write
from telemetry import counter_delta


def utc_ns(value):
    t = datetime.fromisoformat(value.replace("Z", "+00:00"))
    require(t.tzinfo is not None, "need timezone-aware timestamp")
    return int(t.timestamp() * 1_000_000_000)


def modes(path):
    rows = []
    if path:
        with path.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                require(r["mode"] in ("performance", "balanced", "unknown"), "unknown mode label")
                t = int(r["utc_ns"])
                require(t > 0 and (not rows or rows[-1][0] < t), "unsorted mode samples")
                rows.append((t, r["mode"]))
    return rows


def sensor_log(folder):
    if not folder:
        return [], []
    rec = read(folder / "telemetry.json")
    stream = folder / "samples.jsonl"
    require(rec["exit_code"] == 0 and not rec["errors"] and not rec["control"]
            and rec["samples_sha256"] == digest(stream), "broken telemetry")
    with stream.open(encoding="utf-8") as f:
        rows = [parse(s) for s in f]
    times = [p["utc_ns"] for p in rows]
    require(len(rows) == rec["samples"] and all(x < y for x, y in zip(times, times[1:])),
            "wrong sample count or clock order")
    return times, rows


def window(log, start, end):
    times, rows = log
    data = rows[bisect.bisect_left(times, start):bisect.bisect_left(times, end)]
    polls = {}
    for p in data:
        if p.get("state") == "new" and finite(p.get("poll")) and 0 <= p.get("age_s", 5) <= 4:
            stamp = round(p["poll"] * 1e9)
            if start <= stamp < end:
                polls[p["poll"]] = p

    def summary(source, keys):
        stats = {}
        for key in keys:
            vals = [int(p[key]) if isinstance(p[key], bool) else p[key] for p in source
                    if finite(p.get(key)) or isinstance(p.get(key), bool)]
            stats[key] = dict(count=len(vals), median=median(vals), high=max(vals)) if vals else None
        return stats

    # Only differences between samples strictly inside the requested window.
    # A missing counter or a reset anywhere along the way breaks the series.
    deltas = {}
    for key in ("gpu_cap_ns", "gpu_thermal_ns", "gpu_sw_thermal_ns", "gpu_hw_thermal_ns", "gpu_brake_ns"):
        changes = [counter_delta(a.get(key), b.get(key)) for a, b in zip(data, data[1:])]
        deltas[key] = sum(changes) if changes and None not in changes else None
    return dict(readings=len(data), hwinfo_polls=len(polls), counter_delta=deltas,
                direct=summary(data, ("gpu_c", "gpu_power_mw", "gpu_sm_mhz", "gpu_mem_mhz",
                                      "gpu_thermal", "gpu_power_cap", "gpu_usage_pct", "gpu_used_bytes",
                                      "cpu_mhz", "cpu_pkg_mw", "cpu_usage_pct")),
                hwinfo=summary(polls.values(), ("cpu_c", "cpu_w", "cpu_thermal", "cpu_power_cap",
                                                 "cpu_pl1_w", "cpu_pl2_w", "cpu_pl1",
                                                 "cpu_pl23", "cpu_ia_thermal", "cpu_prochot",
                                                 "P2_thermal", "P2_t0_mhz", "P2_t1_mhz",
                                                 "P2_t0_usage_pct", "P2_t1_usage_pct")))


def observation(ns1, ns2, value):
    require(type(ns1) is type(ns2) is int and 0 < ns1 < ns2, "invalid UTC bounds")
    return dict(start_ns=ns1, end_ns=ns2, time=value, checked=True)


def decode(root):
    plan = read(root / "plan.json")
    if plan.get("kind") == "full":
        from full import decode as full_decode
        return full_decode(root)
    sides = plan["sides"]
    runs = {}
    if "cases" in plan:
        jobs = kernels.replay(root)
        builds = {s: sides[s]["build"] for s in "AB"}
        meta = {k: plan[k] for k in ("cache", "cpu", "version", "driver")}
        with (root / "pairs.jsonl").open(encoding="utf-8") as f:
            meta["device"] = parse(f.readline())["A"]
        for row in jobs:
            case = row["case"]
            data = []
            for p in row["pairs"]:
                values = dict(order=p["order"])
                for s in "AB":
                    item = p[s]
                    values[s] = observation(item["start_ns"], item["end_ns"], item["us"])
                data.append(values)
            key = case["family"] + ":" + case["workload"]
            runs[key] = (case, data)
        files = ["plan.json", "process.json"]
        identity = {s: dict(sha=builds[s]["revision"], sha256=builds[s]["executable"]) for s in "AB"}
    else:
        series = pairs.observations(root)
        identity = {s: {k: sides[s][k] for k in ("sha", "sha256", "libraries")} for s in "AB"}
        meta = {k: plan[k] for k in ("expected", "cache", "model", "environment", "driver", "host", "os")}
        require(sides["A"]["device"] == sides["B"]["device"], "different devices")
        meta["device"] = sides["A"]["device"]
        for name, points in series.items():
            data = []
            for i, durations in enumerate(points):
                values = dict(order="AB" if i % 2 == 0 else "BA")
                for s, duration in zip("AB", durations):
                    item = read(root / f"pair-{i:03d}" / s / "process.json")
                    values[s] = observation(utc_ns(item["start"]), utc_ns(item["end"]), duration*1000)
                data.append(values)
            runs[name] = (dict(scope="protected", clock="step", arguments=plan["expected"][name]), data)
        files = ["plan.json", "complete.json"]
    return dict(identity=identity, meta=meta, runs=runs,
                source={k: digest(root / k) for k in files})


def compare(data, control, mode_log, trace):
    result = {}
    if control:
        require(control["meta"] == data["meta"] and control["identity"]["A"] ==
                control["identity"]["B"] == data["identity"]["A"], "incompatible control")
    residuals = {}
    comparable = data.get("quality", True) is True and (not control or control.get("quality", True) is True)
    if "first_result" in data:
        from full import comparison_checks
        residuals = comparison_checks(data, control)
        comparable &= all(not entry["outside"] for entry in residuals.values())
    for key, (case, values) in data["runs"].items():
        baseline = None
        if control and key in control["runs"]:
            other, repeats = control["runs"][key]
            require(other == case and max(r[s]["end_ns"] for r in repeats for s in "AB") <=
                    min(r[s]["start_ns"] for r in values for s in "AB"), "late or different control")
            baseline = evaluate(repeats, "control", mode_log)
        scope = "control" if data["identity"]["A"] == data["identity"]["B"] else case["scope"]
        summary = evaluate(values, scope, mode_log, baseline)
        if not comparable:
            summary["decision"] = "incomparable"
        windows = [{s: window(trace, p[s]["start_ns"], p[s]["end_ns"]) for s in "AB"} for p in values]
        result[key] = dict(clock=case["clock"], unit="us", summary=summary, control=baseline,
                           windows=windows, observations=values)
    return dict(version=1, runs=result, identity=data["identity"], source=data["source"],
                control_source=control["source"] if control else None,
                comparable=comparable, residuals=residuals)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--control", type=Path)
    ap.add_argument("--modes", type=Path, help="CSV of utc_ns,mode direct observations")
    ap.add_argument("--telemetry", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    opts = ap.parse_args()
    result = compare(decode(opts.archive), decode(opts.control) if opts.control else None,
                     modes(opts.modes), sensor_log(opts.telemetry))
    result["modes_sha256"] = digest(opts.modes) if opts.modes else None
    result["telemetry_sha256"] = digest(opts.telemetry / "telemetry.json") if opts.telemetry else None
    write(opts.out, result)
    for name, run in result["runs"].items():
        print(name, run["summary"]["mode"], run["summary"]["decision"])
