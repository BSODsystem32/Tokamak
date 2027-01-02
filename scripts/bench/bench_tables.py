"""Derive the portable tables from validated public rows. No GPU or network access."""
from collections import Counter, defaultdict
import re
from statistics import median

from inventory import require

KNOWN = ("balanced", "performance")


def table(lines, titles, rows):
    def line(fields):
        require(len(fields) == len(titles), "wrong number of cells")
        return "| " + " | ".join(str(x).replace("|", r"\|") for x in fields) + " |"
    lines.extend(["", line(titles), line(["---"] * len(titles))])
    lines.extend(line(cells) for cells in rows)
    lines.append("")


def number(value):
    return f"{value:.5g}"


def spread(values):
    if not values:
        return "—"
    if len(values) == 1:
        return number(values[0])
    return f"{number(median(values))} [{number(min(values))}, {number(max(values))}]"


def series(jobs):
    result = defaultdict(list)
    for row in jobs.values():
        m = re.fullmatch(r"(.+?)-([1-9]\d*)-(.+)", row["name"])
        # Some HTTP jobs are scheduled with the model download group.
        family = "service" if row.get("script") == "service" else row["group"]
        if m and m[1] == family:
            result[m[1], m[3]].append(row)
    return result


def split(rows):
    # Never combine unknown modes or combine a partial cohort without the counts.
    for mode in KNOWN:
        valid = [r for r in rows if r["state"] == "collected" and r["mode"] == mode]
        if valid:
            yield mode, valid
    dropped = sum(r["state"] != "collected" or r["mode"] not in KNOWN for r in rows)
    if dropped:
        yield f"excluded ({dropped})", []


def column(rows, spec):
    values = []
    for row in rows:
        if spec.startswith("#"):
            x = row["values"].get(spec[1:])
            if x is not None:
                values.append(x)
        else:
            key = spec.removeprefix("/")
            if key in row["metrics"]:
                ms, count, unit = row["metrics"][key]
                values.append(1000 * count / ms if spec.startswith("/") else ms / count)
    if not values:
        return "—"
    if len(values) != len(rows):
        return f"— ({len(values)}/{len(rows)} present)"
    return spread(values)


def workloads(lines, cohorts, names, title, note, fields):
    selected = sorted(k for k in cohorts if k[0] in names)
    if not selected:
        return
    lines.extend(["## " + title, "", note])
    def rows():
        for group, key in selected:
            jobs = cohorts[group, key]
            for mode, data in split(jobs):
                yield [f"{group}-N-{key}", mode, f"{len(data)}/{len(jobs)}",
                       *(column(data, k) for k in fields.values())]
    table(lines, ["Job", "Mode", "Used", *fields], rows())


def percentage(item):
    if "delta_pct" not in item:
        return "—"
    return f"{item['delta_pct']:+.2f}% [{item['lower']:+.2f}, {item['upper']:+.2f}]"


def image_checks(lines, jobs):
    samples = defaultdict(list)
    for j in jobs.values():
        if j["script"] != "media" or j["state"] != "collected":
            continue
        args, v = j["args"], j["values"]
        mode = args[args.index("--mode") + 1]
        if mode in ("tiny", "sd"):
            arch = args[args.index("--arch") + 1] if mode == "tiny" else "sd"
            samples[mode, arch, v["width"], v["batch"], v["steps"]].append(j)
    if not samples:
        return
    lines.extend(["## Image checks", "",
                  "The reference is the first FP16 run of the same model, size, batch and step count, "
                  "preferring no warmup and resident weights. The reference itself is omitted. "
                  "Errors compare corresponding RGB channel values on the 0–255 scale. "
                  "Tiny models train separately in every process. These differences do not "
                  "measure perceptual quality."])
    rows = []
    for (_, _, width, batch, _), group in sorted(samples.items()):
        controls = [j for j in group if "w4a16" not in j["args"]]
        controls.sort(key=lambda j: (j["values"]["warmup"], j["values"].get("staged", 0), j["name"]))
        for j in group:
            v = j["values"]
            require(v["references"] == len(controls), "wrong image reference count")
            if not controls:
                rows.append([j["name"], "unavailable", "—", "—", "—"])
                continue
            ref = controls[0]["name"]
            count, peak = v["rgb_channels"], v["rgb_max"]
            total, square = v["rgb_absolute"], v["rgb_squared"]
            require(all(type(n) is int for n in (width, batch, count, total, square, peak))
                    and width > 0 and batch > 0 and count == 3 * batch * width**2
                    and 0 <= peak <= 255 and peak <= total <= peak * count
                    and max(total, peak**2) <= square <= peak * total and total**2 <= square * count,
                    "inconsistent pixel totals")
            require(v["self_reference"] == int(j["name"] == ref), "different image control")
            if j["name"] == ref:
                require(peak == 0, "nonzero reference error")
            else:
                rows.append([j["name"], ref, number(total / count), number((square / count)**.5), peak])
    if rows:
        table(lines, ["Job", "Reference", "Mean absolute", "RMS", "Max"], rows)
    else:
        lines.extend(["", "Only reference images are available.", ""])


def availability(lines, jobs):
    counts = Counter(j["state"] for j in jobs.values())
    registered = len(jobs)
    lines.extend(["## Collection status", "",
                  f"Of {registered} registered jobs, {counts['collected']} completed collection "
                  "and replay. Completion alone does not establish repeatability, numerical "
                  "equivalence or a speed change."])
    rows = [[name, j["state"], j["reason"], j["exit"] if j["exit"] is not None else "—"]
            for name, j in jobs.items() if j["state"] != "collected"]
    if rows:
        table(lines, ["Job", "State", "Reason", "Exit"], rows)
    else:
        lines.append("")


def builtin_tables(data):
    """Regenerate the two baseline tables from the actual timing denominators."""
    from protocol import SUITE
    cli = data["jobs"]["cli-recovery"]
    require(cli["script"] == "pairs" and cli["state"] == "collected"
            and cli["mode"] == "performance", "missing repeatability check")
    cases = {"resnet": "ResNet", "convnext": "ConvNeXt", "siren": "SIREN",
             "exotic-llama": "Exotic LLaMA"}
    require(set(SUITE) == cases.keys(), "review the built-in network list")
    replay, training = [], []

    def describe(values):
        return f"{median(values):.4f} [{min(values):.4f}, {max(values):.4f}]"

    for key, label in cases.items():
        batch, steps = SUITE[key]
        control = data["comparisons"]["cli-recovery", key]
        require(control["clock"] == "step" and control["scope"] == "control"
                and control["mode"] == "performance" and control["comparable"]
                and control["pairs"] == 6, "ineligible A/A series")
        samples = control["samples_ms"]
        require(len(samples) == 12, "incomplete CLI evidence")
        replay.append([label, batch, steps, len(samples), describe(samples),
                       percentage(control), control["decision"]])
        values = []
        for i in range(1, 4):
            row = data["jobs"][f"train-{i}-builtin-{key}"]
            require(row["state"] == "collected" and row["mode"] == "performance"
                    and row["script"] == "train" and row["values"]["batch"] == batch
                    and row["values"]["warmup_updates"] == 2, "training protocol changed")
            ms, count, unit = row["metrics"]["pipeline"]
            require(unit == "step" and count == row["values"]["steps"] == steps,
                    "invalid training step count")
            values.append(ms / count)
        training.append([label, batch, count, len(values), describe(values)])
    shared = ["Network", "Batch", "Steps/run", "Runs", "ms/step, median [min, max]"]
    lines = []
    table(lines, [*shared, "A/A change (%) [interval]", "Control"], replay)
    first = "\n".join(lines).strip()
    lines = []
    table(lines, shared, training)
    return first, "\n".join(lines).strip()


def cli_controls(lines, data):
    rows = []
    for (name, key), result in data["comparisons"].items():
        job = data["jobs"][name]
        if job["script"] != "pairs" or result["scope"] != "control":
            continue
        require(result["clock"] == "step", "expected CLI step timing")
        times = [number(result[k] / 1000) if result["decision"] == "stable" else "—"
                 for k in ("a", "b")]
        rows.append([name, key, result["mode"], result["pairs"], *times,
                     percentage(result), result["decision"]])
    if rows:
        lines.extend(["## CLI repeatability", "",
                      "Both sides used the same CLI executable. Their times measure "
                      "repeatability on the four built-in networks. The separate training "
                      "driver below has its own initialization and timing boundaries."])
        table(lines, ["Job", "Network", "Mode", "Pairs", "First ms/step", "Second ms/step",
                      "Paired change (%)", "Control"], rows)


def compare(lines, data):
    lines.extend(["## Paired workloads", "",
                  "The two letters after f select engines, for example fBC compares B with C. "
                  "Training API and pipeline times are per update. Decode is per decision after "
                  "prefill. Prefill and generation cover one request each. Side medians are in "
                  "microseconds. The percent change is the median of paired time changes with "
                  "its sign interval. Interpret the decision before the numbers. "
                  "Ineligible and incomparable series do not support speed claims."])
    jobs = data["jobs"]
    comparisons = data["comparisons"]
    rows = []
    for name, job in jobs.items():
        if job["script"] != "full" or not job["control"]:
            continue
        if job["state"] != "collected":
            rows.append([name, "—", "—", "—", 0, "—", "—", "—", job["state"]])
            continue
        for (label, key), result in comparisons.items():
            if name != label:
                continue
            ctrl = comparisons[job["control"], key]
            eligible = result["decision"] in {"clear", "over", "miss", "uncertain"}
            def side(key):
                return number(result[key]) if eligible else "—"
            rows.append([name, result["clock"], result["mode"], ctrl["decision"],
                         result["pairs"], side("a"), side("b"),
                         percentage(result) if eligible else "—", result["decision"]])
    table(lines, ["Job", "Clock", "Mode", "Control", "Pairs", "First µs", "Second µs",
                  "Paired change (%)", "Decision"], rows)


def cover(lines, data):
    lines.extend(["## Paired kernels", "",
                  "Counts refer to distinct comparison keys. Each row has one family, "
                  "criterion and prior cohort. A clear target reached the speed goal. "
                  "A clear protected key met the regression limit. The other columns "
                  "retain every undecided, missed, failed and unavailable outcome."])
    buckets = defaultdict(Counter)
    over = []
    for key, name in sorted(data["requested"].items()):
        job = data["jobs"][name]
        result = data["comparisons"].get((name, key))
        if result:
            decision, scope = result["decision"], result["scope"]
            if decision == "over":
                over.append([name, key, scope, result["clock"], percentage(result)])
        else:
            scope, decision = "—", job["state"]
        buckets[key.split(":", 1)[0], job["group"], scope][decision] += 1
    outcomes = sorted({k for values in buckets.values() for k in values})
    rows = [[*key, sum(values.values()), *(values[k] for k in outcomes)]
            for key, values in sorted(buckets.items())]
    table(lines, ["Family", "Cohort", "Scope", "Registered", *outcomes], rows)
    if over:
        lines.extend(["### Confirmed over the limit in this series", "",
                      "The lower endpoint exceeds +2%. These are workload observations. "
                      "They do not identify the cause of the difference."])
        table(lines, ["Job", "Key", "Scope", "Clock", "Paired change (%)"], over)


def render(data):
    manifest = data["manifest"]
    tag = manifest["refs"]["C"][:12]
    jobs = data["jobs"]
    lines = ["# Benchmark tables", "",
             f"Measured revision [{tag}](runs/{tag}/manifest.json). "
             "See the [measurement report](../docs/BENCHMARKS.md) for hardware, "
             "versions, limitations and interpretation.", "",
             "The tables use [job records](runs/" + tag + "/series.jsonl) and "
             "[paired observations](runs/" + tag + "/pairs.jsonl). "
             "Run `python -B scripts/bench/publish.py`"
             " from the project root to verify the tables. Replace N in a job "
             "name with the repetition number starting at 1. A dash means the "
             "metric is absent or cannot be combined.", "",
             "Single-revision observations show median [minimum, maximum] over "
             "complete runs in one power mode. Used counts show the number summarized "
             "out of the number planned. Excluded rows retain missing, failed or "
             "mode-ambiguous jobs in the denominator. The ranges are descriptive. "
             "Paired tables use separate controls and sign intervals.", ""]
    availability(lines, jobs)
    cli_controls(lines, data)
    compare(lines, data)
    cover(lines, data)
    groups = series(jobs)
    def add(names, title, note, fields):
        workloads(lines, groups, names.split(), title, note, fields)
    add("train", "Training and encoder inference",
        "Training steps include the optimizer. The encoder measures forward calls only. "
        "Pipeline also includes "
        "data preparation where applicable. Tiny runs show the initial training phase. "
        "The public records retain separate resumed timings.",
        {"API ms/step": "step", "Pipeline ms/step": "pipeline", "Tiny ms/step": "training.step",
         "Final loss": "#last_loss", "Tiny final loss": "#training.last_loss"})
    add("align", "Adapter training and alignment",
        "Preparation, optimization and, where applicable, rollout are parts of "
        "the pipeline. Generated counts cover measured rollouts. Reload is checked separately.",
        {"Pipeline ms/step": "pipeline", "Prepare ms/step": "prepare",
         "Call ms/step": "call", "Rollout ms/step": "rollout", "Generated": "#generated"})
    add("language large qwen17 qwen17fp16 qwen3gg awq gptq smolgg", "Language workloads",
        "Forward, optimizer steps and generation use different denominators. "
        "The generation rate divides the output count by prefill plus decode. "
        "Decode excludes the first decision. Mean negative log likelihood (NLL) "
        "covers 16 fixed targets. Compare it only within the same model and tokenization.",
        {"Forward ms/batch": "forward", "API ms/step": "step", "Prefill ms": "prefill",
         "Decode ms/decision": "decode", "Output tokens/s": "/output", "NLL": "#nll"})
    add("paged", "Paged decode loop",
        "Each step processes a batch. Rates use the recorded aggregate token count.",
        {"Batch ms": "batch", "Tokens/s": "/token", "History": "#history", "Pages": "#pages"})
    add("service", "HTTP service",
        f"The [request records](runs/{tag}/requests.jsonl) omit prompts and identifiers. "
        "Each completed request uses a separate connection. Throughput uses total "
        "client wall time. Each latency percentile is computed within one run before "
        "summarizing across runs. Only streaming jobs expose first content at the client. "
        "p95 requires at least 20 completions and p99 requires at least 100.",
        {"Requests": "#completed", "Tokens/s": "/token", "Queue p50 ms": "server_queue.p50",
         "First content p50 ms": "client_first_content.p50", "Client p95 ms": "client.p95",
         "Client p99 ms": "client.p99"})
    add("media sd", "Media workloads",
        "Speech and vision show request time. Speech word error rate (WER) is a fraction "
        "on one clip. Diffusion reports a generation batch and its per-image cost. "
        "Tiny model updates have a separate denominator.",
        {"Request ms": "total", "WER": "#wer", "Update ms": "update",
         "Generate ms/batch": "generation", "Generate ms/image": "image"})
    image_checks(lines, jobs)
    add("startup", "Startup and restart",
        "The first materialization in each process includes its own cache state. "
        "The ready time stops before the first execution. The last column reports "
        "the mean per steady step within each restart process.",
        {"Cold ready ms": "cold.0.ready", "Restart ready ms": "restart.0.ready",
         "Edit ready ms": "edit.0.ready", "Restart first ms": "restart.0.first",
         "Restart steady ms/step": "restart.0.steady"})
    if ("audit", "nine") in groups:
        lines.extend(["## Audit event measurements", "",
                      "Times are per launch, in milliseconds. Only compare alternatives "
                      "for the same input and shape."])
        runs = groups["audit", "nine"]
        fields = sorted({k for r in runs for k in r["metrics"]})
        rows = [[key, mode, len(valid), column(valid, key)]
                for mode, valid in split(runs) for key in fields if valid]
        if rows:
            table(lines, ["Shape and path", "Mode", "Runs", "Event ms"], rows)
        else:
            lines.extend(["No complete mode-qualified audit series.", ""])
    if "rebuild" in jobs:
        r = jobs["rebuild"]
        lines.extend(["## Local builds", "",
                      "One isolated build sequence. These durations include host work. "
                      "CI runner seconds are a different measurement."])
        if r["state"] == "collected":
            table(lines, ["Build", "Mode", "Seconds"],
                  [[k, r["mode"], number(v[0] / (1000 * v[1]))] for k, v in sorted(r["metrics"].items())])
        else:
            lines.extend(["", "Build state " + r["state"] + ".", ""])
    return "\n".join(lines).rstrip() + "\n"
