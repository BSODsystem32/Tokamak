"""Reconstruct the attention programs from archived workload identifiers."""
import csv
from pathlib import Path
import re

from inventory import require

ROOT = Path(__file__).resolve().parents[2] / "benchmarks"
ATTENTION = {"PR10", "PR11a", "PR19 + PR11b", "PR12"}


def table(name, families, count, previous):
    def records(filename):
        with (ROOT / filename).open(encoding="utf-8", newline="") as source:
            yield from csv.DictReader(source)

    coverage = {(r["family"], r["workload"]): r for r in records("coverage.csv")
                if r["family"] in families}
    require(len(coverage) == count, "unexpected inventory")
    require(sum(r["baseline_status"] != "not_measured" for r in coverage.values()) == previous,
            "unexpected historical coverage")
    sources = {}
    for row in records(name + "-sources.csv"):
        key = row["source"]
        require(key not in sources and re.fullmatch(r"[a-f0-9]{64}", row["sha256"]),
                "invalid historical source")
        sources[key] = row["sha256"]
    result = {}
    for row in records(name + ".csv"):
        key = row["family"], row["workload"]
        require(key in coverage and key not in result, "unexpected or duplicate recipe")
        n = int(row["iterations"])
        require(0 < n <= 10000 and row["source"] in sources, "invalid recipe")
        result[key] = dict(coverage[key], source=row["source"],
                           original_sha256=sources[row["source"]], iterations=n)
    require(result.keys() == coverage.keys(), "missing workload")
    return result


def attention(row):
    family, name = row["family"], row["workload"]
    require(family in ATTENTION, "not an attention program")
    model = name.removeprefix("graph4_")
    calls = 4 if name != model else 1
    route, pre, dtype, args = "static", "", "", ""
    context = causal = window = 0
    heads = kv = 1
    # Original dtype is implicit FP16 for the single-head families.
    plain = re.fullmatch(r"([DC])(\d+)T(\d+)W(\d+)([FB]?)", model)
    group = re.fullmatch(r"W([cn])([BF])(\d+)T(\d+)W(\d+)H(\d+)([FB])", model)
    narrow = re.fullmatch(r"S([BF])(\d+)T(\d+)H(\d+)(?:V(\d+))?([FB])", model)
    cross = re.fullmatch(r"C([BF])(\d+)Q(\d+)K(\d+)H(\d+)(?:V(\d+))?([FB])", model)
    if plain:
        flag, d, seq, window, direction = plain.groups()
        d, seq, window = map(int, (d, seq, window))
        causal = int(flag == "C")
        if window or row["source"] == "twinedge.cu":
            args = f", window={window}"
        if family == "PR19 + PR11b":
            route, pre = "score", "defop IdentityScore(s) = s * 1.0\n"
            args += ", score=IdentityScore"
    elif group and family == "PR19 + PR11b":
        flag, dtype, d, seq, window, heads, direction = group.groups()
        d, seq, window, heads = map(int, (d, seq, window, heads))
        causal = int(flag == "c")
        route, pre = "score", "defop WindowScore(s) = s * 0.75\n"
        args = f", window={window}, score=WindowScore"
    elif narrow and family == "PR12":
        dtype, d, seq, heads, kv, direction = narrow.groups()
        d, seq, heads, kv = map(int, (d, seq, heads, kv or 1))
    elif cross and family == "PR12":
        dtype, d, seq, context, heads, kv, direction = cross.groups()
        d, seq, context, heads, kv = map(int, (d, seq, context, heads, kv or 1))
        route = "cross"
    else:
        raise ValueError(f"unknown shape {name}")
    require(min(d, seq, heads, kv) > 0 and heads % kv == 0, "invalid dimensions")
    require(direction or (family == "PR10" and calls == 1 and row["iterations"] == 1),
            "missing direction")
    if dtype:
        pre += "dtype: " + ("bf16" if dtype == "B" else "fp16") + "\n"
    if context:
        width = 64
        node = f"x: CrossGQA(q={heads}, kv={kv}, d={d}, ctx_dim=96)"
    else:
        width = heads * d
        node = (f"a: {{ q: FC({width}), k: FC({kv*d}), v: FC({kv*d}) }} -> "
                f"GQA(q={heads}, kv={kv}, d={d}, causal={'true' if causal else 'false'}{args})")
    dsl = f"{pre}input: 1x{seq}x{width}\nflow:\n  {node}\n"
    warm = (10 if row["source"] == "bench.cu" else 30) if direction else 6
    return dict(row, route=route, direction=direction or "FB", warmup=warm, calls=calls,
                clock="event" if direction else "submit", context=context, dsl=dsl,
                elements=seq * width, bf16=int(dtype == "B"), causal=causal, window=window)


def catalog():
    return {k: attention(v) for k, v in table("attention", ATTENTION, 1146, 402).items()}
