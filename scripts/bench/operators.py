"""Remaining resident workloads. Names are the unique identifiers in coverage.csv."""
import re

from attention import table
from inventory import require


def network(row):
    match = re.fullmatch(r"([QGU])([BF])(\d+)T(\d+)H(\d+)([FB])", row["workload"])
    require(match, "unknown graph")
    op, dtype, d, seq, h, phase = match.groups()
    d, seq, h = map(int, (d, seq, h))
    require((row["family"] == "PR16") == (op == "Q") and min(d, seq, h) > 0, "wrong operation")
    pre = ""
    if op == "Q":
        node = f"a: QKNorm(d={d})"
        route = "qknorm"
    else:
        pre = ("defop SameDecay(a) = sigmoid(a)\n"
               "defop SameState(s,k,v,u,g,b) = g*s + b*k*(v-g*u)\n")
        option = "decay=SameDecay" if op == "G" else "state_update=SameState"
        node = f"s: GatedDeltaNet(heads={h}, d={d}, {option})"
        route = "state" if op == "U" else ("wy" if seq >= 32 and d <= 128 else "decay")
    pre += "dtype: " + ("bf16" if dtype == "B" else "fp16") + "\n"
    dsl = f"{pre}input: 1x{seq}x{d*h}\nflow:\n  {node}\n"
    return dict(row, route=route, direction=phase, clock="event", dsl=dsl,
                warmup=30, context=0, calls=1, elements=seq*d*h,
                bf16=int(dtype == "B"), window=0, causal=0)


def paged(row):
    match = re.fullmatch(r"(?:M(\d+))?(sample|decode)(\d+)B(\d+)", row["workload"])
    require(match, "unknown paged program")
    seq, op, cap, batch = match.groups()
    limit, cap, batch = int(seq or 64), int(cap), int(batch)
    steps = 5 + 5 * row["iterations"]
    require(1 <= batch <= limit <= 64 and steps <= cap, "invalid paged capacity")
    return dict(row, route="paged", clock="wall", warmup=5, calls=1, steps=steps,
                capacity=cap, limit=limit, batch=batch, sample=int(op == "sample"),
                defaults=int(bool(seq)))


def sample(row):
    match = re.fullmatch(r"s(\d+)_(\d+)_(\d+)_(9|10)", row["workload"])
    require(match, "unknown sample program")
    pattern, n, k, p = map(int, match.groups())
    require(pattern <= 5 and 1 < n <= 131072 and 0 <= k <= n, "invalid sampling shape")
    return dict(row, route="sample", clock="event", calls=1,
                warmup=10 if row["source"] == "bench.cu" else 30, pattern=pattern,
                vocab=n, top_k=k, top_p_tenths=p)


def local(row):
    name = row["workload"]
    mixed = re.fullmatch(r"var(Concat|Shared|Parts)(\d+)x(\d+)", name)
    plain = re.fullmatch(r"(fresh)?(sum|concat|parts|bound)([FB])(\d+)x(\d+)(Alias)?", name)
    fresh = alias = bf16 = 0
    if mixed:
        op, count, rows = mixed.groups()
        split = op == "Parts"
        concat = op == "Concat"
    else:
        require(plain, "unknown local TP shape")
        new, op, fp, count, n, shared = plain.groups()
        require(int(n) % 32 == 0, "unaligned TP rows")
        rows, fresh, alias = int(n) // 32, int(bool(new)), int(bool(shared))
        bf16, split, concat = int(fp == "B"), op in ("parts", "bound"), op == "concat"
    require(1 <= int(count) <= 5 and 0 < int(rows) <= 8192, "invalid partition")
    return dict(row, route="tp", clock="first" if fresh else "wall",
                warmup=0 if fresh else 5, calls=1, rows=int(rows), shards=int(count),
                mixed=int(bool(mixed)), bf16=bf16, alias=alias, split=int(split), concat=int(concat))


def operators():
    fn = {"PR13": local, "PR15": paged, "PR16": network, "PR17": sample, "PR18": network}
    items = table("operators", set(fn), 1443, 467)
    return {key: fn[key[0]](row) for key, row in items.items()}


def instruction(case):
    params = {
        "tp": "tp {iterations} {warmup} {shards} {rows} {concat} {mixed} {bf16} {alias} {split}",
        "paged": "paged {iterations} {capacity} {limit} {batch} {sample} {defaults}",
        "sample": "sample {iterations} {warmup} {pattern} {vocab} {top_k} {top_p_tenths}",
    }
    return params[case["route"]].format(**case)


def check(case, a, b, phase):
    for row in (a, b):
        require(row["kind"] == phase and row["route"] == case["route"], "wrong worker or phase")
        if phase == "end":
            require(row["checked"] is True, "missing control")
        elif case["route"] == "tp":
            require(row["devices"] == 1 and row["shards"] == case["shards"], "wrong layout")
        elif case["route"] == "sample":
            require(row["vocab"] == case["vocab"] and row["pattern"] == case["pattern"],
                    "wrong distribution")
        else:
            require(row["limit"] == case["limit"] and row["batch"] == case["batch"]
                    and row["capacity"] == case["capacity"] and row["steps"] == case["steps"],
                    "wrong decode geometry")
    require(a == b, "different operator outputs or configuration")
