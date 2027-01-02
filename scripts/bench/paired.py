"""Paired time estimates and conservative per-workload reporting rules."""
import math
from fractions import Fraction
from statistics import median

from inventory import require
from protocol import finite
from telemetry import power_mode


def sign_interval(count):
    """Zero-based outer rank and nominal two-sided coverage of the sign interval."""
    require(type(count) is int and 0 < count <= 4096, "invalid pair count")
    total = 1 << count
    rank = tail = 0
    while 40 * (tail + math.comb(count, rank)) <= total:
        tail += math.comb(count, rank)
        rank += 1
    return (rank - 1, 100 * (1 - 2 * tail / total)) if rank else (None, None)


def estimate(rows, *, legacy=False):
    """Each input is (order, A duration, B duration). Both durations must use one unit."""
    n = len(rows)
    rank, coverage = sign_interval(n)
    require([t[0] for t in rows] == ["AB" if i % 2 == 0 else "BA" for i in range(n)],
            "missing or disordered pair")
    require(all(finite(a) and finite(b) and min(a, b) > 0 for _, a, b in rows),
            "invalid duration")
    # Compare to inclusive boundaries before rounding or printing percentages.
    ratios = [b/a if legacy else Fraction(str(b)) / Fraction(str(a)) for _, a, b in rows]
    pct = [100 * (x - 1) for x in ratios]
    center = median(pct)
    values = sorted(pct)
    lo = values[rank] if rank is not None else None
    hi = values[-1-rank] if rank is not None else None
    per_order = {order: float(median(pct[i::2])) if i < n else None
                 for i, order in enumerate(("AB", "BA"))}
    def convert(v):
        return float(v) if v is not None else None
    return dict(pairs=n, a=median(a for _, a, _ in rows), b=median(b for _, _, b in rows),
                absolute=median(b-a for _, a, b in rows), speedup=float(median(1/x for x in ratios)),
                delta_pct=float(center), mad_pp=float(median(abs(x-center) for x in pct)),
                by_order=per_order, lower=convert(lo), upper=convert(hi), coverage_pct=coverage,
                min_pct=float(values[0]), max_pct=float(values[-1]))


def classify(stats, scope):
    require(scope in ("target", "protected", "control"), "unknown criterion")
    lo, hi = stats["lower"], stats["upper"]
    if lo is None or hi is None:
        return "descriptive"
    require(finite(lo) and finite(hi) and lo <= stats["delta_pct"] <= hi,
            "invalid confidence interval")
    if scope == "control":
        return "stable" if lo >= -2 and hi <= 2 else "unstable"
    limit = -3 if scope == "target" else 2
    if hi <= limit:
        return "clear"
    if lo > 2:
        return "over"
    if scope == "target" and lo > limit:
        return "miss"
    return "uncertain"


def evaluate(rows, scope, modes, control=None):
    """Keep unqualified observations. Require one direct mode for the entire series."""
    values = []
    strata = []
    for data in rows:
        a, b = data["A"], data["B"]
        order = data["order"]
        require(order in ("AB", "BA"), "unknown order")
        require(data[order[0]]["end_ns"] <= data[order[1]]["start_ns"], "overlapping workers")
        require(a["checked"] is True and b["checked"] is True, "failed correctness check")
        strata.append(power_mode(modes, data[order[0]]["start_ns"], data[order[1]]["end_ns"]))
        values.append((order, a["time"], b["time"]))
    if len(set(strata)) != 1 or "mixed" in strata:
        return dict(pairs=len(rows), scope=scope, mode="mixed", modes=strata, decision="ineligible")
    result = estimate(values)
    result["modes"] = strata
    result["mode"] = strata[0] if len(set(strata)) == 1 else "mixed"
    result["scope"] = scope
    result["decision"] = classify(result, scope)
    if result["mode"] not in ("performance", "balanced"):
        result["decision"] = "ineligible"
    elif scope != "control" and result["pairs"] >= 6:
        if not control or control["mode"] != result["mode"] or control["scope"] != "control":
            result["decision"] = "missing-control"
        elif control["decision"] != "stable":
            result["decision"] = "unstable"
    return result


def confirm(first, second):
    require(first["scope"] == second["scope"] and first["pairs"] == 6
            and second["pairs"] == 12, "invalid confirmation plan")
    if first["mode"] != second["mode"]:
        return "ineligible"
    a, b = first["decision"], second["decision"]
    if a == b:
        return a
    if a == "uncertain" and b in {"clear", "miss", "over"}:
        return b
    return "uncertain"


def nearest_rank(values, percentile):
    minimum = {50: 1, 95: 20, 99: 100}
    require(percentile in minimum and all(finite(x) and x >= 0 for x in values),
            "invalid request observations")
    if len(values) < minimum[percentile]:
        return None
    return sorted(values)[math.ceil(len(values) * percentile / 100) - 1]
