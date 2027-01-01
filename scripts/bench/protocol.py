"""Strict local JSON and timing contracts shared by benchmark tools."""
import hashlib
import json
import math
from pathlib import Path

from inventory import require

SUITE = {"resnet": (512, 200), "convnext": (256, 200),
         "siren": (1024, 300), "exotic-llama": (32, 100)}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def unique(items):
    obj = {}
    for key, value in items:
        require(key not in obj, f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def float_value(text):
    value = float(text)
    require(finite(value), f"non-finite number {text}")
    return value


def parse(text):
    return json.loads(text, object_pairs_hook=unique, parse_float=float_value,
                      parse_constant=float_value)


def read(path):
    return parse(Path(path).read_text(encoding="utf-8"))


def write(path, obj):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(obj, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def positive_int(n):
    return type(n) is int and n > 0


def doctor(data):
    require(isinstance(data, dict) and data.get("ok") is True and not data.get("error"),
            "doctor reported failure")
    for field in ("version", "gpu_name", "nvrtc_version"):
        text = data.get(field)
        require(isinstance(text, str) and text.strip() and text.isprintable(),
                f"bad doctor field {field}")
    for field in ("gpu_count", "sm_major", "sm_count", "cuda_driver_version",
                  "cuda_runtime_version"):
        require(positive_int(data.get(field)), f"bad doctor field {field}")
    minor = data.get("sm_minor")
    require(type(minor) is int and 0 <= minor <= 9, "invalid SM")
    require(finite(data.get("vram_total_mb")) and data["vram_total_mb"] > 0, "invalid VRAM")
    return data


def timings(data, expected):
    """Expected maps each case ID to (batch, steps, warmup, mode)."""
    require(expected and isinstance(data, dict) and data.get("schema") == "tokamak.timing.v1",
            "wrong timing version or empty selection")
    cases = data.get("cases")
    require(isinstance(cases, list) and len(cases) == len(expected), "wrong case count")
    rows = {}
    for row in cases:
        require(isinstance(row, dict), "bad timing row")
        key = row.get("id")
        require(isinstance(key, str) and key in expected and key not in rows, f"unexpected case {key}")
        for field in ("steps", "batch", "arena_bytes"):
            require(positive_int(row.get(field)), f"{key}: invalid {field}")
        for field in ("warmup", "groups"):
            require(type(row.get(field)) is int and row[field] >= 0, f"{key}: invalid {field}")
        recipe = (row["batch"], row["steps"], row["warmup"], row.get("mode"))
        require(recipe == tuple(expected[key]), f"{key}: mismatched recipe {recipe}")
        choices = ("SGD", "AdamW") if row["mode"] == "train" else ("none",)
        require(row.get("optimizer") in choices, f"{key}: wrong optimizer")
        for field in ("init_ms", "save_ms", "release_ms"):
            require(finite(row.get(field)) and row[field] >= 0, f"{key}: invalid {field}")
        for field in ("elapsed_ms", "ms_per_step", "samples_per_second"):
            require(finite(row.get(field)) and row[field] > 0, f"{key}: invalid {field}")
        ms = row["elapsed_ms"] / row["steps"]
        require(math.isclose(ms, row["ms_per_step"], rel_tol=1e-10)
                and math.isclose(1000 * row["batch"] / ms,
                                 row["samples_per_second"], rel_tol=1e-10),
                f"{key}: inconsistent rates")
        rows[key] = row
    return rows


def suite():
    return {name: (batch, steps, 1, "train") for name, (batch, steps) in SUITE.items()}
