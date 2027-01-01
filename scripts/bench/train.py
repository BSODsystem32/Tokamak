"""Collect or replay a complete training or tensor inference call sequence."""

import argparse
import json
from pathlib import Path
import re

from inventory import require
from protocol import SUITE, finite, positive_int, write
from work import execute, replay


ROOT = Path(__file__).resolve().parents[2]
# ID -> model, kind, batch, timed steps. Each recipe has two separate warmups.
CASES = {
    "moe16": ("tiny_moe_lm", "tokens", 16, 100),
    "moe32": ("tiny_moe_lm", "tokens", 32, 100),
    "hybrid16": ("tiny_hybrid_ssm", "tokens", 16, 100),
    "llama32": ("tiny_llama_lm", "tokens", 32, 100),
    "llama-corpus": ("tiny_llama_lm", "tokens", 8, 100),
    "qlora": ("tiny_qlora_lm", "tokens", 4, 100),
    "dit16": ("tiny_dit_flow", "regression", 16, 100),
    "dit32": ("tiny_dit_flow", "regression", 32, 100),
    "unet16": ("tiny_unet_diffusion", "regression", 16, 100),
    "unet32": ("tiny_unet_diffusion", "regression", 32, 100),
    "encoder": ("tiny_vlm_encoder", "infer", 2, 100),
    "exotic": ("exotic_llama", "classify", 4, 100),
    "cifar-synthetic": ("resnet_cifar10", "classify", 32, 100),
    "mnist-synthetic": ("resnet_mnist", "classify", 32, 100),
    "cifar": ("resnet_cifar10", "cifar", 32, 100),
    "mnist": ("resnet_mnist", "mnist", 32, 100),
    "llama3-8b": ("llama3_style", "infer", 1, 10),
    **{"builtin-" + key: (key, "classify", *config) for key, config in SUITE.items()},
}
SEQ = {"tiny_moe_lm": 32, "tiny_hybrid_ssm": 32, "tiny_llama_lm": 64, "tiny_qlora_lm": 16}
# Just the 32 layers of Q/K/V/O and gate/up/down matrices plus the output head.
LLAMA_BYTES = 2 * (32 * (4096 * (8192 + 2048) + 4096 * 14336 * 3) + 4096 * 128256)


def literals(lines):
    return "".join(json.loads(line.strip().removesuffix(";")) for line in lines if line.strip())


def embedded(name):
    if name == "corpus":
        text = (ROOT / "examples/tiny_llm_train.c").read_text(encoding="utf8")
        code = text.split("static const char *FALLBACK_CORPUS =", 1)[1].split('";', 1)[0] + '"'
        return literals(code.splitlines())
    text = (ROOT / "src/main.c").read_text(encoding="utf8")
    block = text.split("static const BenchCase BENCH_SUITE[] = {", 1)[1].split("};", 1)[0]
    match = re.findall(r'^\s*"' + re.escape(name) + r'", "[^"]+", (\d+), (\d+),\s*\n'
                       r'((?:[ \t]*"(?:[^"\\]|\\.)*"\s*\n)+)', block, re.MULTILINE)
    require(len(match) == 1 and tuple(map(int, match[0][:2])) == SUITE[name], "built-in changed")
    return literals(match[0][2].splitlines())


def recipe(case, smoke=False):
    model, kind, batch, steps = CASES[case]
    return dict(id=case, model=model, kind=kind, batch=batch, steps=3 if smoke else steps,
                warmup=2, smoke=smoke, checkpoint=kind != "infer",
                source={"mnist": "idx", "cifar": "binary", "llama-corpus": "embedded-bytes"}
                .get(case, "synthetic"))


def validate(row, spec):
    require(spec == recipe(spec["id"], spec["smoke"]), "recipe changed")
    for key in ("steps", "batch", "warmup"):
        require(positive_int(row[key]) and row[key] == spec[key], f"wrong {key}")
    steps = spec["steps"]
    n = spec["batch"] * steps
    require(row["samples"] == n and row["tokens"] == SEQ.get(spec["model"], 0) * n,
            "wrong workload denominator")
    require(row["precision"] in ("fp16", "bf16") and positive_int(row["sm"])
            and type(row["strict"]) is bool, "missing build data")
    for field in ("init_ms", "call_ms", "pipeline_ms", "warmup_ms"):
        require(finite(row[field]) and row[field] > 0, f"bad {field}")
    require(row["call_ms"] <= row["pipeline_ms"], "inverted timer boundaries")
    if spec["kind"] == "infer":
        require(row["optimizer"] == "none" and row["updates"] == 0 and row["loss"] is None
                and positive_int(row["outputs"]) and finite(row["output_sq_sum"])
                and row["output_sq_sum"] > 0, "invalid inference")
    else:
        opt = "AdamW" if spec["kind"] in ("regression", "tokens") else "SGD"
        require(row["optimizer"] == opt and row["updates"] == steps
                and row["warmup_updates"] == spec["warmup"], "missed optimizer updates")
        require(isinstance(row["loss"], list) and len(row["loss"]) == steps
                and all(finite(v) and v >= 0 for v in row["loss"]), "invalid losses")
        require(row["reloaded"] is True, "checkpoint not verified")
        for field in ("lr", "weight_delta_l1", "grad_sq_sum", "save_ms", "load_ms"):
            require(finite(row[field]) and row[field] > 0, f"bad {field}")
    return row


def collect(case, exe, folder, data=(), smoke=False, vram=None):
    spec = recipe(case, smoke)
    model = spec["model"]
    count = {"cifar": 1, "mnist": 2}.get(case, 0)
    require(len(data) == count, f"{case} requires {count} data files")
    if model == "llama3_style":
        require(vram is not None and vram > LLAMA_BYTES,
                f"blocked: FP16 matrices alone need {LLAMA_BYTES} bytes plus workspace")
    inputs = [p.resolve(strict=True) for p in data]
    aux = folder.parent / (folder.name + "-inputs")
    if case.startswith("builtin-") or case == "llama-corpus":
        aux.mkdir(parents=True, exist_ok=False)
    if case.startswith("builtin-"):
        dsl = aux / (model + ".tkm")
        dsl.write_bytes(embedded(model).encode("utf8"))
    else:
        dsl = ROOT / "models" / (model + ".tkm")
    if case == "llama-corpus":
        inputs = [aux / "embedded.txt"]
        inputs[0].write_bytes(embedded("corpus").encode("utf8"))
    args = [dsl.resolve(), spec["kind"], spec["batch"], spec["warmup"], spec["steps"],
            int(spec["checkpoint"]), *(p.resolve() for p in inputs)]
    row, recorded, _ = execute(folder, exe, args, spec, [dsl, *inputs])
    validate(row, recorded)
    write(folder / "result.json", row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--exe", type=Path, help="linked train executable")
    parser.add_argument("--case", choices=sorted(CASES))
    parser.add_argument("--data", action="append", type=Path, default=[])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--free-vram-bytes", type=int)
    a = parser.parse_args()
    if a.exe:
        require(a.case, "choose a case")
        row = collect(a.case, a.exe, a.directory.resolve(), a.data, a.smoke, a.free_vram_bytes)
    else:
        require(not (a.case or a.data or a.smoke or a.free_vram_bytes), "replay needs only a directory")
        row, spec, _ = replay(a.directory)
        validate(row, spec)
    print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()
