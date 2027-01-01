"""Replayable token, prefill, speculative, quantization and full forward benchmarks."""

import argparse
import json
from pathlib import Path
import shutil

from inventory import DATA, models, require
from preflight import inspect
from protocol import finite, positive_int, read, write
from work import execute, replay


# These are new recipes at historical scales. Original binaries and tokens are unknown.
SYNTHETIC = {"scale787": (16, 2048, 5632, 32000, 32, 8),
             "scale91": (8, 1024, 2688, 4096, 16, 4)}
QUANT = ("fp16", "w4a16", "w8a16", "fp8_e4m3", "fp8_e5m2")
KV = ("fp16", "int8", "int4")
MODES = ("forward", "fixed", "natural", "ngram", "draft", "json", "train")


def dsl(name, q, kv, train=False):
    depth, d, ff, vocab, h, kh = SYNTHETIC[name]
    precision = "bf16" if q == "bf16" else "fp16"
    fmt = f"quant: {q}(group=128)\n" if q in QUANT[1:] else ""
    opt = "optimizer: AdamW(beta1=0.9, beta2=0.95, grad_clip=1.0)\n" if train else ""
    loss = " -> SoftmaxCE" if train else ""
    return f"""input: tokens 128
dtype: {precision}
prng: pcg32
{fmt}{opt}kv_quant: {kv}
flow:
  embed: Embedding(vocab={vocab}, dim={d})
  layer x {depth}: {{
    attn: {{
      branch: RMSNorm(1e-5) -> {{
        q: FC({d}, bias=false) -> RoPE(theta=10000)
        k: FC({kh * 64}, bias=false) -> RoPE(theta=10000)
        v: FC({kh * 64}, bias=false)
      }} -> GQA(q={h}, kv={kh}, d=64, causal=true) -> FC({d}, bias=false)
      skip: Identity
    }} -> Add
    ffn: {{
      branch: RMSNorm(1e-5) -> {{
        gate: FC({ff}, bias=false) -> SiLU
        up: FC({ff}, bias=false)
      }} -> Mul -> FC({d}, bias=false)
      skip: Identity
    }} -> Add
  }}
  norm: RMSNorm(1e-5)
  head: FC({vocab}, tie=embed, bias=false){loss}
"""


def asset(name, root, free, expected):
    require(name in expected, f"unknown model {name}")
    directory = root / name.split("/")[1]
    entry = expected[name]
    receipt = inspect(directory, entry, free, 256 * 1024**2)
    require(receipt["status"] == "ready", f"blocked: {name} {receipt.get('reason')}")
    paths = [directory / p for p in entry["files"]]
    gguf = [p for p in paths if p.suffix == ".gguf"]
    require(len(gguf) <= 1, "choose a single GGUF variant")
    return (gguf[0] if gguf else directory), paths, receipt["revision"]


def validate(row, case):
    mode = case["mode"]
    n, q = case["steps"], case["quant"]
    require(positive_int(n) and 2 <= n <= 512 and q in (*QUANT, "bf16") and mode in MODES, "bad recipe")
    expected = "bf16" if q == "bf16" else "fp16"
    require(row["precision"] == expected and positive_int(row["sm"]), "precision mismatch")
    times = (("pipeline_ms", "call_ms", "weight_delta_l1", "grad_sq_sum") if mode == "train"
             else ("forward_ms", "logit_sq_sum") if mode == "forward"
             else ("prefill_ms", "target_ms", "decode_ms"))
    require(all(finite(row[k]) and row[k] > 0 for k in times), "invalid measurements")
    if mode == "train":
        require(row["batch"] == 8 and row["steps"] == n and row["warmup_updates"] == 2
                and row["updates"] == n and row["optimizer"] == "AdamW" and row["reloaded"]
                and row["tokens"] == n * 8 * 128 and row["weight_delta_l1"] > 0
                and row["grad_sq_sum"] > 0 and row["pipeline_ms"] >= row["call_ms"] > 0
                and len(row["loss"]) == n and all(finite(v) and v >= 0 for v in row["loss"]),
                "invalid AdamW result")
        return "adamw"
    kv = -1 if mode == "forward" else KV.index(case["kv"])
    require(finite(row["init_ms"]) and row["init_ms"] > 0 and row["kv"] == kv,
            "wrong cache or initialization")
    require(finite(row["nll"]) and row["nll"] >= 0, "invalid control loss")
    vocab = row["vocab"]
    require(positive_int(vocab) and vocab > 256, "bad vocabulary")
    counts = row["weights"]
    require(len(counts) == 5 and all(type(k) is int and k >= 0 for k in counts), "bad storage")
    index = QUANT.index(q) if q in QUANT else 0
    require(counts[index] > 0 and all(v == 0 for j, v in enumerate(counts) if j and j != index),
            "requested storage not observed")
    require(len(row["quality_ids"]) == 48 and row["prompt"], "missing token control")
    for key in ("quality_ids", "prompt") if mode == "forward" else ("quality_ids", "prompt", "output"):
        require(all(type(i) is int and 0 <= i < vocab for i in row[key]), "token out of bounds")
    if mode in ("forward", "fixed"):
        require(len(row["prompt"]) == 128, "wrong prefix")
    if mode == "forward":
        require(row["iterations"] == n and row["outputs"] == 128 * vocab
                and row["forward_ms"] > 0 and row["logit_sq_sum"] > 0, "incomplete forward")
    else:
        decisions, stop = row["decisions"], row["stop"]
        require(positive_int(decisions) and decisions <= n and row["output"]
                and len(row["output"]) + int(stop == "eos") == decisions, "token accounting")
        require((stop == "limit" and decisions == n and mode != "json")
                or (stop == "eos" and mode not in ("fixed", "json"))
                or (stop == "json" and mode == "json"), "truncated output")
        require(row["prefill_ms"] >= row["target_ms"] > 0 and row["decode_ms"] > 0
                and row["graph"] is True, "bad sampling window")
        require(all(type(row[k]) is int and row[k] >= 0 for k in ("accepted", "proposed", "spec_calls"))
                and row["accepted"] <= min(row["proposed"], decisions),
                "bad speculative counts")
        if mode in ("draft", "ngram"):
            require(row["proposed"] > 0 and row["spec_calls"] > 0, "no speculative work")
        else:
            require(row["proposed"] == row["spec_calls"] == 0, "unexpected speculation")
    # tkm_gpu_fp8_cublaslt_gemm refuses SM < 89. A newer device alone does not prove dispatch.
    if index in (3, 4):
        return "dequant-fallback" if row["sm"] < 89 else "fp8-dispatch-unverified"
    return "storage-checked"


def lossless(control, observed):
    left, spec, a = control
    right, other, b = observed
    require(spec["mode"] == "natural" and other["mode"] in ("ngram", "draft"),
            "need greedy and speculative runs")
    for key in ("model", "revision", "quant", "kv", "steps", "binary"):
        require(spec[key] == other[key], f"different {key}")
    for key in ("prompt", "output", "stop", "decisions", "quality_ids", "sm"):
        require(left[key] == right[key], f"lossless comparison failed at {key}")
    require(a["exit_code"] == b["exit_code"] == 0, "failed process")


def result(folder):
    row, spec, receipt = replay(folder)
    check = validate(row, spec)
    if spec["mode"] == "json":
        require(isinstance(read(folder / "generated.json"), dict), "invalid JSON object")
    print(json.dumps(dict(status=check, result=row), allow_nan=False))
    return row, spec, receipt


def collect(folder, exe, model, root, quant, kv, mode, n, draft=None):
    from protocol import digest
    require(quant in (*QUANT, "bf16") and mode in MODES and 2 <= n <= 512 and kv in KV, "invalid recipe")
    require(bool(draft) == (mode == "draft"), "draft model mismatch")
    assets, extra = [], []
    spec = dict(model=model, quant=quant, kv=kv, mode=mode, steps=n, binary=digest(exe))
    folder = folder.resolve()
    if model in SYNTHETIC:
        require((model == "scale787" and mode == "fixed" and quant in QUANT[:3])
                or (model == "scale91" and kv == "fp16" and
                    (mode == "forward" or (mode == "train" and quant in ("fp16", "bf16")))),
                "unsupported synthetic recipe")
        path = folder.with_name(folder.name + ".tkm")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf8", newline="\n") as handle:
            handle.write(dsl(model, quant, kv, mode == "train"))
        assets.append(path)
        spec["revision"] = digest(path)
    else:
        require(root is not None and mode not in ("forward", "train") and quant in QUANT[:3],
                "choose a pinned language asset and a supported generation mode")
        root = root.resolve(strict=True)
        entries = models(DATA / "models.csv")
        free = shutil.disk_usage(root).free
        path, assets, spec["revision"] = asset(model, root, free, entries)
        if draft:
            draft_path, draft_files, spec["draft_revision"] = asset(draft, root, free, entries)
            spec["draft"] = draft
            assets.extend(draft_files)
            extra.append(draft_path)
    args = [path, "tokens", 8, 2, n, 1] if mode == "train" else [path, quant, kv, mode, n, *extra]
    execute(folder, exe, args, spec, assets, outputs=("generated.json",) if mode == "json" else ())
    data = result(folder)
    write(folder / "result.json", data[0])
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--exe", type=Path)
    ap.add_argument("--assets", type=Path)
    ap.add_argument("--model")
    ap.add_argument("--quant", choices=(*QUANT, "bf16"), default="fp16")
    ap.add_argument("--kv", choices=KV, default="fp16")
    ap.add_argument("--mode", choices=MODES, default="fixed")
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--draft")
    ap.add_argument("--control", type=Path)
    o = ap.parse_args()
    if o.exe:
        data = collect(o.folder, o.exe, o.model, o.assets, o.quant, o.kv, o.mode, o.steps, o.draft)
    else:
        data = result(o.folder)
    if o.control:
        lossless(result(o.control), data)
        print("Greedy and speculative token sequences match.")


if __name__ == "__main__":
    main()
