"""Exercise PEFT updates on the specified input, then check the reloaded tensors."""

import argparse
import json
from pathlib import Path
import shutil

from inventory import DATA, models, require
from llm import asset
from protocol import digest, finite, positive_int, write
from work import execute, replay


ALGORITHMS = ("synthetic", "qlora", "sft", "dpo", "simpo", "grpo")
VLM = "HuggingFaceTB/SmolVLM-256M-Instruct"


def pairs(path, algo):
    rows = path.read_text(encoding="utf8").splitlines()
    require(rows, "missing preference rows")
    for line in rows:
        fields = line.split("\t")
        require(len(fields) == 3 and len(line.encode("utf8")) < 4096
                and "\0" not in line and all(f.strip() for f in fields) and fields[1] != fields[2],
                "need prompt, chosen and distinct rejected strings, tab separated")
    if algo == "grpo":
        require(rows == (DATA / "rollout.tsv").read_text(encoding="utf8").splitlines(),
                "the demo reward is specific to 7 + 8")
    return len(rows)


def check(raw, case):
    algo, steps = case["algo"], case["steps"]
    image = case["model"] == VLM
    synthetic = algo == "synthetic"
    require(synthetic == (case["model"] == "synthetic") and algo in ALGORITHMS
            and raw["algo"] == algo, "model or algorithm mismatch")
    require(positive_int(steps) and 2 <= steps <= 256 and raw["steps"] == raw["updates"] == steps
            and len(raw["measured"]) == steps, "missing optimizer updates")
    seq = 16 if synthetic else 192 if image else 64 if algo == "qlora" else 128 if algo == "grpo" else 96
    require(raw["batch"] == (2 if synthetic else 1) and raw["seq"] == seq
            and raw["rank"] == (16 if algo == "qlora" else 8) and positive_int(raw["sm"])
            and raw["examples"] == case["examples"] and positive_int(case["examples"]), "bad shape")
    require(positive_int(raw["params"]) and raw["reloaded"] is True
            and positive_int(raw["w4"]), "missing W4 or adapter")
    require(all(finite(raw[k]) and raw[k] > 0
                for k in ("delta_l1", "init_ms", "pipeline_ms", "checkpoint_check_ms")),
            "unchanged adapter or invalid measurement")
    require(finite(raw["image_ms"]) and raw["image_tokens"] == (64 if image else 0)
            and (raw["image_ms"] > 0 if image else raw["image_ms"] == 0), "vision fallback")
    for obs in [raw["warmup"], *raw["measured"]]:
        require(all(finite(obs[k]) for k in ("prepare_ms", "call_ms", "rollout_ms", "objective", "metric"))
                and obs["prepare_ms"] >= 0 and obs["call_ms"] > 0
                and positive_int(obs["labels"]) and positive_int(obs["tokens"])
                and obs["tokens"] >= obs["labels"], "bad update")
        if algo == "grpo":
            require(0 < obs["rollout_ms"] <= obs["call_ms"] and len(obs["rollouts"]) == 4,
                    "missing rollout")
            for length, eos in obs["rollouts"]:
                require(positive_int(length) and length <= 24 and type(eos) is int and eos in (0, 1)
                        and (length == 24 or eos), "partial completion")
            require(obs["labels"] == sum(r[0] for r in obs["rollouts"]), "wrong rollout denominator")
        else:
            require(not obs["rollouts"] and obs["rollout_ms"] == 0, "unexpected generation")
            require(obs["tokens"] <= seq * (2 if algo in ("synthetic", "dpo", "simpo") else 1),
                    "input exceeds context")
    require(raw["pipeline_ms"] >= sum(s["call_ms"] for s in raw["measured"]), "bad pipeline timer")


def collect(folder, exe, algo, steps, model, assets=None, data=None, image=None):
    require(algo in ALGORITHMS and 2 <= steps <= 256, "bad recipe")
    case = dict(algo=algo, steps=steps, model=model)
    if algo == "synthetic":
        require(model == "synthetic" and data is None and not image and not assets,
                "synthetic requires its own explicit model and inputs")
        source = DATA / "qlora.tkm"
        paths = [source]
        case.update(revision=digest(source), examples=1)
        args = [source, algo, steps, "-"]
    else:
        require(data and assets and model != "synthetic", "supply a real model and dataset")
        require((model == VLM) == bool(image) and (not image or algo in ("sft", "dpo")),
                "model and image mismatch")
        root = assets.resolve(strict=True)
        source, paths, case["revision"] = asset(model, root, shutil.disk_usage(root).free,
                                                models(DATA / "models.csv"))
        data = data.resolve(strict=True)
        case.update(examples=pairs(data, algo), data=digest(data))
        paths.append(data)
        args = [source, algo, steps, data]
        if image:
            picture = image.resolve(strict=True)
            case["image"] = digest(picture)
            paths.append(picture)
            args.append(picture)
    execute(folder, exe, args, case, paths, outputs=("adapter_model.safetensors",))
    write(folder / "result.json", result(folder))


def result(folder):
    raw, case, _ = replay(folder)
    check(raw, case)
    print(json.dumps(dict(algo=case["algo"], updates=raw["updates"], pipeline_ms=raw["pipeline_ms"],
                          labels=sum(r["labels"] for r in raw["measured"]), delta=raw["delta_l1"])))
    return raw


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--exe", type=Path)
    ap.add_argument("--algo", choices=ALGORITHMS)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--model")
    for option in ("assets", "data", "image"):
        ap.add_argument("--" + option, type=Path)
    o = ap.parse_args()
    if o.exe:
        collect(o.folder, o.exe, o.algo, o.steps, o.model, o.assets, o.data, o.image)
    else:
        result(o.folder)


if __name__ == "__main__":
    main()
