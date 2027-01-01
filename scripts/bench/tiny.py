"""Measure the byte-level tiny_llm_train example and check a new-process reload."""

import argparse
from pathlib import Path

from inventory import require
from protocol import digest, finite, read, write
from work import execute, replay


def check(row, steps, batch):
    require((row["batch"], row["steps"]) == (batch, steps), "wrong recipe")
    require(row["tokens"] == steps * batch * 64 and row["steady_tokens"] == (steps - 1) * batch * 64,
            "wrong token count")
    require(all(finite(row[k]) and row[k] >= 0 for k in
                ("train_ms", "steady_ms", "first_loss", "last_loss")), "invalid measurements")
    require(row["train_ms"] > row["steady_ms"] > 0 and row["lr_warmup"] == 10, "invalid window")


def collect(exe, out, data=None, steps=100, batch=8):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    model = Path(__file__).resolve().parents[2] / "models/tiny_llama_lm.tkm"
    ckpt = out / "trained.safetensors"
    args = ["--bench-train", "--tkm", model, "--steps", steps, "--batch", batch]
    assets = [model]
    if data is not None:
        assets.append(data.resolve(strict=True))
        args.extend(["--data", assets[-1]])
    recipe = dict(id="tiny_llm_train", steps=steps, batch=batch,
                  corpus="file" if data else "embedded", schedule="cosine", peak_lr=0.003)
    row, _, _ = execute(out / "train", exe, [*args, "--save", ckpt], recipe, assets)
    check(row, steps, batch)
    require(ckpt.stat().st_size > 8, "empty checkpoint")
    result, _, _ = execute(out / "resume", exe, [*args, "--resume", ckpt],
                           dict(recipe, id="tiny_llm_resume"), [*assets, ckpt])
    check(result, steps, batch)
    summary = dict(training=row, resumed=result, checkpoint=digest(ckpt))
    write(out / "result.json", summary)
    return review(out)


def review(out):
    row, training, _ = replay(out / "train")
    result, resume, _ = replay(out / "resume")
    require(training["id"] == "tiny_llm_train" and resume == dict(training, id="tiny_llm_resume"),
            "different recipes")
    for obj in row, result:
        check(obj, training["steps"], training["batch"])
    a, b = (read(out / name / "plan.json") for name in ("train", "resume"))
    checkpoint = a["argv"][-1]
    require(a["argv"][-2] == "--save" and b["argv"] == [*a["argv"][:-2], "--resume", checkpoint],
            "different trainer or resume arguments")
    checksum = digest(out / "trained.safetensors")
    require(checkpoint not in a["assets"] and b["assets"] == {**a["assets"], checkpoint: checksum},
            "changed checkpoint or inputs")
    summary = dict(training=row, resumed=result, checkpoint=checksum)
    require(read(out / "result.json") == summary, "changed trainer result")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--steps", type=int, default=100)
    a = ap.parse_args()
    if a.exe is None and a.data is not None:
        ap.error("use --exe to collect data")
    print(collect(a.exe, a.out, a.data, a.steps) if a.exe else review(a.out))
