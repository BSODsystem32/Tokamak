"""Collect a hardware sample with no automatic promotion or speed claims."""
import argparse
from pathlib import Path
import subprocess

import audit
from inventory import require
from pairs import identify
from protocol import digest, read, write


def sample(path, revision, binary_hash, device):
    receipt = read(path / "process.json")
    require(receipt["sha256"] == binary_hash, "different hardware executable")
    rows = audit.replay(path)
    fields = ("version", "case", "shape", "input", "verified", "warmup", "iterations", "event_ms", "max_error")
    return dict(schema=1, revision=revision, audit_sha256=binary_hash, device=device,
                evidence=digest(path / "process.json"), measurement="complete",
                validation="checked", comparison="not evaluated",
                records=[{k: rows[shape][k] for k in fields} for shape in sorted(rows)])


def collect(folder, tkm, exe):
    tkm, exe = tkm.resolve(strict=True), exe.resolve(strict=True)
    require(tkm.parent == exe.parent, "use one clean checkout")
    folder.mkdir(parents=True, exist_ok=False)
    status = dict(schema=1, measurement="incomplete", validation="unverified", comparison="not evaluated")
    try:
        engine = identify(tkm, folder / "probe", 120)
        status["revision"] = engine["sha"]
        sha256 = digest(exe)
        audit.run(exe, folder / "audit")
        require(sha256 == digest(exe) and digest(tkm) == engine["sha256"], "changed build")
        require(subprocess.check_output(["git", "-C", tkm.parent, "rev-parse", "HEAD"],
                                        text=True).strip() == engine["sha"], "changed checkout")
        status = sample(folder / "audit", engine["sha"], sha256, engine["device"])
    finally:
        write(folder / "sample.json", status)
        note = ("## GPU benchmark sample\n\n"
                f"- Revision `{status.get('revision', 'unknown')}`\n"
                f"- Measurement {status['measurement']} ({len(status.get('records', []))} shapes)\n"
                f"- Numerical and timing checks {status['validation']}\n"
                "- Performance comparison pending. No baseline was changed.\n")
        with (folder / "summary.md").open("x", encoding="utf8") as f:
            f.write(note)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--tkm", type=Path, required=True)
    parser.add_argument("--exe", type=Path, required=True)
    args = parser.parse_args()
    collect(args.folder.resolve(), args.tkm, args.exe)
