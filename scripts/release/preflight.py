# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
"""Pin release builds to one commit and reject mismatched or ambiguous writes."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
NUMBER = r"(?:0|[1-9][0-9]*)"
VERSION = rf"{NUMBER}\.{NUMBER}\.{NUMBER}"
SHA = re.compile("[0-9a-f]{40}")
PUBLISHER = (".github/workflows/release.yml", ".github/actions/collect-release/action.yml",
             "scripts/release/preflight.py", "scripts/release/repair.py")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def version(header):
    values = {}
    for name, value in re.findall(
            r"^[ \t]*#[ \t]*define[ \t]+TKM_VERSION_(MAJOR|MINOR|PATCH|STR)[ \t]+([^\r\n]+)",
            header, re.MULTILINE):
        require(name not in values, f"duplicate version macro {name}")
        values[name] = value.strip()
    number = ".".join(values.get(k, "") for k in ("MAJOR", "MINOR", "PATCH"))
    require(re.fullmatch(VERSION, number) and values.get("STR") == f'"{number}"',
            "inconsistent TKM_VERSION_* macros")
    return "v" + number


def target(env, head, tag):
    require(SHA.fullmatch(head) and env["GITHUB_SHA"] == head, "checkout differs from event SHA")
    event, ref = env["GITHUB_EVENT_NAME"], env["GITHUB_REF"]
    if event == "push":
        require(env.get("TAG_DELETED") == "false", "not a tag creation or update")
        mode = "publish"
    elif event == "workflow_dispatch":
        mode = env.get("RELEASE_MODE", "verify")
        require(mode in ("verify", "publish", "repair"), "invalid release mode")
        requested = env.get("RELEASE_TAG", "")
        if mode == "verify":
            require(not requested, "verify uses the selected ref only")
            if ref.startswith("refs/heads/"):
                return mode
        else:
            require(requested == tag, "confirm the exact selected release tag")
    else:
        raise ValueError("unexpected release event")
    require(ref == f"refs/tags/{tag}", "select the tag that matches include/tkm.h")
    return mode


def api(route, *, pages=False):
    cmd = ["gh", "api", "repos/" + os.environ["GITHUB_REPOSITORY"] + "/" + route]
    if pages:
        cmd.extend(["--paginate", "--slurp"])
    return json.loads(subprocess.check_output(cmd))


def check_dispatch_ref(ref):
    """Inspect the remote ref from a trusted checkout without executing its workflow."""
    require(ref.startswith(("refs/heads/", "refs/tags/")), "use a full branch or tag ref")
    subprocess.run(["git", "check-ref-format", ref], cwd=ROOT, check=True)
    remote = subprocess.check_output(
        ["git", "ls-remote", "--exit-code", "--refs", "origin", ref], cwd=ROOT, text=True)
    oid, name = remote.strip().split("\t")
    require(name == ref and SHA.fullmatch(oid), "ambiguous remote ref")
    # Peel the exact object advertised by origin. Missing local history is a hard stop.
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", oid + "^{commit}"], cwd=ROOT, text=True).strip()
    require(SHA.fullmatch(commit), "invalid dispatch commit")
    for path in PUBLISHER:
        blob = subprocess.check_output(["git", "cat-file", "blob", f"{commit}:{path}"], cwd=ROOT)
        require(blob.replace(b"\r\n", b"\n") == (ROOT / path).read_bytes().replace(b"\r\n", b"\n"),
                f"do not dispatch {ref}: different publisher at {path}")
    print(f"Publisher matches the local checkout at {ref} ({commit}). No workflow started.")


def check_tag(tag, head, get):
    # Query an exact ref. The tag may be lightweight or point to tag objects.
    ref = get(f"git/ref/tags/{tag}")
    require(ref["ref"] == f"refs/tags/{tag}", "wrong remote tag")
    obj = ref["object"]
    seen = set()
    while obj["type"] == "tag":
        sha = obj["sha"]
        require(SHA.fullmatch(sha) and sha not in seen and len(seen) < 8, "invalid tag chain")
        seen.add(sha)
        obj = get("git/tags/" + sha)["object"]
    require(obj["type"] == "commit" and obj["sha"] == head, "tag no longer points to this build")


def repair_id(release, tag, expected=None):
    identifier = release.get("id")
    require(type(identifier) is int and identifier > 0 and release.get("tag_name") == tag,
            "invalid release identity")
    require(expected is None or identifier == expected, "release was replaced")
    require(all(release.get(key) is False for key in ("draft", "prerelease", "immutable")),
            "repair requires a published, mutable, stable release")
    return identifier


def pinned_id(env):
    raw = env.get("PINNED_RELEASE_ID", "")
    require(re.fullmatch("[1-9][0-9]*", raw), "missing or invalid preflight release ID")
    return int(raw)


def check_remote(tag, head, mode, get=api, *, expected=None):
    check_tag(tag, head, get)
    if mode == "verify":
        return
    # A failed request is never evidence that a release does not exist.
    pages = get("releases?per_page=100", pages=True)
    require(isinstance(pages, list) and pages and all(isinstance(p, list) for p in pages),
            "invalid release listing")
    found = [r for page in pages for r in page if r["tag_name"] == tag]
    if mode == "publish":
        require(not found, "release already exists, inspect it before considering repair")
        return
    require(mode == "repair" and len(found) == 1, "repair requires one existing release")
    return repair_id(found[0], tag, expected)


def check_cli(binary, tag):
    actual = subprocess.check_output([str(binary.resolve()), "--version"], text=True).strip()
    require(actual == "Tokamak " + tag, "built CLI does not match the release version")


def context():
    tag = version((ROOT / "include/tkm.h").read_text(encoding="utf-8"))
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    return target(os.environ, head, tag), tag, head


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--cli", type=Path)
    operation.add_argument("--check-ref", help="compare a remote ref with this trusted publisher")
    operation.add_argument("--recheck", action="store_true", help="enforce the initial repair ID")
    args = parser.parse_args()
    if args.check_ref is not None:
        try:
            return check_dispatch_ref(args.check_ref)
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            parser.error(f"stop before dispatch: {exc}")
    mode, tag, head = context()
    if args.cli:
        check_cli(args.cli, tag)
    elif args.recheck:
        require(mode in ("publish", "repair"), "only a writing job may recheck")
        expected = pinned_id(os.environ) if mode == "repair" else None
        check_remote(tag, head, mode, expected=expected)
    else:
        identifier = None
        if os.environ["GITHUB_REF"].startswith("refs/tags/"):
            identifier = check_remote(tag, head, mode)
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
            print(f"mode={mode}\ntag={tag}\nsha={head}", file=output)
            if mode == "repair":
                print(f"release_id={identifier}", file=output)
    print(f"{mode} {tag} at {head}")


if __name__ == "__main__":
    main()
