# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
"""Run a fixed verification profile from the repository root and retain its evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

from audit_contract import report_execution
from audit_verify import PROFILES, require, verify

WINDOWS = os.name == "nt"
EXE = Path("tkm_audit.exe" if WINDOWS else "tkm_audit")
STATIC = ("lint", "static")


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def revision():
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], check=True)
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def command(profile, directory, env):
    if not WINDOWS and profile in ("static", "gate"):
        env["TKM_SPILL_VERBOSE"] = "1"
    if profile == "gate":
        env.update(MULTI_SM="1", TKM_GATE_REPORT=str(directory / "audit.json"))
        return ["cmd.exe", "/d", "/c", "build.bat", "gate"] if WINDOWS else ["make", "gate", "MULTI_SM=1"]
    if profile in STATIC:
        if WINDOWS:
            return ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                    "scripts/check_spills.ps1", "-LintOnly" if profile == "lint" else "-Strict"]
        return ["sh", "scripts/check_spills.sh"] + (["--lint-only"] if profile == "lint" else [])
    return [str(EXE.resolve()), *PROFILES[profile][1].split(), "--verbose", "--json", str(directory / "audit.json")]


def report(directory, record):
    record["files"] = {p.name: digest(p) for p in (directory / "command.log", directory / "audit.json")
                       if p.is_file()}
    with (directory / "manifest.json").open("x", encoding="utf-8") as dst:
        json.dump(record, dst, indent=2, allow_nan=False)
        dst.write("\n")
    status = record["status"]
    message = f"**Audit {record['profile']}** — {status}"
    result = record.get("result", {})
    if "summary" in result:
        counts = result["summary"]
        message += (f" · {result['mode']} · {result['math']} · {counts['recorded']} cases"
                    f" · {counts['partial']} partial · {counts['skipped']} skipped")
    if "jit" in result:
        jit = result["jit"]
        message += f" · JIT {jit['modules']} modules / {jit['checks']} targets · controls passed"
    if "static" in result:
        scan = result["static"]
        message += (f" · static {scan['files']} files / SM {scan['sms']}" if scan["sweep"]
                    else " · SMEM lint only")
    if "sanitizer" in result:
        message += " · four sanitizer-fast checks"
    # Preserve Markdown in UTF-8 even if the redirected console uses a legacy code page.
    print(message.replace("\u2014", "-").replace("\u00b7", "|"), flush=True)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as dst:
            print(message, file=dst)


def show_evidence(profile, path):
    """Keep CI diagnostics in the job log and the full command in its artifact."""
    if profile not in ("static", "ci", "ci-strict"):
        return
    with path.open(encoding="utf-8", errors="replace") as src:
        for line in src:
            entry = line.strip()
            if entry.startswith(("[ENTRY]", "[0-SPILL]", "[Tokamak Zero-Spill]", "[PASS]",
                                 "[L1.27 Spill Gate Controls PASS]", "[L1.25 Multi-Arch",
                                 ">>> [AUDIT RESULT:", "[AUDIT RESULT:")):
                print(entry.encode("ascii", "backslashreplace").decode("ascii"))


def run(profile, directory, expected_cuda=None):
    # Never consume a previous command's JSON, even after an abrupt termination.
    directory.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    args = command(profile, directory, env)
    record = dict(version=1, profile=profile, platform=platform.system(), argv=args,
                  status="FAIL", exit_code=None, expected_cuda=expected_cuda)
    start = time.monotonic()
    try:
        record["sha"] = revision()
        if env.get("GITHUB_SHA"):
            require(record["sha"] == env["GITHUB_SHA"], "checked out revision differs from workflow")
        nvcc = subprocess.check_output(["nvcc", "--version"], text=True)
        match = re.search(r"release (\d+\.\d+), V([\d.]+)", nvcc)
        require(match, "missing nvcc release")
        record["cuda"], record["nvcc"] = match.groups()
        require(not expected_cuda or expected_cuda == record["cuda"], "wrong CUDA toolkit on PATH")
        if profile not in STATIC:
            record["exe_sha256"] = digest(EXE)
        print(f"Running {profile} at {record['sha']} with nvcc {record['nvcc']}", flush=True)
        path = directory / "command.log"
        with path.open("xb") as log:
            before = time.monotonic_ns()
            proc = subprocess.run(args, env=env, stdout=log, stderr=subprocess.STDOUT)
            record["command_ms"] = (time.monotonic_ns() - before) / 1_000_000
            record["exit_code"] = proc.returncode
        result = None
        try:
            result = verify(profile, directory, record["cuda"], record["exit_code"])
        finally:
            if profile in ("ci", "ci-strict"):
                output = path.read_text(encoding="utf-8", errors="replace")
                record["ci"] = report_execution(proc, output, profile == "ci-strict", PROFILES[profile][0],
                                                record["command_ms"], evidence_ok=result is not None)
        show_evidence(profile, path)
        if profile in ("static", "gate"):
            require(result["static"]["parser"] == ("powershell" if WINDOWS else "awk"),
                    "wrong static evidence for this platform")
        require(revision() == record["sha"], "revision changed during verification")
        if profile not in STATIC:
            require(digest(EXE) == record["exe_sha256"], "audit binary changed during verification")
        record["result"] = result
        record["status"] = "PARTIAL" if result.get("summary", {}).get("partial") else "PASS"
    except (OSError, ValueError, KeyError, TypeError, AssertionError, subprocess.CalledProcessError) as exc:
        record["error"] = str(exc)
        print(f"{profile}: {exc}. See {directory}", file=sys.stderr)
    finally:
        record["seconds"] = round(time.monotonic() - start, 3)
        report(directory, record)
    if record["status"] == "FAIL":
        return record["exit_code"] or 1
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=[*PROFILES, *STATIC])
    parser.add_argument("--out", required=True, type=Path, help="new directory for this profile")
    parser.add_argument("--cuda", help="require this major.minor Toolkit version")
    options = parser.parse_args()
    try:
        sys.exit(run(options.profile, options.out.resolve(), options.cuda))
    except OSError as exc:
        sys.exit(f"Cannot save verification evidence: {exc}")
