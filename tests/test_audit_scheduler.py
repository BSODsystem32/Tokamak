# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
"""Check descriptor ordering, resource limits and real compiler completions."""
import json
from pathlib import Path
import os
import re
import tempfile

from audit_contract import command

BATCH = re.compile(r"\[NVRTC batch\] target=(\w+) jobs=(\d+) workers=(\d+) limit=(\d+) budget_mb=(\d+)")


def check(exe, directory):
    command(exe, "--self-test")
    budget = "--compile-memory-mb"
    for options in ((), ("-1",), ("255",), ("1x",), ("16385",), ("9" * 64,),
                    ("1024", budget, "2048")):
        log = command(exe, "--headless", "--plan", budget, *options, expected_exit=2)
        if "[Audit CLI]" not in log:
            raise AssertionError(log[-600:])
    for mb, limit in ((256, 1), (511, 1), (512, 2), (16384, 64)):
        plan = command(exe, "--headless", "--plan", "--jobs", "64", budget, str(mb))
        if f"NVRTC limit: {limit} workers, {mb} MiB" not in plan:
            raise AssertionError("plan did not apply the memory cap")

    def run(case, workers, mb, target, count, limit):
        path = directory / f"{case}-{workers}.json"
        log = command(exe, "--case", case, "--headless", "--jobs", str(workers),
                      budget, str(mb), "--verbose", "--json", str(path), timeout=600)
        row, = json.loads(path.read_text(encoding="utf-8"))["cases"]
        if (row["id"] != case or row["status"] != "PASS" or
                not row["stage_wall_ms"]["compile"] or
                f"{budget} {mb}" not in row["reproduce"]):
            raise AssertionError(row)
        result, = BATCH.findall(log)
        kind, total, used, cap, memory = result
        if ((kind, int(total), int(cap), int(memory)) != (target, count, limit, mb) or
                not 1 <= int(used) <= min(limit, count)):
            raise AssertionError(result)
        return log

    summaries = []
    for jobs in (1, 4):
        log = run("L1.0", jobs, 1024, "PTX", 20, jobs)
        summaries.append(re.findall(r"(?m)^\s*\[L1\.0 Static\+PTX PASS\] (.+)$", log))
    if summaries[0] != summaries[1] or len(set(summaries[0])) != 20:
        raise AssertionError("serial and parallel model results differ")
    run("L1.25.QKNorm", 64, 512, "CUBIN", 6, 2)

    # A worker's compilation failure must reach the case and the report.
    failed_path = directory / "failed-ptx.json"
    failure = command(exe, "--headless", "--case", "L1.0", "--jobs", "4", "--verbose",
                      "--json", str(failed_path), expected_exit=1,
                      env=dict(os.environ, TKM_AUDIT_FAIL_FIXTURE="ptx"), timeout=600)
    failed = json.loads(failed_path.read_text(encoding="utf-8"))
    row, = failed["cases"]
    model = summaries[0][1].split("|")[0].strip()
    if ("TKM_AUDIT_COMPILE_PROBE" not in failure or f"[L1.0 NVRTC FAIL] {model}" not in failure or
            "[AUDIT RESULT: PASS]" in failure or failed["summary"]["passed"] or
            row["id"] != "L1.0" or row["status"] != "FAIL" or row["failures"] != 1 or
            row["detail"] != f"PTX compilation failed for {model}"):
        raise AssertionError(row)
    others = re.findall(r"(?m)^\s*\[L1\.0 Static\+PTX PASS\] (.+)$", failure)
    if others != summaries[0][:1] + summaries[0][2:]:
        raise AssertionError("the failed job lost or reordered independent results")
    print("PASS: one NVRTC diagnostic and failure, 19 other results in order")
    print("PASS: ordered PTX results for 20 graphs, capped 6-module CUBIN batch")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(Path("tkm_audit.exe" if os.name == "nt" else "tkm_audit").resolve(strict=True), Path(tmp))
