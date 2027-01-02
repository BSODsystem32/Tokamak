# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
"""Acceptance rules shared by CI, release and local hardware verification."""
import io
import json
import math
from pathlib import Path
import re

from audit_contract import GPU, HOST, MATH, SAN, SPILL
from audit_profile import inventory

# Keep these independent of --list. Removing a descriptor must fail the job.
PROFILES = {
    "ci": (HOST | MATH, "--headless --all-archs"),
    "ci-strict": (HOST, "--headless --layer1 --strict-ieee"),
    "release": (HOST | MATH, "--headless"),
    "release-strict": (HOST | MATH, "--headless --strict-ieee"),
    "asan": (HOST | MATH, "--headless"),
    "gate": (GPU | MATH, "--require-gpu"),
    "gpu-strict": (GPU, "--require-gpu --layer1 --strict-ieee"),
    "gpu-fast": (SAN, "--require-gpu --sanitizer-fast"),
    "gpu-qknorm": ({"L1.31"}, "--require-gpu --strict-ieee --case L1.31"),
    "gpu-spill": (SPILL, "--require-gpu -f spill --all-archs"),
}
TOOLS = ("memcheck", "initcheck", "synccheck", "racecheck")
STATIC = set(("flash_attn_fwd flash_attn_bwd_dq flash_attn_bwd_dkv kv_kernels gdn_chunk "
              "audio_gpu gpu quant_moe_kernels kv_infer paged_kv diffusion multigpu").split())
SINGLE_GPU = "L1.18 cross-device pipeline and collectives (only one GPU, running single-device simulations)"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def unique(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, f"duplicate JSON field {key}")
        obj[key] = value
    return obj


def architectures(cuda, full=True):
    major, minor = map(int, cuda.split("."))
    require((major, minor) >= (12, 6), "unsupported Toolkit")
    sms = [75, 80, 86, 89, 90] if full else [75, 80, 86, 90]
    if (major, minor) >= (12, 8):
        sms += [100, 120] if full else [120]
    return sms


def static_architectures(cuda):
    # Both static scripts select by Toolkit major version, independently of NVRTC.
    major, _ = map(int, cuda.split("."))
    return [75, 80, 86, 89, 90] + ([100, 120] if major >= 13 else [])


def modules():
    for dtype in ("fp16", "bf16"):
        for channels in (24, 128, 512, 514, 1024, 2048, 4096, 8192):
            for kind in ("StandaloneNorm", "FusedCtaNormAct", "AdaLN", "QKNorm", "TwinGLU"):
                if (kind == "FusedCtaNormAct" and channels > 4096) or (kind == "QKNorm" and channels > 512):
                    continue
                yield "L1.25." + kind, channels, dtype
        for kind, dims in (("JitWindow", (64, 80, 96, 128)),
                           ("JitNonCausal", (128, 160, 256)), ("JitGdnTile", (120, 128))):
            for dim in dims:
                yield "L1.25." + kind, dim, dtype


def check_spill(cases, log, cuda, full):
    matrix = cases["L1.25"]["zero_spill"]
    require(matrix["nvrtc"] == cuda and matrix["all_archs"] is full, "NVRTC version or matrix mismatch")
    expected = set(modules())
    fp16 = architectures(cuda, full)
    targets = {"fp16": fp16, "bf16": fp16[1:]}
    count = 0
    for row in matrix["modules"]:
        key = row["id"], row["channels"], row["dtype"]
        require(type(row["channels"]) is int and key in expected, f"unexpected or duplicate module {key}")
        expected.remove(key)
        require(row["sms"] == targets[row["dtype"]] and all(type(sm) is int for sm in row["sms"]),
                f"incorrect SM set for {key}")
        count += len(row["sms"])
    require(not expected, f"missing modules: {sorted(expected)}")
    size = len(matrix["modules"])
    marker = f"{size} kernel modules x {'all' if full else 'fast'} archs"
    require(log.count("[L1.25 Multi-Arch NVRTC Zero-Spill PASS] " + marker) == 1 and
            not re.search(r"\[L1\.(?:25|27) [^\]\n]*FAIL\]", log), "missing or conflicting spill result")
    control = cases["L1.27"]["spill"]
    require(control["case"] == "L1.27" and control["negative_control"] is True and
            type(control["target_sm"]) is int and control["target_sm"] in fp16, "missing negative control")
    stores, loads = control["store_bytes"], control["load_bytes"]
    require(all(type(n) is int and n >= 0 for n in (stores, loads)) and stores + loads > 0,
            "control did not spill")
    marker = (f"[L1.27 Spill Gate Controls PASS] probe rejected -> SPILL sm_{control['target_sm']} "
              f"kernel 'tkm_spill_probe' register spill: {stores} bytes spill stores, {loads} bytes spill loads")
    require([line.strip() for line in log.splitlines() if "[L1.27 Spill Gate Controls PASS]" in line] == [marker],
            "missing or inconsistent controls")
    return dict(modules=size, targets=targets, checks=count, all_archs=full, control=control)


def static_inventory():
    entries = {f"src/tkm_{name}.cu": set() for name in STATIC}
    source = Path(__file__).resolve().parents[1] / "scripts" / "spill_entries.txt"
    with source.open(encoding="utf-8") as lines:
        for line in lines:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            path, symbol = line.split()
            require(path in entries and symbol not in entries[path], "invalid static inventory")
            entries[path].add(symbol)
    require(all(entries.values()), "empty static source inventory")
    return entries


def check_static(log, cuda, lint_only=False):
    require(log.count("[PASS] Static 2D __shared__ bank-conflict lint clean.") == 1, "missing SMEM lint")
    require(not re.search(r"\[(?:FAIL|SPILL|COMPILE FAIL|INCONCLUSIVE|LEGACY-ALLOW)\]|legacy=[1-9]", log),
            "invalid static scan")
    if lint_only:
        require(not re.search(r"\[(?:0-SPILL|ENTRY|Tokamak Zero-Spill)", log), "unexpected sweep in lint")
        return {"lint": True, "sweep": False}

    major = int(cuda.split(".")[0])
    sms = static_architectures(cuda)
    archs = "sm_{" + ",".join(map(str, sms)) + "}"
    inventory = static_inventory()
    n = len(inventory)
    headers = [line.strip() for line in log.splitlines() if "[Tokamak Zero-Spill]" in line]
    require(len(headers) == 1, "missing or duplicate sweep")
    windows = "Sweeping " in headers[0]
    if windows:
        start = f"[Tokamak Zero-Spill] Sweeping {n} .cu files across {archs} (CUDA {major}.x,"
        end = f"[PASS] All {n} .cu files verified 0-new-spill across {archs} (legacy=0)"
    else:
        start = f"[Tokamak Zero-Spill] default sweep of {n} file(s) across {archs} (CUDA {cuda},"
        end = f"[PASS] Zero-spill default sweep verified {n} file(s) across {archs}."
    if windows:
        require(headers[0] == start + " nvcc --threads 0)...", "wrong Windows sweep")
    else:
        config = re.fullmatch(re.escape(start) + r" jobs=(\d+), nvcc --threads (\d+)\)\.\.\.", headers[0])
        require(config and 1 <= int(config[1]) <= 16 and 0 <= int(config[2]) <= 64 and
                (int(config[1]) == 1 or int(config[2]) > 0), "wrong Linux sweep")
    require(log.count(end) == 1 and log.index(headers[0]) < log.index(end), "wrong static targets")
    before, _, rest = log.partition(headers[0])
    sweep, _, after = rest.partition(end)
    require(not re.search(r"\[(?:ENTRY|0-SPILL)", before + after), "kernel evidence outside sweep")

    files, totals, seen = set(), set(), set()
    expected_sms = [f"sm_{sm}" for sm in sms]
    for line in sweep.splitlines():
        if not line.lstrip().startswith(("[ENTRY", "[0-SPILL")):
            continue
        row = re.fullmatch(r"\s*\[(ENTRY|ENTRY COUNTS|0-SPILL)\]\s+(\S+)(.*)", line)
        require(row, "malformed kernel evidence")
        kind, path, values = row[1], row[2].replace("\\", "/"), row[3].split()
        require(path in inventory, "unexpected source")
        if kind == "ENTRY":
            require(not windows and len(values) == 4 and values[2:] == ["stores=0", "loads=0"],
                    "invalid kernel evidence")
            sm, symbol = values[:2]
            key = (path, sm, symbol)
            require(sm in expected_sms and symbol in inventory[path] and key not in seen,
                    "unexpected or duplicate kernel entry")
            seen.add(key)
            continue
        if kind == "0-SPILL":
            require(path not in files, "duplicate source")
            files.add(path)
            if windows:
                require(not values, "unexpected Windows source record")
                continue
        else:
            require(windows, "unexpected entry counts")
        require(path not in totals and values == [f"{sm}={len(inventory[path])}" for sm in expected_sms],
                f"incorrect or duplicate target counts for {path}")
        totals.add(path)
    require(files == totals == inventory.keys(), "incomplete static sources")
    checks = sum(map(len, inventory.values())) * len(sms)
    # Windows validates the translated ABI names in spill_report.ps1.
    # Linux also supplies each verified kernel in the verbose scan.
    require(windows or len(seen) == checks, "missing kernel entries")
    return dict(lint=True, sweep=True, sms=sms, files=n, entries=checks,
                parser="powershell" if windows else "awk")


def check_gate(log, cuda):
    sections = re.split(r"(?m)^\[Gate\] compute-sanitizer --tool (\S+) ", log)
    main = sections[0]
    require(sections[1::2] == list(TOOLS), "missing or duplicate Compute Sanitizer tool")
    require(main.count("[Registry Check] PASSED:") == 1 and "SUMMARY:" not in main, "gate preflight")
    static = check_static(main, cuda)
    windows = static["parser"] == "powershell"
    binary = r".\tkm_audit.exe" if windows else "./tkm_audit"
    checks = {}
    for tool, section in zip(TOOLS, sections[2::2]):
        args = section.split("\n", 1)[0].split()
        require(args == ["--error-exitcode", "1", binary, "--sanitizer-fast",
                         "--require-gpu", "--fail-on-skip", "--verbose"],
                f"unexpected {tool} options")
        result = inventory(io.BytesIO(section.encode()), gpu=True, expected=SAN)
        summary = ("RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)"
                   if tool == "racecheck" else "ERROR SUMMARY: 0 errors")
        require(result["passed"] == len(SAN) and result["nvrtc"] == "Default --use_fast_math" and
                section.count("Sanitizer-Fast Summary: 0 failure(s)") == 1 and
                section.count("SUMMARY:") == 1 and f"========= {summary}" in section.splitlines(),
                f"incomplete or failed {tool}")
        checks[tool] = sorted(result["cases"])
    names = f" ({', '.join(TOOLS)})" if windows else ""
    end = f"[Gate PASS] All 4 compute-sanitizer tools{names} passed with 0 errors."
    require(log.count("[Gate PASS]") == 1 and log.rstrip().splitlines()[-1] == end,
            "missing final gate result")
    return main, dict(static=static, sanitizer=checks)


def check_audit(profile, log, doc, cuda):
    expected, flags = PROFILES[profile]
    gpu = "--require-gpu" in flags
    strict = "--strict-ieee" in flags
    result = inventory(io.BytesIO(log.encode()), gpu=gpu, expected=expected,
                       filter_name="spill" if profile == "gpu-spill" else None)
    require(result["nvrtc"] == ("Strict IEEE-754" if strict else "Default --use_fast_math"), "math mode")
    require(result["jobs"] > 0 and "[NVRTC reuse]" not in log and "[Audit round]" not in log,
            "expected an independent audit with a valid job limit")
    require(log.count("Sanitizer-Fast Summary: 0 failure(s)" if profile == "gpu-fast" else
                      ("Layer 1" if gpu else "Layer 1 (Headless)") + " Summary: 0 failure(s)") == 1,
            "missing Layer 1 summary")
    if expected & MATH:
        require(log.count(("Layer 2" if gpu else "Layer 2 (Headless)") + " Summary: 0 failure(s)") == 1,
                "missing Layer 2 summary")
    cases = {}
    for row in doc["cases"]:
        name = row["id"]
        require(row["type"] == "case" and name in expected and name not in cases, f"unexpected case {name}")
        cases[name] = row
        require("nvrtc" not in row and (name == "L1.25" or "zero_spill" not in row),
                f"{name}: round or misplaced spill evidence in standalone profile")
        require(row["mode"] == ("gpu" if gpu else "headless") and row["strict_ieee"] is strict,
                f"{name}: wrong mode")
        sm = row["primary_sm"]
        require((type(sm) is int and sm > 0) if gpu else sm is None, f"{name}: hardware mismatch")
        partial = row["status"] == "PARTIAL"
        if partial:
            require(gpu and name == "L1.18" and row["coverage_note"] == SINGLE_GPU, f"{name}: unexpected gap")
        else:
            require(row["status"] == "PASS" and row["coverage_note"] is None, f"{name}: not a clean PASS")
        require(type(row["failures"]) is int and row["failures"] == 0 and
                (name == "L1.27" or row["spill"] is None), f"{name}: failure or unexpected spill")
        record = result["cases"][name]
        elapsed = row["elapsed_ms"]
        require(record["status"] == row["status"] and type(elapsed) in (int, float) and
                math.isfinite(elapsed) and elapsed >= 0 and abs(record["ms"] - elapsed) <= 0.051,
                f"{name}: log/JSON mismatch")
    require(cases.keys() == expected, f"missing cases: {sorted(expected - cases.keys())}")
    if gpu:
        require(len({row["primary_sm"] for row in cases.values()}) == 1, "inconsistent primary SM")
    if "L1.40" in expected:
        device = cases["L1.40"]["primary_sm"]
        coverage = [line.strip() for line in log.splitlines() if "[L1.40 coverage]" in line]
        require(len(coverage) == 1 and re.fullmatch(
            rf"\[L1\.40 coverage\] device={device} top={device} native=yes lower=yes cache=(enabled|disabled)",
            coverage[0]), "missing L1.40 native or lower target")
    if "L1.18" in expected:
        # Never accept a single-device simulation as cross-device coverage.
        partial = result["partial"]
        device_kind = "Single-GPU" if partial else "Multi-GPU"
        pipeline = re.findall(r"\[L1\.18 (\S+) Pipeline Parallelism\] PASS \(devs=([1-9]\d*) ", log)
        collective = re.findall(r"\[L1\.18 (\S+) Tensor Parallelism \(Col Gather & Row Reduce\)\] PASS ", log)
        require(len(pipeline) == 1 and pipeline[0][0] == device_kind and
                (int(pipeline[0][1]) == 1) == bool(partial) and collective == [device_kind] and
                log.count("[Coverage] L1.18 cross-device pipeline and collectives SKIP") == partial and
                log.count("[L1.18 Single-GPU") + log.count("[L1.18 Multi-GPU") == 2,
                "missing or conflicting L1.18 device evidence")
    summary = doc["summary"]
    require(summary["type"] == "summary" and summary["passed"] is True and
            summary.get("cleanup_failed", False) is False, "missing successful summary")
    for field, value in dict(version=1, recorded=len(expected), partial=result["partial"],
                             skipped=0, skipped_parts=result["partial"]).items():
        require(type(summary[field]) is int and summary[field] == value, f"wrong summary.{field}")
    evidence = dict(summary=summary, mode=result["mode"], math=result["nvrtc"],
                    case_ids=sorted(cases), seconds=result["audit_seconds"])
    if "L1.25" in expected:
        evidence["jit"] = check_spill(cases, log, cuda, "--all-archs" in flags)
    return evidence


def verify(profile, directory, cuda, exit_code):
    require(type(exit_code) is int and exit_code == 0, f"{profile} exited with {exit_code}")
    markers = ("Mode=", "Active Filter:", "[PASS]", "[PARTIAL]", "[SKIP]", "[ERROR]", "[FAIL]",
               "[AUDIT RESULT:", " Summary:", "[L1.25 ", "[L1.27 ", "[Registry Check]", "[0-SPILL]",
               "[L1.40 ", "[L1.18 Single-GPU", "[L1.18 Multi-GPU", "[Coverage] L1.18",
               "[NVRTC reuse]", "[Audit round]", "[Tokamak Zero-Spill]", "[ENTRY",
               "[COMPILE FAIL]", "[SPILL]", "[INCONCLUSIVE]", "[LEGACY-ALLOW]", "[Gate", "SUMMARY:")
    with (directory / "command.log").open(encoding="utf-8", errors="replace") as src:
        log = "".join(line for line in src if any(marker in line for marker in markers))
    if profile in ("static", "lint"):
        return {"static": check_static(log, cuda, profile == "lint")}
    extra = {}
    if profile == "gate":
        log, extra = check_gate(log, cuda)
    with (directory / "audit.json").open(encoding="utf-8") as src:
        doc = json.load(src, object_pairs_hook=unique)
    return dict(check_audit(profile, log, doc, cuda), **extra)
