# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
"""Host-only checks for the CI/Release evidence contract."""
import csv
import json
from pathlib import Path
import re
import tempfile
import unittest

from audit_contract import GPU, HOST, MATH, SAN
from audit_verify import (PROFILES, SINGLE_GPU, TOOLS, architectures, check_audit, check_gate,
                          check_static, modules, static_architectures, static_inventory, verify)
import run_audit


def fixture(profile="ci", cuda="13.3", partial=False):
    cases, flags = PROFILES[profile]
    gpu, strict = "--require-gpu" in flags, "--strict-ieee" in flags
    mode = "Full Hardware GPU" if gpu else "Headless CI (Compiler+NVRTC+FP64)"
    math = "Strict IEEE-754" if strict else "Default --use_fast_math"
    lines = [f"(Mode={mode} | NVRTC={math} | Jobs=3)"]
    if profile == "gpu-spill":
        lines.append("  Active Filter: 'spill'")
    rows = []
    for name in sorted(cases):
        gap = partial and name == "L1.18"
        status = "PARTIAL" if gap else "PASS"
        row = dict(type="case", id=name, status=status, failures=0, mode="gpu" if gpu else "headless",
                   primary_sm=86 if gpu else None, strict_ieee=strict, elapsed_ms=2.0,
                   coverage_note=SINGLE_GPU if gap else None, spill=None)
        if name == "L1.40":
            lines.append("[L1.40 coverage] device=86 top=86 native=yes lower=yes cache=enabled")
        if gap:
            lines.extend(("[Coverage] L1.18 cross-device pipeline and collectives SKIP (only one GPU, "
                          "running single-device simulations)",
                          "[L1.18 Single-GPU Pipeline Parallelism] PASS (devs=1 p2p=1 max_diff=0)",
                          "[L1.18 Single-GPU Tensor Parallelism (Col Gather & Row Reduce)] PASS (ok)"))
        elif name == "L1.18":
            lines.extend(("[L1.18 Multi-GPU Pipeline Parallelism] PASS (devs=2 p2p=1 max_diff=0)",
                          "[L1.18 Multi-GPU Tensor Parallelism (Col Gather & Row Reduce)] PASS (ok)"))
        if name == "L1.25":
            full = "--all-archs" in flags
            sms = [75, 80, 86, 89, 90] if full else [75, 80, 86, 90]
            if cuda == "13.3":
                sms += [100, 120] if full else [120]
            records = [dict(id=key, dtype=dt, channels=c, sms=sms[int(dt == "bf16"):])
                       for key, c, dt in modules()]
            row["zero_spill"] = dict(nvrtc=cuda, all_archs=full, modules=records)
            lines.append(f"[L1.25 Multi-Arch NVRTC Zero-Spill PASS] {len(records)} kernel modules x "
                         f"{'all' if full else 'fast'} archs")
        if name == "L1.27":
            row["spill"] = dict(case=name, target_sm=75, store_bytes=4, load_bytes=8, negative_control=True)
            lines.append("[L1.27 Spill Gate Controls PASS] probe rejected -> SPILL sm_75 kernel "
                         "'tkm_spill_probe' register spill: 4 bytes spill stores, 8 bytes spill loads")
        lines.append(f"  [{status}] (  2.0 ms) {name}   example")
        rows.append(row)
    for layer in (1, 2) if cases & MATH else (1,):
        label = f"Layer {layer}" + ("" if gpu else " (Headless)")
        lines.append(("Sanitizer-Fast" if cases == SAN else label) + " Summary: 0 failure(s)")
    lines.append(f">>> [AUDIT RESULT: PASS] 0 failures across {len(cases)} case(s) in 1.00s! <<<")
    summary = dict(type="summary", version=1, recorded=len(cases), partial=int(partial),
                   skipped=0, skipped_parts=int(partial), passed=True)
    return "\n".join(lines) + "\n", dict(cases=rows, summary=summary)


def static_fixture(linux=False, cuda="13.3", workers=4):
    sms = [75, 80, 86, 89, 90] + ([100, 120] if cuda == "13.3" else [])
    archs = "sm_{" + ",".join(map(str, sms)) + "}"
    lines = ["[PASS] Static 2D __shared__ bank-conflict lint clean."]
    if linux:
        threads = 1 if workers > 1 else 0
        lines.append(f"[Tokamak Zero-Spill] default sweep of 12 file(s) across {archs} "
                     f"(CUDA {cuda}, jobs={workers}, nvcc --threads {threads})...")
    else:
        lines.append(f"[Tokamak Zero-Spill] Sweeping 12 .cu files across {archs} "
                     f"(CUDA {cuda.split('.')[0]}.x, nvcc --threads 0)...")
    for path, symbols in sorted(static_inventory().items()):
        counts = " ".join(f"sm_{sm}={len(symbols)}" for sm in sms)
        if linux:
            lines.extend(f"  [ENTRY] {path} sm_{sm} {symbol} stores=0 loads=0"
                         for sm in sms for symbol in sorted(symbols))
            lines.append(f"  [0-SPILL] {path} {counts}")
        else:
            source = path.replace("/", "\\")
            lines.extend((f"  [ENTRY COUNTS] {source} {counts}", f"  [0-SPILL] {source}"))
    lines.append(f"[PASS] Zero-spill default sweep verified 12 file(s) across {archs}." if linux else
                 f"[PASS] All 12 .cu files verified 0-new-spill across {archs} (legacy=0) in 1s.")
    return "\n".join(lines) + "\n"


def gate_fixture(linux=False):
    text = static_fixture(linux) + "[Registry Check] PASSED: ok\n" + fixture("gate")[0]
    binary = "./tkm_audit" if linux else r".\tkm_audit.exe"
    for tool in TOOLS:
        text += (f"[Gate] compute-sanitizer --tool {tool} --error-exitcode 1 {binary} "
                 "--sanitizer-fast --require-gpu --fail-on-skip --verbose\n")
        text += fixture("gpu-fast")[0]
        text += ("========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)\n"
                 if tool == "racecheck" else "========= ERROR SUMMARY: 0 errors\n")
    names = "" if linux else " (memcheck, initcheck, synccheck, racecheck)"
    return text + f"[Gate PASS] All 4 compute-sanitizer tools{names} passed with 0 errors.\n"


ROOT = Path(__file__).resolve().parents[1]


def table_rows(markdown, header):
    lines = markdown.splitlines()
    if lines.count(header) != 1:
        raise ValueError(f"missing or duplicate table: {header}")
    index = lines.index(header)
    if index + 1 == len(lines) or not re.fullmatch(r"\|(?:\s*:?-+:?\s*\|)+", lines[index + 1]):
        raise ValueError(f"missing table separator: {header}")
    rows = []
    for line in lines[index + 2:]:
        if not line.strip().startswith("|"):
            break
        rows.append(tuple(cell.strip() for cell in line.strip().strip("|").split("|")))
    return rows


class Verification(unittest.TestCase):
    def test_documented_coverage(self):
        cli = (ROOT / "docs/CLI_GUIDE.md").read_text(encoding="utf-8")
        ci = (ROOT / "docs/CI.md").read_text(encoding="utf-8")
        cases = {}
        with (ROOT / "tests/audit_cases.def").open(encoding="utf-8") as source:
            for line in source:
                if line.startswith("AUDIT_CASE("):
                    key, _, _, flags, *_ = next(csv.reader([line.partition("(")[2]], skipinitialspace=True))
                    self.assertNotIn(key, cases)
                    cases[key] = flags.replace("|", " ").split()
        self.assertEqual(set(cases), GPU | MATH)
        latest = sum("LATEST" in flags for flags in cases.values())
        self.assertEqual(re.findall(r"`--latest` selects (\d+) cases", cli), [str(latest)])
        self.check_tables(ci)

    def check_tables(self, ci):
        inventory = static_inventory()
        entries = sum(map(len, inventory.values()))
        self.assertEqual(re.findall(r"Each target has (\d+) entries", ci), [str(entries)])
        sweeps, builds = [], []
        for cuda in ("12.6", "13.3"):
            sms = static_architectures(cuda)
            total = entries * len(sms)
            targets = ", ".join(map(str, sms))
            sweeps.append((cuda, targets, str(len(inventory) * len(sms)), f"{total:,}"))
            pairs = [str(sum(sm >= 80 or dtype == "fp16" for _, _, dtype in modules()
                             for sm in architectures(cuda, full))) for full in (True, False)]
            builds.append((f"Linux CUDA {cuda}", *pairs, f"{total:,} entries"))
            if cuda == "12.6":
                builds.append((f"Windows CUDA {cuda}", *pairs, "Shared-memory lint only"))
        self.assertCountEqual(table_rows(ci, "| CUDA | Targets | File / SM pairs | Entry reports |"), sweeps)
        header = "| Hosted build | `ci` JIT pairs | `ci-strict` JIT pairs | Static check |"
        self.assertCountEqual(table_rows(ci, header), builds)

    def test_coverage_rejects_drift(self):
        ci = (ROOT / "docs/CI.md").read_text(encoding="utf-8")
        windows = next(line for line in ci.splitlines() if line.startswith("| Windows CUDA "))
        linux = next(line for line in ci.splitlines() if line.startswith("| Linux CUDA "))
        sweep = next(line for line in ci.splitlines() if line.startswith("| 12.6 |"))
        for row, damaged in (
                (windows, re.sub(r"\| \d+ \|", "| 0 |", windows, count=1)),
                (windows, re.sub(r"\d+ \| Shared", "0 | Shared", windows)),
                (windows, windows.replace("Shared-memory lint only", "1,355 entries")),
                (windows, ""), (linux, linux + "\n" + linux),
                (sweep, sweep + "\n" + re.sub(r"[\d,]+ \|$", "0 |", sweep))):
            with self.subTest(row=damaged), self.assertRaises(AssertionError):
                self.check_tables(ci.replace(row, damaged, 1))

    def test_cuda_12_8_static_and_jit_targets_differ(self):
        self.assertEqual(static_architectures("12.8"), [75, 80, 86, 89, 90])
        self.assertEqual(architectures("12.8"), [75, 80, 86, 89, 90, 100, 120])
        self.assertEqual(check_static(static_fixture(True, "12.8"), "12.8")["entries"], 1355)

    def test_source_build_examples(self):
        cli = (ROOT / "docs/CLI_GUIDE.md").read_text(encoding="utf-8")
        readme = (ROOT / "README.MD").read_text(encoding="utf-8")
        self.assertIn("./tkm_audit --verbose", readme.splitlines())
        for command in ("make ARCH=-arch=sm_80", "$env:ARCH = '-arch=sm_80'",
                        r".\build.bat core", "./tkm_audit --require-gpu", r".\tkm_audit.exe --require-gpu"):
            self.assertIn(command, cli.splitlines())
        self.assertIn("`-arch=sm_86`", cli)
        self.assertIn("`--all-archs` selects NVRTC compilation targets only", cli)

    def test_profiles(self):
        for profile in PROFILES:
            for cuda in ("12.6", "13.3"):
                with self.subTest(profile=profile, cuda=cuda):
                    result = check_audit(profile, *fixture(profile, cuda), cuda)
                    if profile == "ci":
                        self.assertEqual(result["jit"]["checks"], 559 if cuda == "13.3" else 387)
                    if profile in ("ci-strict", "release-strict"):
                        self.assertEqual(len(result["case_ids"]), len(HOST) if profile == "ci-strict" else len(HOST | MATH))
        with self.assertRaises(ValueError):
            check_audit("release-strict", *fixture("ci-strict"), "13.3")
        with self.assertRaises(ValueError):
            check_audit("gate", *fixture(), "13.3")

    def test_standalone_only(self):
        log, doc = fixture()
        for marker in ("[NVRTC reuse]", "[Audit round]"):
            with self.assertRaises(ValueError):
                check_audit("ci", marker + "\n" + log, doc, "13.3")
        for field in ("nvrtc", "zero_spill"):
            log, doc = fixture()
            doc["cases"][0][field] = {}
            with self.assertRaises(ValueError):
                check_audit("ci", log, doc, "13.3")

    def test_cross_device_claim(self):
        log, doc = fixture("gate")
        for before, after in (("Multi-GPU", "Single-GPU"), ("devs=2", "devs=1"), ("Row Reduce", "missing")):
            with self.assertRaises(ValueError):
                check_audit("gate", log.replace(before, after), doc, "13.3")

    def test_partial(self):
        log, doc = fixture("gate", partial=True)
        result = check_audit("gate", log, doc, "13.3")
        self.assertEqual(result["summary"]["partial"], 1)
        next(row for row in doc["cases"] if row["id"] == "L1.18")["coverage_note"] = "another gap"
        with self.assertRaises(ValueError):
            check_audit("gate", log, doc, "13.3")

    def test_hardware_coverage(self):
        for old, new in (("devs=1", "devs=2"), ("Row Reduce", "missing"), ("top=86", "top=80"),
                         ("native=yes", "native=unavailable"), ("lower=yes", "lower=unavailable"),
                         ("L1.40 coverage", "L1.40 PARTIAL")):
            log, doc = fixture("gate", partial=True)
            with self.assertRaises(ValueError, msg=old):
                check_audit("gate", log.replace(old, new), doc, "13.3")
        log, doc = fixture("ci")
        doc["summary"]["cleanup_failed"] = True
        with self.assertRaises(ValueError):
            check_audit("ci", log, doc, "13.3")

    def test_static_entries(self):
        for cuda, count in (("12.6", 1355), ("13.3", 1897)):
            for linux, workers in ((True, 4), (True, 1), (False, 1)):
                log = static_fixture(linux, cuda, workers)
                scan = check_static(log, cuda)
                self.assertEqual(scan["entries"], count)
                self.assertEqual(scan["parser"], "awk" if linux else "powershell")
                line = next(row for row in log.splitlines() if "[ENTRY" in row)
                for damaged in (log.replace(line, ""), log + line, log.replace(line, "") + line,
                                log.replace("sm_75=", "sm_75=999", 1),
                                log.replace(line, line.replace("sm_75", "sm_90"))):
                    with self.assertRaises(ValueError):
                        check_static(damaged, cuda)
                if linux:
                    for old, new in (("loads=0", "loads=1"), ("default sweep", "partial sweep"),
                                     ("stores=0", "stores=3"), ("[ENTRY]", "[ENTRY] bad"),
                                     ("jobs=", "jobs=90")):
                        with self.assertRaises(ValueError):
                            check_static(log.replace(old, new, 1), cuda)

    def test_false_pass(self):
        for key, value in (("status", "SKIP"), ("status", "PARTIAL"), ("status", "ERROR"),
                           ("strict_ieee", True), ("mode", "gpu"), ("primary_sm", 86),
                           ("elapsed_ms", 1.7), ("failures", 1)):
            log, doc = fixture()
            doc["cases"][0][key] = value
            with self.assertRaises(ValueError, msg=key):
                check_audit("ci", log, doc, "13.3")
        for key, value in (("skipped", 1), ("passed", False), ("recorded", 0), ("version", True)):
            log, doc = fixture()
            doc["summary"][key] = value
            with self.assertRaises(ValueError, msg=key):
                check_audit("ci", log, doc, "13.3")
        log, doc = fixture()
        for broken in (log + log, log.replace("Layer 2", "X"), log.replace("2.0 ms", "x"),
                       log.replace("L1.25 ", "L1.27 "), log.replace("Default --use_fast_math", "Strict IEEE-754")):
            with self.assertRaises(ValueError):
                check_audit("ci", broken, doc, "13.3")
        doc["cases"][0] = doc["cases"][1]
        with self.assertRaises(ValueError):
            check_audit("ci", log, doc, "13.3")

    def test_jit_module_keys(self):
        keys = list(modules())
        self.assertEqual(len(keys), 86)
        self.assertEqual(len(set(keys)), len(keys))
        for dtype in ("fp16", "bf16"):
            for part in ("JitWindow", "JitNonCausal", "JitGdnTile"):
                self.assertIn(("L1.25." + part, 128, dtype), keys)
        for fault in ("wrong_dim", "wrong_part", "truncated", "extra"):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                log, doc = fixture()
                matrix = next(row for row in doc["cases"] if row["id"] == "L1.25")["zero_spill"]
                entries = matrix["modules"]
                entry = next(row for row in entries if row["id"] == "L1.25.JitWindow" and row["channels"] == 128)
                if fault == "wrong_dim":
                    entry["channels"] = 514
                elif fault == "wrong_part":
                    entry["id"] = "L1.25.JitNonCausal"
                elif fault == "truncated":
                    del entries[80:]
                else:
                    entries.append(dict(entry))
                check_audit("ci", log, doc, "13.3")

    def test_missing_spill_evidence(self):
        for damage in ("missing", "duplicate", "sm", "dtype", "version", "control", "fast"):
            log, doc = fixture()
            matrix = next(row for row in doc["cases"] if row["id"] == "L1.25")["zero_spill"]
            entries = matrix["modules"]
            if damage == "missing":
                entries.pop()
            elif damage == "duplicate":
                entries[1] = entries[0]
            elif damage == "sm":
                entries[0]["sms"][-1] = 90
            elif damage == "dtype":
                entries[-1]["dtype"] = "fp16"
            elif damage == "version":
                matrix["nvrtc"] = "12.6"
            elif damage == "control":
                log = log.replace("Controls PASS", "Controls FAIL")
            else:
                matrix["all_archs"] = False
            with self.assertRaises(ValueError, msg=damage):
                check_audit("ci", log, doc, "13.3")

    def test_gate_always_requires_hardware(self):
        # Report output is optional. A bare gate still needs the GPU.
        root = Path(__file__).resolve().parents[1]
        make = (root / "Makefile").read_text(encoding="utf-8")
        gate = make.split("\ngate:", 1)[1].split("\n\n", 1)[0]
        self.assertIn('./tkm_audit --require-gpu --verbose --json "$$TKM_GATE_REPORT"', gate)
        self.assertIn("else ./tkm_audit --require-gpu; fi", gate)
        ps = (root / "scripts/build.ps1").read_text(encoding="utf-8")
        self.assertIn(r"& .\tkm_audit.exe --require-gpu @auditArgs", ps)

    def test_hardware_gate(self):
        log = gate_fixture()
        self.assertEqual(len(check_gate(log, "13.3")[1]["sanitizer"]), 4)
        linux = gate_fixture(linux=True)
        self.assertTrue(check_gate(linux, "13.3")[1]["static"]["sweep"])
        for gate, exe in ((log, r".\tkm_audit.exe"), (linux, "./tkm_audit")):
            for old, new in ((exe, "./other_program"), ("passed with 0 errors.", "failed.")):
                self.assertIn(old, gate)
                with self.assertRaises(ValueError, msg=old):
                    check_gate(gate.replace(old, new, 1), "13.3")
        for old, new in (("0 errors", "1 error"), ("0 warnings", "1 warning"), ("legacy=0", "legacy=1"),
                         ("120}", "100}"), ("[Gate PASS]", ""), ("--require-gpu", "--auto"),
                         ("initcheck", "memcheck"), ("tkm_audio_gpu", "tkm_gpu"),
                         ("--error-exitcode 1", "--error-exitcode 0"), ("L1.24b", "L1.24")):
            with self.assertRaises(ValueError, msg=old):
                check_gate(log.replace(old, new), "13.3")
        lint = log.splitlines()[0]
        self.assertFalse(check_static(lint, "13.3", lint_only=True)["sweep"])
        with self.assertRaises(ValueError):
            check_static(lint, "13.3")

    def test_process_and_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            log, doc = fixture()
            (path / "command.log").write_text(log)
            report = path / "audit.json"
            report.write_text(json.dumps(doc))
            self.assertEqual(verify("ci", path, "13.3", 0)["summary"]["recorded"], len(HOST | MATH))
            with self.assertRaises(ValueError):
                verify("ci", path, "13.3", 7)
            with self.assertRaises(FileExistsError):
                run_audit.run("ci", path)
            for malformed in ('{"cases":[],"cases":[]}', json.dumps(doc)[:-1]):
                report.write_text(malformed)
                with self.assertRaises(ValueError):
                    verify("ci", path, "13.3", 0)
            report.unlink()
            with self.assertRaises(FileNotFoundError):
                verify("ci", path, "13.3", 0)


if __name__ == "__main__":
    unittest.main()
