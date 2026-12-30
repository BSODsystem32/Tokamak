# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
"""Exercise the POSIX spill gate with synthetic reports and an nvcc stand-in."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
ENTRY = "ptxas info    : Compiling entry function 'k' for 'sm_86'\n"
PROPS = "ptxas info    : Function properties for k\n"
COUNTS = "    64 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
USED = "ptxas info    : Used 20 registers, 360 bytes cmem[0]\n"
CLEAN = ENTRY + PROPS + COUNTS + USED
HELPER = PROPS.replace("for k", "for helper") + COUNTS
PAIR = CLEAN + CLEAN.replace("sm_86", "sm_75")
BAD = "[INCONCLUSIVE]"
SPILL = "[SPILL FAIL]"

# name, requested architectures, log, expected outcome
CASES = [
    ("clean", "86", CLEAN, "OK"),
    ("CUDA 13 barriers", "86", CLEAN.replace("registers,", "registers, used 0 barriers,"), "OK"),
    ("crlf", "86", CLEAN.replace("\n", "\r\n"), "OK"),
    ("two targets", "75,86", PAIR, "OK"),
    ("device helper", "86", CLEAN + HELPER, "OK"),
    ("empty", "86", "", BAD),
    ("module only", "86", "ptxas info : 0 bytes gmem\n", BAD),
    ("no entry", "86", PROPS + COUNTS + USED, BAD),
    ("missing target", "75,86", CLEAN, BAD),
    ("wrong target", "75", CLEAN, BAD),
    ("duplicate target", "86,86", CLEAN, BAD),
    ("duplicate entry", "86", CLEAN + CLEAN, BAD),
    ("distinct entry", "86", CLEAN + CLEAN.replace("'k'", "'K'").replace("for k", "for K"), "OK"),
    ("missing properties", "86", ENTRY + COUNTS + USED, BAD),
    ("repeated properties", "86", CLEAN + PROPS + COUNTS, BAD),
    ("truncated helper", "86", CLEAN + "ptxas info    : Function properties for", BAD),
    ("late orphan counts", "86", CLEAN + COUNTS, BAD),
    ("orphan helper", "86", HELPER + CLEAN, BAD),
    ("wrong name", "86", ENTRY + HELPER + USED, BAD),
    ("missing counts", "86", ENTRY + PROPS + USED, BAD),
    ("truncated", "86", ENTRY + PROPS + COUNTS, BAD),
    ("broken second entry", "86", CLEAN + ENTRY, BAD),
    ("missing loads", "86", CLEAN.replace(", 0 bytes spill loads", ""), BAD),
    ("no number", "86", CLEAN.replace("0 bytes spill", "? bytes spill"), BAD),
    ("negative", "86", CLEAN.replace("0 bytes spill", "-0 bytes spill"), BAD),
    ("duplicate count", "86", CLEAN.replace("0 bytes spill stores", "4 bytes spill stores, 0 bytes spill stores"), BAD),
    ("invalid registers", "86", CLEAN.replace("20 registers", "? registers"), BAD),
    ("zero registers", "86", CLEAN.replace("20 registers", "0 registers"), BAD),
    ("duplicate register summary", "86", CLEAN + USED, BAD),
    ("truncated final entry", "86", CLEAN + "ptxas info    : Compiling entry", BAD),
    ("huge load count", "86", CLEAN.replace("0 bytes spill loads", "18446744073709551616 bytes spill loads"), SPILL),
    ("store", "86", CLEAN.replace("0 bytes spill stores", "4 bytes spill stores"), SPILL),
    ("load", "86", CLEAN.replace("0 bytes spill loads", "8 bytes spill loads"), SPILL),
    ("helper spill", "86", CLEAN + HELPER.replace("0 bytes spill loads", "8 bytes spill loads"), SPILL),
    ("late spill", "75,86",
     CLEAN + CLEAN.replace("sm_86", "sm_75").replace("0 bytes spill loads", "4 bytes spill loads"), SPILL),
]

# Independent contract: check the actual arguments, not just a banner.
FILES = [
    "flash_attn_fwd", "flash_attn_bwd_dq", "flash_attn_bwd_dkv", "kv_kernels",
    "gdn_chunk", "audio_gpu", "gpu", "quant_moe_kernels", "kv_infer",
    "paged_kv", "diffusion", "multigpu",
]
ENTRIES = [12, 12, 12, 20, 9, 2, 131, 44, 3, 13, 8, 1]
TARGETS = {"12.6": [75, 80, 86, 89, 90], "13.3": [75, 80, 86, 89, 90, 100, 120]}
NVCC = r"""#!/bin/sh
set -eu
if [ "$1" = --version ]; then
    echo "Cuda compilation tools, release $VERSION, V$VERSION.42"
    exit "$VERSION_RC"
fi
printf '%s\n' "$*" >> "$TRACE"
[ "$COMPILE_RC" -eq 0 ] || exit "$COMPILE_RC"
names=k
for arg do
    case "$arg" in
        broken.cu) exit 19 ;;
        src/*.cu) names=$(awk -v file="$arg" '$1 == file {print $2}' scripts/spill_entries.txt) ;;
    esac
done
for arg do
    case "$arg" in
        arch=compute_*,code=sm_*)
            sm=${arg##*=}
            [ "$sm" != "$DROP" ] || continue
            for name in $names; do
                [ "$name" != "$OMIT" ] || continue
                echo "ptxas info    : Compiling entry function '$name' for '$sm'"
                echo "ptxas info    : Function properties for $name"
                echo "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"
                echo "ptxas info    : Used 20 registers, 360 bytes cmem[0]"
            done
            ;;
    esac
done
"""


class SpillReports(unittest.TestCase):
    def test_report(self):
        for name, targets, report, expected in CASES:
            with self.subTest(case=name):
                proc = subprocess.run(
                    ["awk", "-v", "src=probe.cu", "-v", "archs=" + targets,
                     "-f", "scripts/spill_report.awk"], cwd=ROOT,
                    input=report.encode(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                )
                out = proc.stdout.decode()
                if expected == "OK":
                    self.assertEqual(proc.returncode, 0, out)
                    self.assertIn("[0-SPILL]", out)
                else:
                    self.assertNotEqual(proc.returncode, 0, out)
                    self.assertIn(expected, out)
                    self.assertNotIn("[0-SPILL]", out)

    def sweep(self, *args, ok=True, version="13.3", omit_worker=False, **settings):
        (ROOT / "build").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / "build") as temp:
            shim = Path(temp) / "nvcc"
            shim.write_bytes(NVCC.encode())
            shim.chmod(0o755)
            trace = Path(temp) / "args"
            env = os.environ.copy()
            if omit_worker or os.name == "nt":
                # MSYS can resolve python3 to the Windows Store alias. Use the
                # interpreter running the suite, unless simulating a lost result.
                env["TEST_PYTHON"] = Path(sys.executable).as_posix()
                command = "exit 0" if omit_worker else 'exec "$TEST_PYTHON" "$@"'
                supervisor = Path(temp) / "python3"
                supervisor.write_bytes(f"#!/bin/sh\n{command}\n".encode("ascii"))
                supervisor.chmod(0o755)
            for key in ("TKM_EXPECTED_CUDA", "TKM_SPILL_JOBS", "TKM_SPILL_THREADS"):
                env.pop(key, None)
            env.update(PATH=temp + os.pathsep + env["PATH"], VERSION=version,
                       VERSION_RC="0", COMPILE_RC="0", DROP="", OMIT="", TKM_SPILL_VERBOSE="1",
                       TRACE=trace.relative_to(ROOT).as_posix())
            env.update(settings)
            p = subprocess.run(["sh", "scripts/check_spills.sh", *args], env=env,
                               cwd=ROOT, text=True, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, timeout=45)
            self.assertEqual(p.returncode == 0, ok, p.stdout)
            return p.stdout, trace.read_text().splitlines() if trace.exists() else []

    def test_matrix(self):
        workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        releases = re.findall(r"- os: ubuntu-22\.04\s+cuda: '([0-9.]+)'", workflow)
        self.assertCountEqual(releases, TARGETS)
        self.assertRegex(workflow, r"TKM_SPILL_JOBS=4 TKM_SPILL_THREADS=1 \\\s+"
                                   r"TKM_EXPECTED_CUDA='\$\{\{ matrix\.cuda \}\}' TKM_SPILL_VERBOSE=1 \\\s+"
                                   r"python3 tests/run_audit\.py static --cuda \$\{\{ matrix\.cuda \}\}")
        for version, targets in TARGETS.items():
            with self.subTest(version=version):
                out, calls = self.sweep(version=version, TKM_EXPECTED_CUDA=version)
                self.assertEqual(len(calls), len(FILES))
                self.assertEqual(out.count("[ENTRY]"), sum(ENTRIES) * len(targets))
                flags = " ".join(f"-gencode arch=compute_{sm},code=sm_{sm}" for sm in targets)
                for name, call in zip(FILES, calls):
                    self.assertEqual(call.split(" -o ")[0],
                                     f"-O3 --threads 0 -Xptxas=-v -Iinclude -Xcompiler -fPIC "
                                     f"{flags} -c src/tkm_{name}.cu")

    def test_inventory(self):
        expected = {f"src/tkm_{f}.cu": set() for f in FILES}
        rows = (ROOT / "scripts/spill_entries.txt").read_text(encoding="ascii").splitlines()
        for row in rows:
            if row and not row.startswith("#"):
                src, entry = row.split()
                self.assertNotIn(entry, expected[src])
                expected[src].add(entry)
        self.assertEqual([len(s) for s in expected.values()], ENTRIES)

        # Leave 11 valid kernels on the same target, with no truncated record.
        src = "src/tkm_flash_attn_fwd.cu"
        missing = min(expected[src])
        out, _ = self.sweep("--archs", "86", src, OMIT=missing, ok=False)
        self.assertIn(f"missing entry sm_86 {missing}", out)
        self.assertNotIn("[0-SPILL]", out)

    def test_wrong_or_missing_inventory(self):
        for src, reason in [("src/tkm_multigpu.cu", "unexpected entry sm_86 k"),
                            ("src/tkm_missing.cu", "missing inventory")]:
            with self.subTest(src=src):
                p = subprocess.run(
                    ["awk", "-v", f"src={src}", "-v", "archs=86", "-v", "full=1",
                     "-v", "inventory=scripts/spill_entries.txt", "-f", "scripts/spill_report.awk"],
                    input=CLEAN, text=True, cwd=ROOT, capture_output=True,
                )
                self.assertNotEqual(p.returncode, 0)
                self.assertIn(reason, p.stdout)

    def test_scope(self):
        out, calls = self.sweep("--strict", "--skip-lint", "--archs", "sm_86,89", "a b.cu")
        self.assertEqual(len(calls), 1)
        self.assertIn("partial sweep", out)
        self.assertIn("[0-SPILL] a b.cu sm_86=1 sm_89=1", out)
        _, calls = self.sweep("--lint-only", VERSION_RC="1")
        self.assertEqual(calls, [])

    def test_invalid_requests_never_compile(self):
        for argv, env in [
            ([], {"version": "unknown"}), ([], {"VERSION_RC": "1"}),
            ([], {"TKM_EXPECTED_CUDA": "12.6"}), ([], {"TKM_EXPECTED_CUDA": ""}),
            (["a.cu"], {"TKM_EXPECTED_CUDA": "13.3"}),
            (["--archs", "75"], {"TKM_EXPECTED_CUDA": "13.3"}),
            (["--skip-lint", "--lint-only"], {}),
            (["--archs"], {}), (["--archs", ""], {}), (["--archs", "86,"], {}),
            (["--archs", "foo"], {}), (["--archs", "75,sm_75"], {}),
        ]:
            with self.subTest(argv=argv, env=env):
                _, calls = self.sweep(*argv, ok=False, **env)
                self.assertEqual(calls, [])

    def test_bounded_settings(self):
        for jobs, threads in [("", "1"), ("0", "2"), ("-2", "1"), ("17", "1"),
                              ("2", "0"), ("2", "01"), ("1", "65"), ("2", "1 -c")]:
            with self.subTest(jobs=jobs, threads=threads):
                _, calls = self.sweep("a.cu", ok=False, TKM_SPILL_JOBS=jobs, TKM_SPILL_THREADS=threads)
                self.assertEqual(calls, [])

    def test_isolated_sweeps(self):
        def scan(_):
            return self.sweep("--skip-lint", "--archs", "75,86", "one/a.cu", "two/a.cu", "one/a.cu",
                              TKM_SPILL_JOBS="2", TKM_SPILL_THREADS="1")

        objects = set()
        with ThreadPoolExecutor(max_workers=2) as pool:
            for output, calls in pool.map(scan, range(2)):
                self.assertEqual(len(calls), 3)
                self.assertEqual(re.findall(r"\[0-SPILL\] (\S+)", output),
                                 ["one/a.cu", "two/a.cu", "one/a.cu"])
                self.assertEqual(output.count("stores=0 loads=0"), 6)
                fallback = "serial fallback" in output
                for call in calls:
                    self.assertIn("--threads 0 " if fallback else "--threads 1 ", call)
                    path = call.split(" -o ")[1]
                    self.assertFalse((ROOT / path).parent.exists())
                    objects.add(path)
        self.assertEqual(len(objects), 6)

    def test_failed_worker_does_not_mask_other_results(self):
        out, calls = self.sweep("--skip-lint", "--archs", "86", "a.cu", "broken.cu", "c.cu",
                                ok=False, TKM_SPILL_JOBS="2", TKM_SPILL_THREADS="1")
        self.assertEqual(len(calls), 3)
        self.assertIn("[COMPILE FAIL] broken.cu (nvcc exit 19)", out)
        self.assertIn("[0-SPILL] c.cu", out)
        self.assertNotIn("[PASS] Zero-spill", out)
        for call in calls:
            self.assertFalse((ROOT / call.split(" -o ")[1]).parent.exists())

    def test_missing_worker_result(self):
        output, _ = self.sweep("--skip-lint", "a.cu", ok=False, omit_worker=True,
                               TKM_SPILL_JOBS="2", TKM_SPILL_THREADS="1")
        self.assertIn("missing worker result", output)
        self.assertNotIn("[PASS] Zero-spill", output)

    def test_missing_target_and_compiler_error(self):
        out, _ = self.sweep("--archs", "86", "a.cu", DROP="sm_86", ok=False)
        self.assertIn("no complete kernel for sm_86", out)
        self.assertNotIn("[0-SPILL]", out)
        out, _ = self.sweep("a.cu", DROP="sm_120", ok=False)
        self.assertIn("no complete kernel for sm_120", out)
        out, _ = self.sweep("a.cu", COMPILE_RC="42", ok=False)
        self.assertIn("[COMPILE FAIL] a.cu (nvcc exit 42)", out)


if sys.platform == "linux":
    sys.path.insert(0, str(ROOT / "scripts" / "ci"))
    from spill_queue import capacity

    class LinuxWorkers(unittest.TestCase):
        """Exercise real process groups through the same shell used in CI."""

        def test_cancel_and_cleanup(self):
            cpus, free = capacity()
            if cpus < 2 or free < 2 * 1024**3:
                self.skipTest("requires enough capacity for two compiler processes")
            (ROOT / "build").mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=ROOT / "build") as temp:
                shim = Path(temp) / "nvcc"
                shim.write_bytes(b"""#!/bin/sh
if [ "$1" = --version ]; then echo 'release 13.3, V13.3.73'; exit 0; fi
printf '%s|%s\\n' "$$" "$TMPDIR" >> "$TRACE"
exec sleep 20
""")
                shim.chmod(0o755)
                trace = Path(temp) / "started"
                env = dict(os.environ, TKM_SPILL_JOBS="2", TKM_SPILL_THREADS="1", TRACE=str(trace),
                           PATH=temp + os.pathsep + os.environ["PATH"])
                env.pop("TKM_EXPECTED_CUDA", None)
                args = ["sh", "scripts/check_spills.sh", "--skip-lint", "--archs", "86",
                        "a.cu", "b.cu", "c.cu"]
                with subprocess.Popen(args, cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT) as proc:
                    try:
                        deadline = time.monotonic() + 5
                        while not trace.exists() or len(trace.read_text().splitlines()) < 2:
                            if proc.poll() is not None or time.monotonic() > deadline:
                                self.fail("two worker processes did not start")
                            time.sleep(0.02)
                        proc.terminate()
                        output, _ = proc.communicate(timeout=5)
                        self.assertNotEqual(proc.returncode, 0, output)
                    finally:
                        if proc.poll() is None:
                            proc.terminate()
                            proc.wait(timeout=25)
                workers = [row.split("|") for row in trace.read_text().splitlines()]
                self.assertEqual(len(workers), 2)
                for pid, path in workers:
                    with self.assertRaises(ProcessLookupError):
                        os.kill(int(pid), 0)
                    self.assertFalse(Path(path).exists())


if __name__ == "__main__":
    unittest.main()
