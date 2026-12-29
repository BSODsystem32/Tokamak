# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
"""Exercise the POSIX spill gate with synthetic reports and an nvcc stand-in."""
import os
from pathlib import Path
import subprocess
import tempfile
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
    ("wrong name", "86", ENTRY + HELPER + USED, BAD),
    ("missing counts", "86", ENTRY + PROPS + USED, BAD),
    ("truncated", "86", ENTRY + PROPS + COUNTS, BAD),
    ("broken second entry", "86", CLEAN + ENTRY, BAD),
    ("missing loads", "86", CLEAN.replace(", 0 bytes spill loads", ""), BAD),
    ("no number", "86", CLEAN.replace("0 bytes spill", "? bytes spill"), BAD),
    ("negative", "86", CLEAN.replace("0 bytes spill", "-0 bytes spill"), BAD),
    ("duplicate count", "86", CLEAN.replace("0 bytes spill stores", "4 bytes spill stores, 0 bytes spill stores"), BAD),
    ("invalid registers", "86", CLEAN.replace("20 registers", "? registers"), BAD),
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
TARGETS = {"12.6": [75, 80, 86, 89, 90], "13.3": [75, 80, 86, 89, 90, 100, 120]}
NVCC = r"""#!/bin/sh
set -eu
if [ "$1" = --version ]; then
    echo "Cuda compilation tools, release $VERSION, V$VERSION.42"
    exit "$VERSION_RC"
fi
printf '%s\n' "$*" >> "$TRACE"
[ "$COMPILE_RC" -eq 0 ] || exit "$COMPILE_RC"
for arg do
    case "$arg" in
        arch=compute_*,code=sm_*)
            sm=${arg##*=}
            [ "$sm" != "$DROP" ] || continue
            echo "ptxas info    : Compiling entry function 'k' for '$sm'"
            echo "ptxas info    : Function properties for k"
            echo "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"
            echo "ptxas info    : Used 20 registers, 360 bytes cmem[0]"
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

    def sweep(self, *args, ok=True, version="13.3", **settings):
        (ROOT / "build").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / "build") as temp:
            shim = Path(temp) / "nvcc"
            shim.write_bytes(NVCC.encode())
            shim.chmod(0o755)
            trace = Path(temp) / "args"
            env = os.environ.copy()
            env.pop("TKM_EXPECTED_CUDA", None)
            env.update(PATH=temp + os.pathsep + env["PATH"], VERSION=version,
                       VERSION_RC="0", COMPILE_RC="0", DROP="", TKM_SPILL_VERBOSE="1",
                       TRACE=trace.relative_to(ROOT).as_posix())
            env.update(settings)
            p = subprocess.run(["sh", "scripts/check_spills.sh", *args], env=env,
                               cwd=ROOT, text=True, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, timeout=45)
            self.assertEqual(p.returncode == 0, ok, p.stdout)
            return p.stdout, trace.read_text().splitlines() if trace.exists() else []

    def test_matrix(self):
        workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        self.assertIn("TKM_EXPECTED_CUDA='${{ matrix.cuda }}'", workflow)
        for version, targets in TARGETS.items():
            with self.subTest(version=version):
                self.assertIn("cuda: '" + version + "'", workflow)
                out, calls = self.sweep(version=version, TKM_EXPECTED_CUDA=version)
                self.assertEqual(len(calls), len(FILES))
                self.assertEqual(out.count("[ENTRY]"), len(FILES) * len(targets))
                flags = " ".join(f"-gencode arch=compute_{sm},code=sm_{sm}" for sm in targets)
                for name, call in zip(FILES, calls):
                    self.assertEqual(call.split(" -o ")[0],
                                     f"-O3 --threads 0 -Xptxas=-v -Iinclude -Xcompiler -fPIC "
                                     f"{flags} -c src/tkm_{name}.cu")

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

    def test_missing_target_and_compiler_error(self):
        out, _ = self.sweep("a.cu", DROP="sm_120", ok=False)
        self.assertIn("no complete kernel for sm_120", out)
        out, _ = self.sweep("a.cu", COMPILE_RC="42", ok=False)
        self.assertIn("[COMPILE FAIL] a.cu (nvcc exit 42)", out)


if __name__ == "__main__":
    unittest.main()
