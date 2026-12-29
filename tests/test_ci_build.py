"""Verify Windows cache recovery and the boundary between compilation and linking."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/ci"))
import setup_cuda_windows as win


class WindowsToolkitTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.cache = Path(temp.name) / "cached"
        self.system = Path(temp.name) / "Program Files" / "CUDA"
        banner = patch.object(win, "compiler_version", return_value="12.6.85")
        self.addCleanup(banner.stop)
        self.banner = banner.start()

    def toolkit(self, root):
        for name in (*win.FILES, "bin/cudart64_12.dll", "bin/nvrtc64_120_0.dll",
                     "bin/nvrtc-builtins64_126.dll", "bin/cublas64_12.dll",
                     "bin/cublasLt64_12.dll"):
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fixture")

    @patch.object(win, "install")
    def test_warm_hit_and_broken_cache_do_not_mix(self, install):
        self.toolkit(self.cache)
        self.assertEqual(win.prepare(self.cache, self.system, True, False), (self.cache, "restored"))
        install.assert_not_called()
        (self.cache / "lib/x64/nvrtc.lib").unlink()
        install.side_effect = lambda: self.toolkit(self.system)
        with patch("builtins.print"):
            self.assertEqual(win.prepare(self.cache, self.system, True, True), (self.system, "repaired"))
        install.assert_called_once()
        self.assertFalse((self.cache / "lib/x64/nvrtc.lib").exists())

    def test_publish_requires_a_clean_slot(self):
        self.toolkit(self.system)
        self.assertEqual(win.prepare(self.cache, self.system, False, False), (self.system, "system"))
        self.assertFalse(self.cache.exists())
        self.assertEqual(win.prepare(self.cache, self.system, False, True), (self.cache, "staged"))
        self.assertEqual(win.prepare(self.cache, self.system, False, True), (self.system, "repaired"))

    def test_partial_copy_keeps_verified_system_toolkit(self):
        self.toolkit(self.system)
        with patch.object(win.shutil, "copytree", side_effect=OSError("disk full")), \
                patch("builtins.print"):
            self.assertEqual(win.prepare(self.cache, self.system, False, True), (self.system, "system"))

    @patch.object(win, "install")
    def test_workflow_uses_only_the_verified_root(self, install):
        temp = self.cache.parent
        system = temp / "Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.6"
        self.toolkit(system)
        cache = temp / "tkm-cuda-win-v2"
        cache.mkdir()
        files = {k: str(temp / k) for k in ("GITHUB_PATH", "GITHUB_ENV", "GITHUB_OUTPUT")}
        with patch.dict(os.environ, files, RUNNER_TEMP=str(temp), ProgramFiles=str(temp / "Program Files"),
                        EXACT_HIT="true", PUBLISH_CUDA="true"), redirect_stdout(io.StringIO()):
            win.main()
        install.assert_not_called()
        self.assertEqual((temp / "GITHUB_PATH").read_text(encoding="utf-8").splitlines(),
                         [str(system / "bin")])
        self.assertEqual((temp / "GITHUB_ENV").read_text(encoding="utf-8").splitlines(),
                         [f"CUDA_HOME={system}", f"CUDA_PATH={system}"])
        self.assertEqual((temp / "GITHUB_OUTPUT").read_text(encoding="utf-8").splitlines(),
                         ["source=repaired", "cache-hit=false"])

    def test_publish_follows_windows_audit_on_main(self):
        workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        before, save = workflow.split("      - name: Publish validated Windows toolkit", 1)
        self.assertIn("call build.bat", before)
        self.assertIn("python -B scripts/ci/setup_cuda_windows.py", before)
        save = save.split("\n  asan-ubsan-and-lint:", 1)[0]
        for condition in ("runner.os == 'Windows'", "github.event_name == 'push'",
                          "github.ref == 'refs/heads/main'", "steps.cuda-windows.outputs.source == 'staged'",
                          "steps.cache-cuda-win.outputs.cache-primary-key != ''", "actions/cache/save@"):
            self.assertIn(condition, save)
        self.assertNotIn("always()", save)
        self.assertEqual(workflow.count("runner.temp }}/tkm-cuda-win-v2"), 2)

    def test_incomplete_runtime_and_wrong_version(self):
        self.toolkit(self.cache)
        for name in ("bin/nvcc.profile", "bin/cudafe++.exe", "bin/ptxas.exe", "bin/nvlink.exe",
                     "bin/fatbinary.exe", "nvvm/bin/cicc.exe", "nvvm/libdevice/libdevice.10.bc",
                     "include/cuda.h", "include/cuda_runtime_api.h", "bin/nvrtc-builtins64_126.dll",
                     "bin/cublasLt64_12.dll", "lib/x64/cuda.lib"):
            with self.subTest(name=name):
                path = self.cache / name
                path.unlink()
                with self.assertRaisesRegex(ValueError, "missing CUDA files"):
                    win.verify(self.cache, "12.6")
                path.write_bytes(b"fixture")
        dll = self.cache / "bin/cudart64_12.dll"
        dll.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "cudart64_12"):
            win.verify(self.cache, "12.6")
        dll.write_bytes(b"fixture")
        self.banner.return_value = "13.3.33"
        with self.assertRaisesRegex(ValueError, "expected nvcc"):
            win.verify(self.cache, "12.6")

    def test_alternate_nvrtc_dll_cannot_replace_the_primary(self):
        self.toolkit(self.cache)
        dll = self.cache / "bin/nvrtc64_120_0.dll"
        dll.rename(self.cache / "bin/nvrtc64_120_0.alt.dll")
        with self.assertRaisesRegex(ValueError, r"nvrtc64_120_0\.dll"):
            win.verify(self.cache, "12.6")

    def test_runtime_directory_is_on_the_exported_path(self):
        self.toolkit(self.cache)
        runtime = self.cache / "bin/x64"
        runtime.mkdir()
        for dll in (self.cache / "bin").glob("*.dll"):
            dll.rename(runtime / dll.name)
        win.verify(self.cache, "12.6")
        self.assertEqual(list(win.binary_dirs(self.cache)), [self.cache / "bin", runtime])

    @patch.object(win.subprocess, "run")
    def test_download_installer_and_revalidation_failures_propagate(self, run):
        failure = subprocess.CalledProcessError(1, "installer")
        for results in ([failure], [None, failure]):
            run.side_effect = results
            with self.assertRaises(subprocess.CalledProcessError):
                win.prepare(self.cache, self.system, False, False)
        run.side_effect = [None, None]
        with self.assertRaisesRegex(ValueError, "missing CUDA files"):
            win.prepare(self.cache, self.system, False, False)
        self.assertTrue(all(c.kwargs["check"] for c in run.call_args_list))


class CompilerLauncherTests(unittest.TestCase):
    def test_only_object_compilation_uses_launcher(self):
        # Windows runners build via build.bat. Exercise the same recipe boundary
        # there without requiring GNU Make or a POSIX shell.
        recipes = [line.strip() for line in (ROOT / "Makefile").read_text().splitlines()
                   if line.startswith("\t") and ("$(CC)" in line or "$(NVCC)" in line)]
        objects = [line for line in recipes if " -c " in line]
        self.assertTrue(objects)
        self.assertTrue(all(line.startswith("$(CC_LAUNCHER) ") for line in objects))
        self.assertFalse(any("$(CC_LAUNCHER)" in line for line in recipes if line not in objects))
        if os.name == "posix":
            plain, wrapped = [], []
            for launcher, result in (("", plain), ("sccache", wrapped)):
                commands = subprocess.check_output(
                    ["make", "-nB", "-j2", f"CC_LAUNCHER={launcher}", "all"], cwd=ROOT, text=True)
                result.extend(line.strip() for line in commands.splitlines() if " -c " in line)
            self.assertTrue(any("src/" in line and ".c " in line for line in plain))
            self.assertTrue(any("tests/" in line and ".cu " in line for line in plain))
            self.assertCountEqual(wrapped, ["sccache " + line for line in plain])


if __name__ == "__main__":
    unittest.main()
