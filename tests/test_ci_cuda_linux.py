"""Offline tests of the cache policy and Linux installer boundaries."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/ci"))
import setup_cuda_linux as setup


class LinuxSetupTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.temp = Path(folder.name)
        self.cache = self.temp / "tkm-cuda-v2"
        timer = patch.object(setup, "phase")
        self.addCleanup(timer.stop)
        timer.start()

    def manifest(self, profile="full"):
        self.cache.mkdir()
        names = setup.packages("12.6", profile)
        (self.cache / setup.MANIFEST).write_text(
            json.dumps(dict.fromkeys(names, "installed")), encoding="utf-8")

    @patch.object(setup, "install")
    @patch.object(setup, "check")
    def test_cold_then_warm(self, check, install):
        root, source = setup.prepare(self.temp, "13.3", "full", False)
        self.assertEqual((root, source), (self.cache, "installed"))
        install.assert_called_once_with(self.cache, "13.3", "full")
        check.assert_called_once_with(self.cache, "13.3", "full")
        root, source = setup.prepare(self.temp, "13.3", "full", True)
        self.assertEqual((root, source), (self.cache, "restored"))
        self.assertEqual(check.call_count, 2)
        self.assertEqual(install.call_count, 1)

    @patch("builtins.print")
    @patch.object(setup, "install")
    @patch.object(setup, "check")
    def test_rejected_or_partial_restore_is_isolated(self, check, install, output):
        self.cache.mkdir()
        old = self.cache / "stale.so"
        old.touch()
        for hit, error in ((False, None), (True, PermissionError("unreadable")),
                           (True, ValueError("invalid")), (True, subprocess.CalledProcessError(1, "nvcc"))):
            with self.subTest(hit=hit, error=error):
                check.side_effect = [error, None] if hit else [None]
                root, source = setup.prepare(self.temp, "12.6", "full", hit)
                self.assertEqual(source, "repaired")
                self.assertNotEqual(root, self.cache)
                self.assertTrue(old.exists())
                install.assert_called_with(root, "12.6", "full")
                check.assert_called_with(root, "12.6", "full")
        self.assertEqual(output.call_count, 3)

    @patch.object(setup, "install")
    def test_failed_install_or_fresh_validation_stops_job(self, install):
        with self.assertRaises(FileNotFoundError):
            setup.prepare(self.temp, "13.3", "full", False)
        install.side_effect = subprocess.CalledProcessError(1, "apt-get")
        with self.assertRaises(subprocess.CalledProcessError):
            setup.prepare(self.temp, "13.3", "full", False)

    def test_stage_is_independent_of_apt_prefix(self):
        prefix = self.temp / "prefix"
        lib = prefix / "lib64/stubs"
        lib.mkdir(parents=True)
        (lib / "libcuda.so").write_text("driver", encoding="ascii")
        if os.name == "posix":
            (prefix / "inside").symlink_to(lib / "libcuda.so")
            setup.stage(prefix, self.cache, "full")
            self.assertEqual((self.cache / "lib64/stubs/libcuda.so.1").readlink(), Path("libcuda.so"))
            self.assertFalse((self.cache / "inside").readlink().is_absolute())
        else:
            setup.stage(prefix, self.cache, "headers")
        prefix.rename(self.temp / "moved")
        self.assertEqual((self.cache / "lib64/stubs/libcuda.so").read_text(), "driver")
        if os.name == "posix":
            self.assertEqual((self.cache / "inside").read_text(), "driver")

    def test_headers_cannot_supply_full_link_or_different_version(self):
        self.manifest("headers")
        with self.assertRaisesRegex(ValueError, "manifest"):
            setup.check(self.cache, "12.6", "full")
        with self.assertRaisesRegex(ValueError, "manifest"):
            setup.check(self.cache, "13.3", "headers")

    @patch.object(setup.cuda_toolkit, "verify")
    @patch.object(setup.subprocess, "run")
    def test_headers_use_the_relocated_c_include_path(self, run, verify):
        self.manifest("headers")
        setup.check(self.cache, "12.6", "headers")
        verify.assert_called_once_with(self.cache, "12.6", "headers")
        self.assertEqual(run.call_args.args[0][:3], ["cc", "-I", self.cache / "include"])
        self.assertIn("cuda_runtime.h", run.call_args.kwargs["input"])
        self.assertTrue(run.call_args.kwargs["check"])

    def test_workflow_cache_writers_and_key_separation(self):
        action = (ROOT / ".github/actions/setup-cuda-linux/action.yml").read_text(encoding="utf-8")
        key = next(line for line in action.splitlines() if "key: cuda-v2-" in line)
        for item in ("runner.arch", "inputs.version", "inputs.profile", "hashFiles("):
            self.assertIn(item, key)
        self.assertNotIn("restore-keys:", action)
        for condition in ("github.event_name == 'push'", "github.ref == 'refs/heads/main'",
                          "inputs.publish == 'true'", "steps.setup.outputs.source == 'installed'"):
            self.assertIn(condition, action)
        ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        ql = (ROOT / ".github/workflows/codeql.yml").read_text(encoding="utf-8")
        self.assertEqual(ci.count("uses: ./.github/actions/setup-cuda-linux"), 2)
        self.assertEqual(ci.count("profile: full"), 2)
        self.assertEqual(ci.count("publish: 'true'"), 1)
        self.assertNotIn("publish: 'true'", ci.split("  asan-ubsan-and-lint:", 1)[1])
        self.assertIn("profile: headers", ql)
        self.assertNotIn("ubuntu2204-min-v1", ci + ql)

    @patch.object(setup.cuda_toolkit, "verify")
    @patch.object(setup.subprocess, "run")
    def test_compile_probe_links_but_never_runs_gpu_code(self, run, verify):
        self.manifest()
        setup.check(self.cache, "12.6", "full")
        verify.assert_called_once_with(self.cache, "12.6", "full")
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[0], self.cache / "bin/nvcc")
        self.assertTrue({"-lcublas", "-lcublasLt", "-lnvrtc", "-lcuda"} <= set(cmd))
        self.assertTrue(run.call_args.kwargs["check"])
        self.assertEqual(run.call_count, 1)

    @patch.object(setup, "prepare")
    def test_workflow_environment_selects_validated_tree(self, prepare):
        fixed = self.temp / "isolated toolkit"
        prepare.return_value = fixed, "repaired"
        output, path, env = [self.temp / f for f in ("output", "path", "env")]
        with patch.dict(os.environ, RUNNER_TEMP=str(self.temp), EXACT_HIT="true",
                        GITHUB_OUTPUT=str(output), GITHUB_PATH=str(path), GITHUB_ENV=str(env),
                        LD_LIBRARY_PATH="/original"), patch.object(sys, "argv", ["setup", "12.6", "full"]):
            setup.main()
        prepare.assert_called_once_with(self.temp, "12.6", "full", True)
        self.assertEqual(path.read_text().strip(), str(fixed / "bin"))
        self.assertIn("cache-hit=false", output.read_text())
        self.assertIn(f"CUDA_HOME={fixed}", env.read_text())
        self.assertIn(f"{fixed / 'lib64/stubs'}:/original", env.read_text())


if __name__ == "__main__":
    unittest.main()
