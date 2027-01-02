# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
"""Exercise the publisher with synthetic events and no access to GitHub."""
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "release"))
import preflight
import repair

SHA = "a" * 40
TAG = "v1.2.3"
REF = f"refs/tags/{TAG}"
EVENT = dict(GITHUB_EVENT_NAME="workflow_dispatch", GITHUB_REF=REF, GITHUB_SHA=SHA)
COMMIT = dict(type="commit", sha=SHA)
RELEASE = dict(id=42, tag_name=TAG, draft=False, prerelease=False, immutable=False)
HEADER = """#define TKM_VERSION_MAJOR 1
#define TKM_VERSION_MINOR 2
#define TKM_VERSION_PATCH 3
#define TKM_VERSION_STR "1.2.3"
"""


class ReleasePolicy(unittest.TestCase):
    def test_macros_and_cli(self):
        self.assertEqual(preflight.version(HEADER), TAG)
        for bad in (HEADER.replace("1.2.3", "1.2.4"), HEADER.replace("MAJOR 1", "MAJOR 01"),
                    HEADER.replace("MINOR", "IGNORED"), HEADER + HEADER):
            self.assertRaises(ValueError, preflight.version, bad)
        with patch("preflight.subprocess.check_output", return_value=f"Tokamak {TAG}\n") as run:
            preflight.check_cli(Path("tkm"), TAG)
            run.return_value = "Tokamak v1.2.2\n"
            self.assertRaises(ValueError, preflight.check_cli, Path("tkm"), TAG)

    def test_read_only_by_default(self):
        for ref in ("refs/heads/main", REF):
            env = dict(EVENT, GITHUB_REF=ref)
            self.assertEqual(preflight.target(env, SHA, TAG), "verify")
            self.assertRaises(ValueError, preflight.target, dict(env, RELEASE_TAG=TAG), SHA, TAG)
        self.assertRaises(ValueError, preflight.target, EVENT, "b" * 40, TAG)
        self.assertRaises(ValueError, preflight.target, dict(EVENT, GITHUB_REF=REF+"2"), SHA, TAG)
        self.assertRaises(ValueError, preflight.target, dict(EVENT, RELEASE_MODE="other"), SHA, TAG)
        self.assertRaises(ValueError, preflight.target, dict(EVENT, GITHUB_EVENT_NAME="pull_request"), SHA, TAG)

    def test_publish_and_repair_need_exact_confirmation(self):
        for mode in ("publish", "repair"):
            event = dict(EVENT, RELEASE_MODE=mode, RELEASE_TAG=TAG)
            self.assertEqual(preflight.target(event, SHA, TAG), mode)
            for ref in ("refs/heads/" + TAG, "refs/heads/main", REF + ".0", REF + "-rc.1"):
                self.assertRaises(ValueError, preflight.target, dict(event, GITHUB_REF=ref), SHA, TAG)
            for value in ("", "v1.2.4", 'v1.2.3"$(date)', TAG + "\nsha=" + SHA, TAG + " "):
                self.assertRaises(ValueError, preflight.target, dict(event, RELEASE_TAG=value), SHA, TAG)

    def test_tag_push_is_not_a_deletion(self):
        event = dict(EVENT, GITHUB_EVENT_NAME="push", TAG_DELETED="false")
        self.assertEqual(preflight.target(event, SHA, TAG), "publish")
        self.assertRaises(ValueError, preflight.target, dict(event, TAG_DELETED="true"), SHA, TAG)
        self.assertRaises(ValueError, preflight.target, dict(event, GITHUB_REF="refs/heads/main"), SHA, TAG)

    def test_exact_tag_resolution(self):
        annotated = dict(type="tag", sha="c" * 40)
        ref = dict(ref=REF, object=annotated)
        read = Mock(side_effect=[ref, dict(object=COMMIT)])
        preflight.check_remote(TAG, SHA, "verify", read)
        self.assertEqual([c.args[0] for c in read.call_args_list],
                         [f"git/ref/tags/{TAG}", "git/tags/" + annotated["sha"]])
        for response in ([ref, dict(object=annotated)], [dict(ref=REF+"1", object=COMMIT)],
                         [ref, dict(object=dict(type="tree", sha=SHA))],
                         [dict(ref=REF, object=dict(type="commit", sha="d"*40))]):
            self.assertRaises(ValueError, preflight.check_remote, TAG, SHA, "verify", Mock(side_effect=response))

    def test_remote_checks_fail_closed(self):
        def reader(result):
            return Mock(side_effect=[dict(ref=REF, object=COMMIT), result])
        preflight.check_remote(TAG, SHA, "publish", reader([[]]))
        self.assertEqual(preflight.check_remote(TAG, SHA, "repair", reader([[], [RELEASE]])), 42)
        self.assertRaises(ValueError, preflight.check_remote, TAG, SHA, "repair",
                          reader([[RELEASE]]), expected=41)
        for pages in ([], [[RELEASE]], [[], [RELEASE]], [[dict(RELEASE, draft=True)]]):
            self.assertRaises(ValueError, preflight.check_remote, TAG, SHA, "publish", reader(pages))
        for rows in ([], [RELEASE, RELEASE]):
            self.assertRaises(ValueError, preflight.check_remote, TAG, SHA, "repair", reader([rows]))
        for flag in ("immutable", "draft", "prerelease"):
            missing = RELEASE.copy()
            del missing[flag]
            for row in [missing] + [dict(RELEASE, **{flag: v}) for v in (True, None, 0, "", "false")]:
                with self.subTest(row=row), self.assertRaises(ValueError):
                    preflight.check_remote(TAG, SHA, "repair", reader([[row]]))
        for value in (0, -1, None, "42", True):
            self.assertRaises(ValueError, preflight.check_remote, TAG, SHA, "repair",
                              reader([[dict(RELEASE, id=value)]]))
        self.assertRaises(subprocess.CalledProcessError, preflight.check_remote, TAG, SHA, "publish",
                          reader(subprocess.CalledProcessError(1, "gh")))

    def test_guard_rejects_legacy_dispatch_without_running_the_ref(self):
        legacy = b"on:\n  workflow_dispatch:\n    inputs:\n      release_tag:\n        required: false\n"
        source = [(ROOT / file).read_bytes() for file in preflight.PUBLISHER]
        advertised = f"{'b' * 40}\t{REF}\n"  # annotated tag, peeled to the commit below
        self.assertRaises(ValueError, preflight.check_dispatch_ref, TAG)
        with patch("preflight.subprocess.check_output", side_effect=[advertised, SHA, legacy]) as read:
            with self.assertRaisesRegex(ValueError, "do not dispatch"):
                preflight.check_dispatch_ref(REF)
            self.assertEqual(read.call_count, 3)
            self.assertEqual(read.call_args.args[0], ["git", "cat-file", "blob",
                                                      f"{SHA}:.github/workflows/release.yml"])
        with patch("preflight.subprocess.check_output", side_effect=[advertised, SHA, *source]):
            preflight.check_dispatch_ref(REF)
        with patch("preflight.subprocess.check_output", side_effect=[advertised, SHA, *source[:-1], b""]):
            self.assertRaises(ValueError, preflight.check_dispatch_ref, REF)
        guide = (ROOT / "docs/RELEASING.md").read_text(encoding="utf-8")
        self.assertLess(guide.index("v14.6.0"), guide.index("| Event |"))
        self.assertIn("--check-ref refs/heads/main", guide)

    def test_pin_survives_job_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "outputs"
            # Restoring an empty native environment value can unset it on Windows.
            with patch.object(os, "environ", dict(EVENT, GITHUB_OUTPUT=str(output))), \
                    patch("preflight.context", return_value=("repair", TAG, SHA)), \
                    patch("preflight.check_remote", return_value=42) as check, \
                    patch.object(sys, "argv", ["preflight.py"]):
                preflight.main()
                self.assertIn("release_id=42", output.read_text().splitlines())
                sys.argv.append("--recheck")
                for bad in ("", "0", "42\n", "42.0", "-42", " 42"):
                    os.environ["PINNED_RELEASE_ID"] = bad
                    self.assertRaises(ValueError, preflight.main)
                os.environ["PINNED_RELEASE_ID"] = "42"
                preflight.main()
                check.assert_called_with(TAG, SHA, "repair", expected=42)
                self.assertEqual(output.read_text().count("release_id="), 1)

    def test_local_preview_uses_the_checked_out_commit(self):
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        tag = preflight.version((ROOT / "include/tkm.h").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "outputs"
            env = dict(os.environ, GITHUB_REF="refs/heads/example", GITHUB_EVENT_NAME="workflow_dispatch",
                       GITHUB_OUTPUT=str(output), GITHUB_SHA=sha, RELEASE_MODE="verify", RELEASE_TAG="")
            subprocess.run([sys.executable, "-B", preflight.__file__], cwd=ROOT, env=env,
                           stdout=subprocess.PIPE, check=True)
            self.assertEqual(output.read_text().splitlines(), ["mode=verify", f"tag={tag}", f"sha={sha}"])

    def test_collect_exactly_four_assets(self):
        bash = "bash"
        if os.name == "nt":
            bash = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Git/bin/bash.exe"
            if not bash.is_file():
                self.skipTest("archive collector requires Git Bash on Windows")
        action = (ROOT / ".github/actions/collect-release/action.yml").read_text(encoding="utf-8")
        script = textwrap.dedent(action.split("      run: |\n", 1)[1])
        names = set(re.findall(r"(?m)^ +name: (tkm-.*)$", action))
        for case in ("complete", "missing", "empty", "unexpected"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                assets = set(names)
                if case == "missing":
                    assets.pop()
                if case == "unexpected":
                    assets.add("audit.json")
                for name in assets:
                    empty = case == "empty" and name == "tkm-windows-x64.zip"
                    (Path(tmp) / name).write_bytes(b"" if empty else name.encode())
                result = subprocess.run([bash, "--noprofile", "--norc", "-c",
                                         'export PATH="/usr/bin:/bin:$PATH"\n' + script],
                                        cwd=tmp, capture_output=True)
                self.assertEqual(result.returncode == 0, case == "complete", result.stderr)
                sums = Path(tmp) / "SHA256SUMS.txt"
                self.assertEqual(sums.exists(), case == "complete")
                if sums.exists():
                    # GNU text and Git Bash binary markers both identify the same bytes.
                    rows = sums.read_text().splitlines()
                    self.assertEqual(len(rows), len(names))
                    self.assertCountEqual([(line[:64], line[66:]) for line in rows],
                                          [(hashlib.sha256(n.encode()).hexdigest(), n) for n in names])
                    self.assertTrue(all(line[64:66] in ("  ", " *") for line in rows))

    def test_job_permissions_and_inventory(self):
        wf = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
        read, write = wf.split("\n  publish-github-release:\n")
        self.assertIn("default: verify", read)
        self.assertNotIn(": write", read)
        self.assertNotIn("gh release", read)
        self.assertIn("if: needs.preflight.outputs.mode == 'verify'", read)
        self.assertIn("github.ref_type == 'tag'", write)
        self.assertIn("needs.preflight.outputs.mode == 'repair'", write)
        self.assertNotIn("inputs.release_tag", write)
        self.assertEqual(wf.count("inputs.release_tag"), 1)
        self.assertEqual(wf.count("persist-credentials: false"), 4)
        self.assertEqual(wf.count("ref: ${{ needs.preflight.outputs.sha }}"), 3)
        self.assertEqual(wf.count("preflight.py --cli"), 2)
        self.assertLess(write.index("preflight.py"), write.index("attest-build-provenance"))
        self.assertIn('gh release create "$TARGET_TAG" --verify-tag', write)
        self.assertIn("release_id: ${{ steps.check.outputs.release_id }}", read)
        self.assertIn("PINNED_RELEASE_ID: ${{ needs.preflight.outputs.release_id }}", write)
        self.assertEqual(write.count("preflight.py --recheck"), 2)
        self.assertLess(write.index("preflight.py --recheck"), write.index("attest-build-provenance"))
        self.assertLess(write.index("attest-build-provenance"), write.rindex("preflight.py --recheck"))
        self.assertLess(write.rindex("preflight.py --recheck"), write.index("case \"$MODE\""))
        self.assertIn("python3 -B ../scripts/release/repair.py", write.split("repair)")[1])
        self.assertNotIn("gh release upload", write)
        self.assertNotIn("--clobber", write)
        action = (ROOT / ".github/actions/collect-release/action.yml").read_text(encoding="utf-8")
        names = set(re.findall(r"(?m)^ +name: (tkm-.*)$", action))
        self.assertEqual(names, {f"tkm-{kind}{os_name}" for kind in ("", "sdk-")
                                 for os_name in ("linux-x64.tar.gz", "windows-x64.zip")})
        self.assertCountEqual(repair.FILES[:-1], names)
        self.assertEqual(repair.FILES[-1], "SHA256SUMS.txt")
        self.assertIn("sha256sum --check --strict", action)
        ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        self.assertEqual(ci.count("test_release*.py"), 2)


if __name__ == "__main__":
    unittest.main()
