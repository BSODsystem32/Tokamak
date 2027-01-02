# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
"""Exercise asset replacement offline. No GitHub credentials or remote writes."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "release"))
import repair

TAG, SHA = "v1.2.3", "a" * 40
URL = "https://uploads.github.com/repos/example/sdk/releases/42/assets"


class RepairTests(unittest.TestCase):
    def setUp(self):
        env = patch.object(os, "environ", dict(os.environ, GITHUB_REPOSITORY="example/sdk"))
        env.start()
        self.addCleanup(env.stop)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.release = dict(id=42, tag_name=TAG, draft=False, prerelease=False,
                            immutable=False, upload_url=URL + "{?name,label}")
        self.commit = SHA
        self.assets = {1: "unrelated.txt"}
        self.events = []
        for index, name in enumerate(repair.FILES, 10):
            (self.folder / name).write_bytes(name.encode())
            self.assets[index] = name

    def get(self, route, *, pages=False):
        if route == f"git/ref/tags/{TAG}":
            return {"ref": f"refs/tags/{TAG}", "object": {"type": "commit", "sha": self.commit}}
        if route == "releases/42":
            return self.release
        self.assertEqual(route, "releases/42/assets?per_page=100")
        self.assertTrue(pages)
        rows = [dict(id=k, name=v) for k, v in self.assets.items()]
        return [rows[:2], rows[2:]]

    def remove(self, identifier):
        self.events.append(("delete", self.assets.pop(identifier)))

    def send(self, url, path):
        self.assertEqual(url, URL)
        self.assertNotIn(path.name, self.assets.values())
        self.events.append(("upload", path.name))
        identifier = 100 + len(self.events)
        self.assets[identifier] = path.name
        return dict(id=identifier, name=path.name, state="uploaded", size=path.stat().st_size)

    def run_repair(self):
        repair.replace_assets(self.folder, 42, TAG, SHA, get=self.get, remove=self.remove, send=self.send)

    def test_checksums_last_and_unrelated_assets_preserved(self):
        del self.assets[11]  # recover a missing package from a partial repair
        self.run_repair()
        self.assertEqual(self.assets[1], "unrelated.txt")
        self.assertEqual([name for action, name in self.events if action == "upload"], list(repair.FILES))
        self.assertEqual(self.events[-2:], [("delete", "SHA256SUMS.txt"), ("upload", "SHA256SUMS.txt")])
        self.assertCountEqual(self.assets.values(), [*repair.FILES, "unrelated.txt"])

    def test_refuse_before_first_delete(self):
        for changes in (dict(id=43), dict(tag_name="v1.2.4"), dict(immutable=None), dict(draft=True),
                        dict(upload_url=URL.replace("/42/", "/43/")),
                        dict(upload_url=URL.replace("uploads.github.com", "example.org"))):
            with self.subTest(changes=changes), patch.dict(self.release, changes), self.assertRaises(ValueError):
                self.run_repair()
        with patch.dict(self.assets, {99: repair.FILES[0]}), self.assertRaises(ValueError):
            self.run_repair()
        self.commit = "b" * 40
        with self.assertRaises(ValueError):
            self.run_repair()
        self.assertEqual(self.events, [])

    def test_recreated_release_after_delete(self):
        remove = self.remove

        def replace_release(asset):
            remove(asset)
            self.release["id"] = 43

        self.remove = replace_release
        with self.assertRaisesRegex(ValueError, "release was replaced"):
            self.run_repair()
        self.assertEqual(self.events, [("delete", repair.FILES[0])])

    def test_stop_before_manifest_if_state_changes(self):
        send = self.send

        def freeze(url, path):
            result = send(url, path)
            if path.name == repair.FILES[-2]:
                self.release["immutable"] = True
            return result

        self.send = freeze
        with self.assertRaises(ValueError):
            self.run_repair()
        self.assertEqual(self.assets[14], "SHA256SUMS.txt")
        self.assertEqual(len(self.events), 8)

    def test_stop_before_deleting_a_concurrent_replacement(self):
        send = self.send

        def replace_next(url, path):
            result = send(url, path)
            self.assets[99] = self.assets.pop(11)
            return result

        self.send = replace_next
        with self.assertRaisesRegex(ValueError, "assets changed"):
            self.run_repair()
        self.assertEqual(self.assets[99], repair.FILES[1])
        self.assertEqual(len(self.events), 2)

    def test_entry_point_rejects_unpinned_or_unconfirmed_repairs(self):
        with patch.object(repair, "context", return_value=("repair", TAG, SHA)) as context, \
                patch.object(repair, "replace_assets") as replace, \
                patch.dict(os.environ, {"TARGET_TAG": TAG, "PINNED_RELEASE_ID": ""}):
            self.assertRaises(ValueError, repair.main)
            os.environ["PINNED_RELEASE_ID"] = "42"
            os.environ["TARGET_TAG"] = "v1.2.4"
            self.assertRaises(ValueError, repair.main)
            os.environ["TARGET_TAG"] = TAG
            for mode in ("publish", "verify"):
                context.return_value = (mode, TAG, SHA)
                self.assertRaises(ValueError, repair.main)
            replace.assert_not_called()
            context.return_value = ("repair", TAG, SHA)
            repair.main()
            replace.assert_called_once_with(Path.cwd(), 42, TAG, SHA)

    def test_mismatched_receipts_or_inventory_fail(self):
        with patch.object(self, "send", return_value={"state": "starter"}), self.assertRaises(ValueError):
            self.run_repair()
        send = self.send

        def lost_asset(url, path):
            result = send(url, path)
            if path.name == "SHA256SUMS.txt":
                del self.assets[result["id"]]
            return result

        self.send = lost_asset
        with self.assertRaisesRegex(ValueError, "assets changed"):
            self.run_repair()

    def test_api_paths_and_payload(self):
        path = self.folder / repair.FILES[0]
        with patch.object(subprocess, "run") as delete:
            repair.delete(23)
            delete.assert_called_once_with(["gh", "api", "--method", "DELETE",
                                            "repos/example/sdk/releases/assets/23"], check=True)
        with patch.object(subprocess, "check_output", return_value=b'{"id":123}') as post:
            self.assertEqual(repair.upload(URL, path), {"id": 123})
            post.assert_called_once_with(["gh", "api", "--method", "POST", URL + "?name=" + path.name,
                                          "-H", "Content-Type: application/octet-stream", "--input", str(path)])
