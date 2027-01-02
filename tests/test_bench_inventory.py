import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "bench"))
import inventory as inv


class InventoryTest(unittest.TestCase):
    def test_expected_sets(self):
        manifest = inv.inventory()
        self.assertEqual(len(manifest["history"]), 155)
        self.assertEqual(len(manifest["points"]), 2589)
        measured = [row for row in manifest["points"] if row["baseline_status"] != "not_measured"]
        self.assertEqual(len(measured), 869)
        self.assertEqual(len(manifest["assets"]), 12)
        self.assertEqual(manifest["history"][154]["requirement"], "functional")

    def changed(self, file, before, after):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        dest = Path(directory.name) / file
        text = (inv.DATA / file).read_text(encoding="utf-8")
        self.assertIn(before, text)
        dest.write_text(text.replace(before, after, 1), encoding="utf-8")
        return dest

    def test_no_history_gaps_or_duplicates(self):
        for start in [18, 20, 22]:
            with self.subTest(start=start), self.assertRaises(ValueError):
                inv.history(self.changed("history.csv", "19,22", f"{start},22"),
                            inv.ROOT / "docs" / "BENCHMARKS-14.4.md")

    def test_wrong_document(self):
        with self.assertRaisesRegex(ValueError, "revision"):
            inv.history(inv.DATA / "history.csv", inv.DATA / "README.md")

    def test_coverage_is_immutable(self):
        for before, after in [("not_measured", "0"), ("not_measured", "clear"),
                              ("D64T64W0F,", "D64T64W0,"), ("D64T64W0,", "renamed,")]:
            with self.subTest(after=after), self.assertRaises(ValueError):
                inv.coverage(self.changed("coverage.csv", before, after))

    def test_model_snapshot(self):
        with (inv.DATA / "models.csv").open(encoding="utf-8") as handle:
            next(handle)
            revision = next(handle).split(",")[1]
        for before, after in [(revision, "0" * 40), ("config.json", "absent.json"),
                              ("config.json", "../config.json"), ("config.json", "config.py")]:
            with self.subTest(after=after), self.assertRaises(ValueError):
                inv.models(self.changed("models.csv", before, after))


if __name__ == "__main__":
    unittest.main()
