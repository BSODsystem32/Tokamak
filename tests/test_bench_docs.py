"""Verify the documented release, provenance and the portable demo without a GPU."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]


class DocumentationTest(unittest.TestCase):
    def test_cross_references(self):
        readme = (ROOT / "README.MD").read_text(encoding="utf8")
        selected = readme.split("## 📊 Selected Benchmarks", 1)[1].split("</details>", 1)[0]
        self.assertEqual(len([x for x in selected.splitlines() if x.startswith("| ")]), 14)
        baseline = (ROOT / "docs/BENCHMARKS.md").read_text(encoding="utf8")
        pointer = json.loads((ROOT / "benchmarks/baseline.json").read_text(encoding="utf8"))
        self.assertIn("revision `" + pointer["sha"][:12] + "`", selected)
        for job, unit in (("train-N-mnist", "ms/update"), ("language-N-qwen3", "tokens/s")):
            cells = [line.split("|") for line in baseline.splitlines()
                     if line.startswith("| ") and "`" + job + "`" in line]
            self.assertEqual(len(cells), 1, job)
            median = cells[0][3].strip().split()[0]
            self.assertIn(f"**{median} {unit}**", selected)
        self.assertIn("## Paired comparisons", baseline)
        guide = (ROOT / "docs/CLI_GUIDE.md").read_text(encoding="utf8")
        for title in ("CUDA Graph Replay", "End-to-End Training"):
            anchor = "BENCHMARKS.md#" + title.lower().replace(" ", "-")
            self.assertIn("## " + title, baseline)
            self.assertIn("docs/" + anchor, selected)
            self.assertIn("(" + anchor + ")", guide)
        self.assertIn("v14.3.0](https://", selected)
        self.assertIn("v11.0.0](https://", selected)
        self.assertEqual(selected.count("/dab739b175f1c22fd905a3c8d47b953eb1cfa974/"), 12)
        for name in ("README.MD", "docs/CLI_GUIDE.md", "docs/CI.md", "benchmarks/README.md",
                     "docs/CASE_STUDY_RESEARCH_TO_PROD.md", "docs/BENCHMARKS.md", "CONTRIBUTING.md"):
            path = ROOT / name
            for target in re.findall(r"\]\(([^ )\n]+)\)", path.read_text(encoding="utf8")):
                if not re.match(r"(?i)^(?:[a-z][\w+.-]*:|#|/)", target):
                    link = target.split("#", 1)[0]
                    if link and not any(char in link for char in ("(", "$", "{", "*")):
                        self.assertTrue((path.parent / link).exists(), (name, link))

    def test_snapshot(self):
        path = ROOT / "docs/studio/index.html"
        with path.open(encoding="utf8") as f:
            row = next(line for line in f if "const SNAP =" in line)
        snapshot = json.JSONDecoder().raw_decode(row.split("const SNAP =", 1)[1].lstrip())[0]
        baseline = json.loads((ROOT / "benchmarks/baseline.json").read_text(encoding="utf8"))
        manifest = ROOT / "benchmarks/runs" / baseline["sha"][:12] / "manifest.json"
        binary = json.loads(manifest.read_text(encoding="utf8"))["binaries"]["Ccli"]
        self.assertEqual(len(snapshot["compile"]), 14)
        cases = snapshot["bench"]
        self.assertEqual(Counter(v["mode"] for v in cases.values()), dict(train=6, inference=1))
        for k, v in cases.items():
            self.assertEqual(v["source"], "snapshot")
            self.assertEqual(v["revision"], baseline["sha"])
            self.assertEqual(v["binary_sha256"], binary)
            self.assertEqual(v["timing_version"], 1)
            self.assertEqual(v["dsl_sha256"], hashlib.sha256(k.rsplit("|", 1)[0].encode()).hexdigest())
            self.assertIsNone(v["last_loss"])
            self.assertEqual((v["steps"], v["warmup"]), (25, 3))
            self.assertGreater(v["ms_per_step"], 0)
            self.assertAlmostEqual(v["ms_per_step"] * 25 / v["exec_ms"], 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
