"""Reject partial Studio captures and cross-recipe playback without starting a server."""

import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_studio_demo as demo


class StudioTest(unittest.TestCase):
    def setUp(self):
        self.request = dict(dsl="x", mode="train", batch=32, warmup=3, steps=25)
        self.row = dict(ok=True, source="live", timing_version=1, mode="train", precision="fp16",
                        last_loss=None, batch=32, steps=25, warmup=3, codegen_ignite_ms=3,
                        ms_per_step=2, exec_ms=50, samples_per_sec=16000)

    def test_capture(self):
        self.assertTrue(demo.valid_snapshot(self.row, self.request))
        for field, value in (("steps", 24), ("batch", 2), ("warmup", 2), ("mode", "inference"),
                             ("source", "snapshot"), ("last_loss", 0), ("exec_ms", 51),
                             ("ms_per_step", math.inf), ("samples_per_sec", 0), ("ok", False)):
            with self.subTest(field=field):
                self.assertFalse(demo.valid_snapshot(dict(self.row, **{field: value}), self.request))
        for field in self.row:
            with self.subTest(missing=field):
                self.assertFalse(demo.valid_snapshot({k: v for k, v in self.row.items() if k != field},
                                                     self.request))

    @unittest.skipUnless(shutil.which("node"), "optional Node runtime for static playback")
    def test_replay(self):
        row = dict(self.row, source="snapshot", binary_sha256="a"*64, revision="b"*40,
                   lr=0.001, cache="private", cuda_cache_disable=1)
        snapshot = {"compile": {"x|train": {"summary": {"has_loss_sink": True}}},
                    "bench": {"x|train": row, "y|infer": dict(row, mode="inference"),
                              "legacy|train": {"ok": True, "ms_per_step": 1},
                              "bad|train": dict(row, binary_sha256="invalid")}}
        script = demo.build_shim_js(snapshot, []).removeprefix("<script>").removesuffix("</script>")
        setup = """
global.window = {fetch() {throw Error('network')}, addEventListener() {}};
global.Response = class {constructor(body) {this.result = JSON.parse(body)}};
"""
        checks = """
(async () => {
  const request = async (args, expected) => {
    const body = JSON.stringify({dsl:'x', mode:'train', batch:32, steps:25, ...args});
    const response = await window.fetch('/api/graph/bench', {body});
    const result = response.result;
    if (result.ok !== expected || (expected && result.source !== 'snapshot')) throw Error(body);
  };
  for (const args of [{}, {mode:'auto'}, {dsl:'y', mode:'infer'},
                      {dsl:'y', mode:'inference'}, {dsl:'y', mode:'auto'}])
    await request(args, true);
  for (const args of [{mode:'infer'}, {mode:'invalid'}, {dsl:'y'}, {batch:1}, {warmup:0},
                      {steps:24}, {lr:0}, {dsl:'legacy'}, {dsl:'bad'}, {precision:'bf16'},
                      {cache:'disabled'}]) await request(args, false);
})().catch(e => { console.error(e); process.exitCode = 1; });
"""
        subprocess.run(["node", "-"], input=setup + script + checks, text=True, check=True,
                       timeout=15)


if __name__ == "__main__":
    unittest.main()
