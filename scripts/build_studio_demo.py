#!/usr/bin/env python3
"""
Build a zero-dependency static GitHub Pages live demo of Tokamak Studio.

Launches a local `tkm studio` instance on an ephemeral localhost port, captures
live compiler, Arena memory-map, Formula Lab, Operator Registry, and GPU
benchmark snapshots, and bundles them with the exact embedded Studio HTML into
`docs/studio/index.html` using a lightweight `window.fetch` replay shim.

Usage:
    python scripts/build_studio_demo.py [--tkm ./tkm.exe] [--out docs/studio/index.html]
"""

from __future__ import annotations

import argparse
import hashlib
import math
import tempfile
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_req(base: str, path: str, payload: dict | None = None, timeout: float = 120.0) -> bytes:
    url = base + path
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "X-Tokamak-Studio": "1",
            },
        )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def wait_ready(base: str, proc: subprocess.Popen, timeout: float = 15.0) -> dict:
    deadline = time.time() + timeout
    last_err = None
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"tkm studio exited early with code {proc.returncode}")
        try:
            raw = http_req(base, "/api/info", timeout=2.0)
            return json.loads(raw.decode("utf-8"))
        except Exception as exc:
            last_err = exc
            time.sleep(0.15)
    raise RuntimeError(f"Timed out waiting for tkm studio: {last_err}")


def norm_dsl(s: str) -> str:
    return "\n".join(line.rstrip() for line in s.replace("\r\n", "\n").strip().split("\n"))


def extract_js_templates(html: str) -> tuple[list[tuple[str, str]], list[dict]]:
    # Extract G_TPLS entries: {k:'...',d:"..."}
    g_match = re.search(r"const G_TPLS=\[(.*?)\];", html, re.S)
    g_tpls: list[tuple[str, str]] = []
    if g_match:
        for m in re.finditer(r"\{k:'([^']+)',d:(\"(?:\\.|[^\"\\])*\")\}", g_match.group(1)):
            key = m.group(1)
            dsl = json.loads(m.group(2))
            g_tpls.append((key, dsl))

    # Extract F_PRESETS entries: {n:'...',m:'...',e:'...',w:0}
    f_match = re.search(r"const F_PRESETS=\[(.*?)\];", html, re.S)
    f_presets: list[dict] = []
    if f_match:
        for m in re.finditer(
            r"\{n:'([^']+)',m:'([^']+)',e:'((?:\\.|[^'\\])*)',w:(\d+)\}",
            f_match.group(1),
        ):
            f_presets.append(
                {
                    "name": m.group(1),
                    "mode": m.group(2),
                    "expr": m.group(3).replace("\\'", "'"),
                    "has_w": bool(int(m.group(4))),
                }
            )
    return g_tpls, f_presets


def build_shim_js(snapshot: dict, extra_tpls: list[dict]) -> str:
    snap_json = json.dumps(snapshot, separators=(",", ":"), ensure_ascii=False)
    # Escape closing script tags safely
    snap_json = snap_json.replace("</", "<\\/")
    extra_json = json.dumps(extra_tpls, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")

    return f"""<script>
(function(){{
  const SNAP = {snap_json};
  const EXTRA_TPLS = {extra_json};
  function normDsl(s){{
    return String(s||'').replace(/\\r\\n/g,'\\n').trim().split('\\n').map(l=>l.replace(/[ \\t]+$/,'')).join('\\n');
  }}
  function jsonResp(obj, status){{
    return Promise.resolve(new Response(JSON.stringify(obj), {{
      status: status || 200,
      headers: {{'Content-Type':'application/json'}}
    }}));
  }}
  const origFetch = window.fetch.bind(window);
  window.fetch = function(url, opt){{
    const u = String(url||'');
    if(!u.startsWith('/api/')) return origFetch(url, opt);
    if(u === '/api/info') return jsonResp(SNAP.info);
    if(u === '/api/ops') return jsonResp(SNAP.ops);
    let body = {{}};
    try {{ body = opt && opt.body ? JSON.parse(opt.body) : {{}}; }} catch(e) {{}}
    if(u === '/api/graph/compile'){{
      const d = normDsl(body.dsl);
      const mode = body.mode || 'train';
      const hit = SNAP.compile[d + '|' + mode] || SNAP.compile[d + '|train'] || SNAP.compile[d + '|infer'];
      if(hit) return jsonResp(hit);
      return jsonResp({{
        ok: false,
        error: 'Static Web Demo replays pre-compiled Tokamak compiler snapshots. Select any Quick Template or Research Model above, or run `tkm studio --open` locally for live NVRTC compilation of arbitrary DSL edits.'
      }});
    }}
    if(u === '/api/graph/bench'){{
      const d = normDsl(body.dsl);
      const requested = body.mode === 'inference' ? 'infer' : (body.mode ?? 'auto');
      const mode = requested === 'auto'
        ? (SNAP.compile[d + '|train']?.summary?.has_loss_sink === true ? 'train' : 'infer')
        : requested;
      const hit = SNAP.bench[d + '|' + mode];
      if(hit && hit.ok === true && hit.source === 'snapshot' && hit.timing_version === 1 &&
         hit.mode === (mode === 'train' ? 'train' : 'inference') &&
         hit.batch === (body.batch ?? 32) && hit.steps === (body.steps ?? 20) &&
         hit.warmup === (body.warmup ?? 3) && hit.lr === (body.lr ?? 0.001) &&
         (body.precision === undefined || body.precision === hit.precision) &&
         (body.cache === undefined || body.cache === hit.cache) &&
         /^[a-f0-9]{{64}}$/.test(hit.binary_sha256) && /^[a-f0-9]{{40}}$/.test(hit.revision) &&
         ['fp16', 'bf16'].includes(hit.precision) && hit.cache === 'private' &&
         hit.last_loss === null && hit.cuda_cache_disable === 1 &&
         [hit.codegen_ignite_ms, hit.exec_ms, hit.ms_per_step, hit.samples_per_sec]
           .every(x => Number.isFinite(x) && x > 0))
        return jsonResp(hit);
      return jsonResp({{
        ok: false,
        error: 'No matching recorded timing for this recipe. Run `tkm studio --open` locally to benchmark custom DSL graphs.'
      }});
    }}
    if(u === '/api/formula/analyze'){{
      const expr = String(body.expr || '').trim();
      const mode = String(body.mode || 'pointwise');
      const hasW = body.has_w ? '1' : '0';
      const hit = SNAP.formula[mode + '|' + hasW + '|' + expr] || SNAP.formula['expr|' + expr];
      if(hit) return jsonResp(hit);
      return jsonResp({{
        ok: false,
        error: 'Static Web Demo includes snapshots for all Formula Presets and every Operator Registry Lab entry. Run `tkm studio --open` locally for live symbolic differentiation of custom formulas.'
      }});
    }}
    return jsonResp({{ok:false, error:'Unknown endpoint in static demo: ' + u}}, 404);
  }};

  window.addEventListener('DOMContentLoaded', function(){{
    // Inject extra full-scale research model buttons into Quick Templates
    const box = document.getElementById('g-presets');
    if(box && EXTRA_TPLS.length){{
      const inject = function(){{
        EXTRA_TPLS.forEach(function(item){{
          if(box.querySelector('[data-demo-tpl=\"'+item.id+'\"]')) return;
          const b = document.createElement('button');
          b.className = 'btn sm';
          b.style.borderColor = '#532e75';
          b.style.color = '#e9d5ff';
          b.style.background = '#231333';
          b.setAttribute('data-demo-tpl', item.id);
          b.title = item.label;
          b.textContent = item.label;
          b.onclick = function(){{
            const dslEl = document.getElementById('g-dsl');
            if(dslEl) dslEl.value = item.dsl;
            if(typeof CUR_FILE !== 'undefined') CUR_FILE = item.file;
            if(typeof updateCliCmd === 'function') updateCliCmd();
            if(typeof runCompile === 'function') runCompile(true);
          }};
          box.appendChild(b);
        }});
      }};
      setTimeout(inject, 120);
      const langSel = document.getElementById('lang-sel');
      if(langSel) langSel.addEventListener('change', function(){{ setTimeout(inject, 40); }});
    }}
  }});
}})();
</script>"""


DEMO_BANNER_HTML = """<div id="tkm-demo-banner" style="background:linear-gradient(90deg,#0f2537,#1c1638);border-bottom:1px solid #2b4c6f;padding:7px 18px;display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;font-size:12.5px;color:#dbeafe;">
  <div>
    <strong style="color:#38bdf8;">⚡ Static Live Demo</strong>
    <span style="color:#cbd5e1;"> — Zero-GPU interactive preview powered by real <code>Tokamak</code> compiler, Static Arena, Formula Lab &amp; RTX 3060 snapshots. Click any template, switch to <b>GPU Fusion View</b>, inspect <b>Arena Memory Map</b> &amp; generated <b>NVRTC CUDA C++</b>, or open <b>Formula Lab</b>.</span>
  </div>
  <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
    <code style="background:#080c14;border:1px solid #24314a;padding:3px 8px;border-radius:6px;color:#34d399;font-size:11.5px;">tkm studio --open</code>
    <a href="https://github.com/BSODsystem32/Tokamak" target="_blank" rel="noopener" style="background:#0284c7;color:#fff;text-decoration:none;padding:4px 10px;border-radius:6px;font-weight:600;font-size:12px;">GitHub Repo &rarr;</a>
  </div>
</div>"""


def valid_snapshot(result: dict, payload: dict) -> bool:
    if (result.get("ok") is not True or result.get("source") != "live"
            or result.get("timing_version") != 1 or result.get("last_loss", 0) is not None
            or result.get("precision") not in ("fp16", "bf16")
            or result.get("mode") != ("train" if payload["mode"] == "train" else "inference")
            or any(result.get(k) != payload[k] for k in ("batch", "steps", "warmup"))):
        return False
    for key in ("ms_per_step", "exec_ms", "samples_per_sec", "codegen_ignite_ms"):
        value = result.get(key)
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            return False
    return (math.isclose(result["ms_per_step"] * result["steps"], result["exec_ms"])
            and math.isclose(result["ms_per_step"] * result["samples_per_sec"],
                             1000 * result["batch"]))


def main() -> int:
    parser = argparse.ArgumentParser()
    default_tkm = "./tkm.exe" if os.name == "nt" else "./tkm"
    parser.add_argument("--tkm", default=default_tkm, help="Path to tkm executable")
    parser.add_argument("--out", default="docs/studio/index.html", help="Output static HTML path")
    parser.add_argument("--bench-steps", type=int, default=25, help="Benchmark steps per template")
    args = parser.parse_args()

    tkm_path = Path(args.tkm).resolve()
    if not tkm_path.is_file():
        print(f"ERROR: tkm binary not found at {tkm_path}", file=sys.stderr)
        return 1

    if not 1 <= args.bench_steps <= 200:
        parser.error("--bench-steps must be between 1 and 200")
    with tkm_path.open("rb") as stream:
        binary_hash = hashlib.sha256(stream.read()).hexdigest()
    try:
        revision = subprocess.check_output(
            ["git", "-C", str(tkm_path.parent), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
        print("[demo] No build revision available. Omitting timing snapshots.")

    port = pick_free_port()
    base = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env["CUDA_CACHE_DISABLE"] = "1"
    cache = tempfile.TemporaryDirectory()
    env["TKM_CACHE_DIR"] = cache.name
    env["TKM_NO_CACHE"] = "0"

    proc = subprocess.Popen(
        [str(tkm_path), "studio", "--host", "127.0.0.1", "--port", str(port)],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        info = wait_ready(base, proc)
        print(f"[demo] Connected to Tokamak Studio {info.get('version')} on {info.get('gpu_name', 'CPU')}")

        html = http_req(base, "/").decode("utf-8")
        ops = json.loads(http_req(base, "/api/ops").decode("utf-8"))
        g_tpls, f_presets = extract_js_templates(html)
        print(f"[demo] Found {len(g_tpls)} graph templates, {len(f_presets)} formula presets, {len(ops.get('ops', []))} ops")

        repo_root = Path(__file__).resolve().parent.parent
        extra_models = [
            ("exotic_llama", "Research: Exotic Llama (GQA+QKNorm+SoftCap)", "models/exotic_llama.tkm"),
            ("tiny_hybrid_ssm", "Research: Hybrid GDN+GQA+MoE", "models/tiny_hybrid_ssm.tkm"),
        ]
        extra_tpls: list[dict] = []
        all_graphs: list[tuple[str, str, int]] = [(k, d, 32) for k, d in g_tpls]
        for mid, label, rel_path in extra_models:
            p = repo_root / rel_path
            if p.is_file():
                dsl_text = p.read_text(encoding="utf-8")
                extra_tpls.append({"id": mid, "label": label, "file": p.name, "dsl": dsl_text})
                all_graphs.append((mid, dsl_text, 4))

        compile_map: dict[str, dict] = {}
        bench_map: dict[str, dict] = {}
        for name, dsl, default_batch in all_graphs:
            nd = norm_dsl(dsl)
            for mode in ("train", "infer"):
                # Default studio batch is 32 for built-in templates
                batch = 32 if name in dict(g_tpls) else default_batch
                res = json.loads(
                    http_req(
                        base,
                        "/api/graph/compile",
                        {"dsl": dsl, "batch": batch, "mode": mode, "emit_cuda": True},
                    ).decode("utf-8")
                )
                compile_map[f"{nd}|{mode}"] = res
                if revision and res.get("ok") and res["summary"]["has_loss_sink"] == (mode == "train"):
                    try:
                        payload = {"dsl": dsl, "batch": batch, "mode": mode, "steps": args.bench_steps,
                                   "warmup": 3, "lr": 0.001}
                        bres = json.loads(http_req(base, "/api/graph/bench", payload,
                                                  timeout=180.0).decode("utf-8"))
                        if not valid_snapshot(bres, payload):
                            raise ValueError("incomplete or mismatched benchmark response")
                        bench_map[f"{nd}|{mode}"] = dict(
                            bres, source="snapshot", lr=payload["lr"], revision=revision,
                            binary_sha256=binary_hash, dsl_sha256=hashlib.sha256(nd.encode()).hexdigest(),
                            cache="private", cuda_cache_disable=1)
                        print(f"  [graph] {name:18s} {mode} {bres['ms_per_step']:.3f} ms/step")
                    except Exception as exc:
                        print(f"  [graph] {name:18s} bench unavailable: {exc}")
                elif not res.get("ok"):
                    print(f"  [graph] {name:18s} compile err: {res.get('error')}")

        formula_map: dict[str, dict] = {}
        for fp in f_presets:
            req = {
                "name": fp["name"],
                "mode": fp["mode"],
                "expr": fp["expr"],
                "has_w": fp["has_w"],
                "w": 1.0,
                "fval": 1.0,
                "xmin": -4.0,
                "xmax": 4.0,
                "samples": 241,
            }
            res = json.loads(http_req(base, "/api/formula/analyze", req).decode("utf-8"))
            key = f"{fp['mode']}|{'1' if fp['has_w'] else '0'}|{fp['expr'].strip()}"
            formula_map[key] = res
            formula_map[f"expr|{fp['expr'].strip()}"] = res

        # Also pre-analyze every built-in op that exposes a Lab button
        op_count = 0
        for op in ops.get("ops", []):
            expr = (op.get("fwd_expr") or "").strip()
            if not expr:
                continue
            has_w = bool(op.get("has_weight"))
            k_full = f"pointwise|{'1' if has_w else '0'}|{expr}"
            if k_full in formula_map:
                continue
            req = {
                "name": op["name"],
                "mode": "pointwise",
                "expr": expr,
                "has_w": has_w,
                "w": float(op.get("default_fval") or 1.0),
                "fval": float(op.get("default_fval") or 1.0),
                "xmin": -4.0,
                "xmax": 4.0,
                "samples": 241,
            }
            res = json.loads(http_req(base, "/api/formula/analyze", req).decode("utf-8"))
            if res.get("ok"):
                formula_map[k_full] = res
                formula_map[f"expr|{expr}"] = res
                op_count += 1
        print(f"[demo] Captured {len(f_presets)} formula presets + {op_count} operator Lab snapshots")

        # Annotate info badge for static demo transparency
        info["demo_mode"] = True
        if info.get("gpu_name"):
            info["gpu_name"] = f"{info['gpu_name']} (Static Demo Snapshot)"

        snapshot = {
            "info": info,
            "ops": ops,
            "compile": compile_map,
            "bench": bench_map,
            "formula": formula_map,
        }

        shim_js = build_shim_js(snapshot, extra_tpls)
        out_html = html.replace("<head>", "<head>\n" + shim_js, 1)
        out_html = out_html.replace("<body>", "<body>\n" + DEMO_BANNER_HTML, 1)
        out_html = out_html.replace(
            "<title>Tokamak Studio</title>",
            "<title>Tokamak Studio — Interactive Static Demo</title>",
            1,
        )

        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(out_html, encoding="utf-8")
        size_kb = out_path.stat().st_size / 1024.0
        print(f"[demo] Wrote {out_path} ({size_kb:.1f} KB)")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        cache.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
