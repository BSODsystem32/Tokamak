"""Build an independent benchmark against an existing Tokamak static library."""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from inventory import require
from protocol import digest, write


SOURCE = Path(__file__).resolve().parents[2] / "benchmarks" / "native"


def compiler_environment():
    env = os.environ.copy()
    if os.name != "nt" or (shutil.which("cl") and env.get("INCLUDE")):
        return env
    vswhere = (Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio" /
               "Installer" / "vswhere.exe")
    installation = subprocess.check_output(
        [vswhere, "-latest", "-products", "*", "-requires",
         "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
        text=True).strip()
    batch = Path(installation) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    require(batch.is_absolute() and batch.is_file(), "initialize an x64 MSVC developer prompt")
    # Only the installed Visual Studio environment script is evaluated by cmd.
    result = subprocess.check_output(
        [os.environ["COMSPEC"], "/d", "/c", "call vcvars64.bat >nul && set"], cwd=batch.parent,
        text=True, errors="replace")
    for line in result.splitlines():
        key, sep, value = line.partition("=")
        if key and sep:
            env[key.upper()] = value
    return env


def revision(root):
    def git(*args):
        return subprocess.check_output(["git", "-C", root, *args], text=True).strip()
    require(not git("status", "--porcelain", "-uno"), "build from a clean checkout")
    sha = git("rev-parse", "HEAD")
    require(re.fullmatch("[a-f0-9]{40}", sha), "no source revision")
    return sha


def build(name, engine, folder, sm):
    require(re.fullmatch("[a-z][a-z0-9_]*", name), "invalid program name")
    require(re.fullmatch("[0-9]{2,3}[af]?", sm), "supply an SM such as 86")
    engine = engine.resolve(strict=True)
    driver = (SOURCE / (name + ".cu")).resolve(strict=True)
    lib = engine / ("tkm_static.lib" if os.name == "nt" else "libtkm.a")
    require(lib.is_file(), "build Tokamak core first")
    inputs = [driver, *sorted(SOURCE.glob("*.cuh")), Path(__file__), lib,
              engine / "include/tkm.h", engine / "src/tkm_gpu_internal.cuh"]
    objects = []
    if name == "startup":
        inputs.append(engine / "src/tkm_nvrtc.cu")
    if name in ("llm", "align", "media"):
        inputs.append(engine / "examples/hf_common.h")
        if name in ("align", "media"):
            inputs.append(engine / "examples/hf_vlm_common.h")
        extras = ("tkm_tokenizer", "tkm_image") if name == "align" else ("tkm_tokenizer", "tkm_grammar")
        if name == "media":
            inputs.extend(engine / "examples" / h for h in ("hf_whisper_common.h", "hf_diffusion_common.h"))
            extras = ("tkm_tokenizer", "tkm_image", "tkm_audio")
        for extra in extras:
            objects.append(engine / (f"build/obj/extra/{extra}.obj" if os.name == "nt"
                                     else f"build/{extra}.c.o"))
        inputs.extend(objects)
    files = {str(p): digest(p) for p in inputs}
    sha = revision(engine)
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    exe = folder / (name + (".exe" if os.name == "nt" else ""))
    env = compiler_environment()
    nvcc = shutil.which("nvcc", path=env.get("PATH"))
    require(nvcc, "nvcc is required")
    cmd = [nvcc, "-std=c++17", "-O3", "-arch=sm_" + sm, "-I" + str(engine / "include"),
           "-I" + str(engine / "src"), "-I" + str(engine / "examples"), str(driver),
           *map(str, objects), str(lib), "-lnvrtc", "-lcuda", "-lcublas",
           "-lcublasLt", "-o", str(exe)]
    if os.name == "nt":
        cmd.extend(["-allow-unsupported-compiler", "-Xcompiler", "/O2,/utf-8,/wd4819,/wd4996",
                    "-Xlinker", "/STACK:8388608", "-lws2_32"])
    else:
        cmd.extend(["-lm", "-lpthread"])
    report = dict(revision=sha, files=files, argv=cmd, sm=sm, exit_code=None,
                  toolkit=subprocess.check_output([nvcc, "--version"], text=True, env=env))
    start = time.perf_counter_ns()
    try:
        with (folder / "build.log").open("xb") as stream:
            report["exit_code"] = subprocess.run(cmd, cwd=folder, env=env, stdout=stream,
                                                   stderr=subprocess.STDOUT, timeout=600).returncode
        report["seconds"] = (time.perf_counter_ns() - start) / 1e9
        require(report["exit_code"] == 0, f"link failed, see {folder / 'build.log'}")
        require(revision(engine) == sha and files == {str(p): digest(p) for p in inputs},
                "build inputs changed")
        report["executable"] = digest(exe)
        return exe
    finally:
        write(folder / "build.json", report)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name")
    ap.add_argument("--engine", type=Path, default=Path.cwd())
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sm", required=True)
    o = ap.parse_args()
    print(build(o.name, o.engine, o.out, o.sm))
