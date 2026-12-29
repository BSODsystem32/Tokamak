"""Populate a relocatable, job-local CUDA toolkit for Ubuntu 22.04 CI."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import cuda_toolkit


REPO = "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64"
BASE = ("cuda-nvcc", "cuda-cudart-dev")
EXTRA = ("cuda-driver-dev", "cuda-nvrtc-dev", "libcublas-dev")
MANIFEST = ".tkm-packages.json"


def packages(version, profile):
    names = BASE + EXTRA if profile == "full" else BASE
    return [f"{name}-{version.replace('.', '-')}" for name in names]


def phase(label):
    subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("metrics.py")),
                    "phase", label], check=True)


def install(root, version, profile):
    names = packages(version, profile)
    with tempfile.TemporaryDirectory() as tmp:
        keyring = Path(tmp) / "cuda-keyring_1.1-1_all.deb"
        subprocess.run(["wget", "-q", "-O", keyring, f"{REPO}/{keyring.name}"], check=True)
        subprocess.run(["sudo", "dpkg", "-i", keyring], check=True)
    subprocess.run(["sudo", "apt-get", "update", "-qq"], check=True)
    subprocess.run(["sudo", "apt-get", "install", "-y", "--no-install-recommends",
                    *names], check=True)
    versions = subprocess.check_output(
        ["dpkg-query", "-W", "-f=${Package}\t${Version}\n", *names], text=True)
    stage(Path("/usr/local") / f"cuda-{version}", root, profile)
    manifest = dict(line.split("\t") for line in versions.splitlines())
    (root / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def stage(source, root, profile):
    # Never unpack a cache as root. Copy the package layout as the runner user.
    shutil.copytree(source, root, symlinks=True)
    # Some toolkit builds use absolute links back into the original prefix.
    # Keep those links valid when the archive is restored on an empty runner.
    for link in root.rglob("*"):
        if link.is_symlink():
            target = link.readlink()
            if target.is_relative_to(source):
                relative = os.path.relpath(root / target.relative_to(source), link.parent)
                link.unlink()
                link.symlink_to(relative)
    if profile == "full":
        alias = root / "lib64/stubs/libcuda.so.1"
        if not alias.exists() and not alias.is_symlink():
            alias.symlink_to("libcuda.so")


def check(root, version, profile):
    installed = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    if (not isinstance(installed, dict) or set(installed) != set(packages(version, profile))
            or not all(isinstance(v, str) and v for v in installed.values())):
        raise ValueError("CUDA package manifest mismatch")
    cuda_toolkit.verify(root, version, profile)
    # Check the relocated include and link search paths even on CPU-only runners.
    with tempfile.TemporaryDirectory() as tmp:
        if profile == "headers":
            subprocess.run(["cc", "-I", root / "include", "-x", "c", "-c", "-",
                            "-o", Path(tmp) / "probe.o"],
                           input="#include <cuda_runtime.h>\n", text=True, check=True)
        else:
            source = Path(tmp) / "probe.cu"
            source.write_text(
                "#include <cuda.h>\n#include <nvrtc.h>\n#include <cublas_v2.h>\n"
                "#include <cublasLt.h>\n__global__ void probe() {}\n"
                "int main() { int a,b; cublasHandle_t h; cublasLtHandle_t l;\n"
                "  return cuInit(0) || nvrtcVersion(&a,&b) || cublasCreate(&h) || cublasLtCreate(&l); }\n",
                encoding="ascii")
            subprocess.run([root / "bin/nvcc", "-arch=sm_86", source, "-o", Path(tmp) / "probe",
                            "-L", root / "lib64", "-L", root / "lib64/stubs",
                            "-lnvrtc", "-lcuda", "-lcublas", "-lcublasLt"], check=True)
    print(f"Verified CUDA {version} ({profile}): {installed}", flush=True)


def prepare(temp, version, profile, hit):
    root = temp / "tkm-cuda-v2"
    if hit:
        phase("CUDA validation")
        try:
            check(root, version, profile)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            print(f"::warning::Invalid CUDA cache. Reinstalling in isolation. {error}", flush=True)
        else:
            return root, "restored"

    # A failed extraction can leave files behind even when cache-hit is empty.
    # Do not merge them into a new installation or publish the repaired tree.
    repair = hit or root.exists() or root.is_symlink()
    if repair:
        root = Path(tempfile.mkdtemp(prefix="tkm-cuda-repair-", dir=temp)) / "toolkit"
    phase("CUDA install")
    install(root, version, profile)
    phase("CUDA validation")
    check(root, version, profile)
    return root, "repaired" if repair else "installed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=("12.6", "13.3"))
    parser.add_argument("profile", choices=("full", "headers"))
    args = parser.parse_args()
    root, source = prepare(Path(os.environ["RUNNER_TEMP"]), args.version, args.profile,
                           os.environ.get("EXACT_HIT") == "true")
    print(f"CUDA toolkit source: {source}")
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
        print(f"source={source}", f"cache-hit={str(source == 'restored').lower()}", sep="\n", file=out)
    with open(os.environ["GITHUB_PATH"], "a", encoding="utf-8") as out:
        print(root / "bin", file=out)
    libraries = [str(root / "lib64"), str(root / "lib64/stubs")]
    if os.getenv("LD_LIBRARY_PATH"):
        libraries.append(os.environ["LD_LIBRARY_PATH"])
    with open(os.environ["GITHUB_ENV"], "a", encoding="utf-8") as out:
        print(f"CUDA_HOME={root}", f"CUDA_PATH={root}",
              f"LD_LIBRARY_PATH={':'.join(libraries)}", sep="\n", file=out)


if __name__ == "__main__":
    main()
