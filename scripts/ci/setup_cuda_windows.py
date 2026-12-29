"""Select a complete Windows CUDA installation without overlaying partial restores."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from metrics import compiler_version


VERSION = "12.6"
INSTALLER = ("https://developer.download.nvidia.com/compute/cuda/12.6.3/"
             "network_installers/cuda_12.6.3_windows_network.exe")
PACKAGES = ("nvcc", "cudart", "nvrtc", "nvrtc_dev", "cublas", "cublas_dev")
FILES = ("bin/nvcc.exe", "bin/nvcc.profile", "bin/ptxas.exe", "bin/cudafe++.exe",
         "bin/fatbinary.exe", "bin/nvlink.exe", "nvvm/bin/cicc.exe",
         "nvvm/libdevice/libdevice.10.bc", "include/cuda.h",
         "include/cuda_runtime.h", "include/cuda_runtime_api.h",
         "include/nvrtc.h", "include/cublas_v2.h", "include/cublasLt.h",
         "lib/x64/cuda.lib", "lib/x64/cudart.lib", "lib/x64/nvrtc.lib",
         "lib/x64/cublas.lib", "lib/x64/cublasLt.lib")


def available(path):
    return path.is_file() and path.stat().st_size > 0


def binary_dirs(root):
    yield root / "bin"
    if (root / "bin/x64").is_dir():
        yield root / "bin/x64"


def verify(root, version):
    major = version.split(".")[0]
    # CUDA 12.6 also ships nvrtc64_120_0.alt.dll. It cannot satisfy the
    # primary DLL name requested by binaries linked with nvrtc.lib.
    dlls = (f"cudart64_{major}.dll", f"nvrtc64_{major}0_0.dll",
            f"nvrtc-builtins64_{version.replace('.', '')}.dll",
            f"cublas64_{major}.dll", f"cublasLt64_{major}.dll")
    missing = [name for name in FILES if not available(root / name)]
    for name in dlls:
        if not any(available(directory / name) for directory in binary_dirs(root)):
            missing.append(name)
    if missing:
        raise ValueError("missing CUDA files: " + ", ".join(missing))
    compiler = compiler_version(root)
    if not compiler.startswith(version + "."):
        raise ValueError(f"expected nvcc {version}, got {compiler}")


def install():
    with tempfile.TemporaryDirectory() as temp:
        exe = Path(temp) / "cuda_net.exe"
        subprocess.run(["curl.exe", "-fsSL", "--retry", "3", "-o", exe, INSTALLER], check=True)
        subprocess.run([exe, "-s", "-n", *(f"{p}_{VERSION}" for p in PACKAGES)], check=True)


def prepare(cache, system, hit, publish):
    if hit:
        try:
            verify(cache, VERSION)
        except (ValueError, OSError) as error:
            print(f"::warning::Invalid Windows CUDA cache. Using system setup. {error}")
        else:
            return cache, "restored"
    try:
        verify(system, VERSION)
    except (ValueError, OSError):
        install()
        verify(system, VERSION)
    # A partial archive cannot be reused as a save destination.
    if hit or cache.exists():
        return system, "repaired"
    if publish:
        try:
            shutil.copytree(system, cache)
            verify(cache, VERSION)
        except (ValueError, OSError) as error:
            print(f"::warning::Could not stage Windows toolkit. Using installed copy. {error}")
            return system, "system"
        return cache, "staged"
    return system, "system"


def main():
    cache = Path(os.environ["RUNNER_TEMP"]) / "tkm-cuda-win-v2"
    system = Path(os.environ["ProgramFiles"]) / "NVIDIA GPU Computing Toolkit/CUDA" / f"v{VERSION}"
    root, source = prepare(cache, system, os.environ.get("EXACT_HIT") == "true",
                           os.environ.get("PUBLISH_CUDA") == "true")
    print(f"Verified CUDA {VERSION} at {root} ({source})")
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
        print(f"source={source}", f"cache-hit={str(source == 'restored').lower()}", sep="\n", file=out)
    with open(os.environ["GITHUB_ENV"], "a", encoding="utf-8") as out:
        print(f"CUDA_HOME={root}", f"CUDA_PATH={root}", sep="\n", file=out)
    with open(os.environ["GITHUB_PATH"], "a", encoding="utf-8") as out:
        for directory in binary_dirs(root):
            print(directory, file=out)


if __name__ == "__main__":
    main()
