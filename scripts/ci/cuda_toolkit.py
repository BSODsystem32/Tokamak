"""Check the CUDA installation that a hosted Linux job will actually use."""
import argparse
import re
import subprocess
from pathlib import Path


HEADERS = ("bin/nvcc", "include/cuda_runtime.h", "include/cuda_runtime_api.h")
FULL = HEADERS + (
    "bin/ptxas", "include/cuda.h", "include/nvrtc.h", "include/cublas_v2.h",
    "include/cublasLt.h", "lib64/libcudart.so", "lib64/libnvrtc.so",
    "lib64/libcublas.so", "lib64/libcublasLt.so", "lib64/stubs/libcuda.so",
    "lib64/stubs/libcuda.so.1",
)


def verify(root, version, profile):
    required = {"headers": HEADERS, "full": FULL}[profile]
    missing = [name for name in required if not (root / name).is_file()]
    if profile == "full" and not any(p.is_file() for p in (root / "lib64").glob("libnvrtc-builtins.so*")):
        missing.append("lib64/libnvrtc-builtins.so*")
    if missing:
        raise ValueError("missing CUDA files: " + ", ".join(missing))
    if profile == "full":
        stub = root / "lib64/stubs/libcuda.so"
        if not stub.with_suffix(".so.1").samefile(stub):
            raise ValueError("libcuda.so.1 does not point to the toolkit driver stub")
    output = subprocess.check_output([str(root / "bin/nvcc"), "--version"],
                                     text=True, timeout=15)
    found = re.search(r"\brelease (\d+\.\d+),", output)
    if not found or found[1] != version:
        raise ValueError(f"expected nvcc release {version}, got {output.strip()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("version")
    parser.add_argument("profile", choices=("full", "headers"))
    args = parser.parse_args()
    try:
        verify(args.root, args.version, args.profile)
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        parser.exit(1, f"CUDA toolkit check failed: {error}\n")
    print(f"Verified CUDA {args.version} ({args.profile}) at {args.root}")


if __name__ == "__main__":
    main()
