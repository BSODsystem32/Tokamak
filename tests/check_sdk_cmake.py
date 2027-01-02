# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
"""Compile the CLI guide's CMake example against a static-only build layout."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    guide = (ROOT / "docs/CLI_GUIDE.md").read_text(encoding="utf-8")
    blocks = re.findall(r"^```cmake\n(.*?)^```$", guide, flags=re.M | re.S)
    example, = [block for block in blocks if "find_package(Tokamak" in block]
    windows = os.name == "nt"
    library = "tkm_static.lib" if windows else "libtkm.a"
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        sdk = work / "sdk"
        for folder in ("lib", "include", "cmake"):
            (sdk / folder).mkdir(parents=True)
        shutil.copyfile(ROOT / library, sdk / "lib" / library)
        shutil.copyfile(ROOT / "include/tkm.h", sdk / "include/tkm.h")
        shutil.copyfile(ROOT / "packaging/TokamakConfig.cmake", sdk / "cmake/TokamakConfig.cmake")
        # Pull a real GPU object into the link, without needing a GPU on the runner.
        (work / "app.c").write_text(
            '#include "tkm.h"\n'
            'TkmRuntime *(*volatile ignite)(const TkmGraph *, const char *) = tkm_runtime_ignite;\n'
            'int main(void) { return ignite == 0; }\n', encoding="utf-8")
        (work / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.18)\n"
            "project(StaticSDK LANGUAGES C)\n"
            "set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreaded)\n"
            "add_executable(app app.c)\n" + example +
            "get_target_property(kind Tokamak::tokamak TYPE)\n"
            "if(NOT kind STREQUAL \"STATIC_LIBRARY\")\n"
            "  message(FATAL_ERROR \"The example selected a non-static target\")\n"
            "endif()\n", encoding="utf-8")
        flags = ["-G", "NMake Makefiles"] if windows else []
        subprocess.run(["cmake", "-S", ".", "-B", "build", *flags,
                        f"-DTokamak_DIR={sdk / 'cmake'}"], cwd=work, check=True)
        subprocess.run(["cmake", "--build", "build"], cwd=work, check=True)


if __name__ == "__main__":
    main()
