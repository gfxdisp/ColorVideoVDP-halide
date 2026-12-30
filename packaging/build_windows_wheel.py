"""Builds the Windows wheel from a finished Windows build.

Usage (from the repository folder, after a full build: see publish_release.md):
    python packaging/build_windows_wheel.py [build folder] [output folder]
The build folder defaults to build-win/Release, the output folder to dist/.
Needs `pip install build wheel`.

Gathers the library, the program, the DLLs they need (from vcpkg), the
parameter and display JSON files, the Python files and the licences into a
staging folder (build-win/wheel), builds the wheel there and tags it
win_amd64 (hatchling makes a py3-none-any one, as the package has no Python
extension modules; the DLLs make it Windows-only).
"""
import glob
import os
import shutil
import subprocess
import sys

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
build = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(repo, "build-win", "Release"))
out = os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else os.path.join(repo, "dist"))
vcpkg_share = os.path.join(os.path.dirname(build), "vcpkg_installed", "x64-windows", "share")

stage = os.path.join(os.path.dirname(build), "wheel")
package = os.path.join(stage, "src", "cvvdp_halide")
shutil.rmtree(stage, ignore_errors=True)
os.makedirs(package)


def copy(src, dst_folder, name=None):
    if not os.path.isfile(src):
        sys.exit(f"missing: {src}")
    shutil.copy2(src, os.path.join(dst_folder, name or os.path.basename(src)))


# Python files, and the wrapper the cvvdp-halide command runs.
for f in glob.glob(os.path.join(repo, "python", "cvvdp_halide", "*.py")):
    copy(f, package)
copy(os.path.join(repo, "packaging", "_cli.py"), package)

# The library, the program and the files the library reads when it runs.
for name in ["cvvdp.dll", "cvvdp-halide.exe", "cvvdp_parameters.json",
             "cvvdp_parameters-0_5_8.json", "display_models.json", "color_spaces.json"]:
    copy(os.path.join(build, name), package)
# The DLLs the program needs (FFmpeg, OpenEXR, libpng, libjpeg, ...), which
# the build copies next to it; Halide.dll is only for the generators.
for f in glob.glob(os.path.join(build, "*.dll")):
    if os.path.basename(f) not in ("cvvdp.dll", "Halide.dll"):
        copy(f, package)

# Licences: ours, and those of the bundled libraries (vcpkg's copies).
copy(os.path.join(repo, "LICENSE"), stage)
for name in ["ffmpeg", "imath", "libdeflate", "libjpeg-turbo", "libpng", "openexr", "openjph",
             "zlib", "zstd"]:
    copy(os.path.join(vcpkg_share, name, "copyright"), package, "LICENSE." + name)

copy(os.path.join(repo, "packaging", "pyproject.toml"), stage)
copy(os.path.join(repo, "packaging", "pypi_description.md"), stage)

# Build, then tag it as a Windows wheel.
subprocess.check_call([sys.executable, "-m", "build", "--wheel", "--outdir", "dist", "."], cwd=stage)
wheels = glob.glob(os.path.join(stage, "dist", "*-py3-none-any.whl"))
subprocess.check_call([sys.executable, "-m", "wheel", "tags", "--remove", "--platform-tag",
                       "win_amd64"] + wheels)
os.makedirs(out, exist_ok=True)
for f in glob.glob(os.path.join(stage, "dist", "*-win_amd64.whl")):
    shutil.copy2(f, out)
    print("made", os.path.join(out, os.path.basename(f)))
