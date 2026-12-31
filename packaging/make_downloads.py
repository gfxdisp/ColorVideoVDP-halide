"""Makes the no-Python downloads from the wheels in dist/: one archive per
system, with the program, the library, cvvdp.h, the JSON files, the libraries
they use and the licences, but not the Python files. See publish_release.md.

Usage, from the repository folder, after building the wheels:
    python packaging/make_downloads.py [wheel folder]   (default: dist/)
The archives go next to the wheels. Runs on any system: the files' permissions
(the Linux and macOS programs are executable) are taken from the wheels.
"""
import io
import os
import re
import sys
import tarfile
import zipfile

# wheel platform tag -> (download name, archive type)
PLATFORMS = {
    "win_amd64": ("windows-x64", "zip"),
    "manylinux_2_28_x86_64": ("linux-x86_64", "tar.gz"),
    "macosx_13_0_arm64": ("macos-arm64", "tar.gz"),
}
repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTRA = {"cvvdp.h": os.path.join(repo, "include", "cvvdp.h"),
         "LICENSE": os.path.join(repo, "LICENSE")}


def files_of(wheel):
    """The wheel's cvvdp_halide/ files but the Python ones: (name, data, mode)."""
    with zipfile.ZipFile(wheel) as z:
        for info in z.infolist():
            name = info.filename
            if (not name.startswith("cvvdp_halide/") or name.endswith("/")
                    or name.endswith(".py") or "__pycache__" in name):
                continue
            mode = (info.external_attr >> 16) & 0o777 or 0o644
            yield name.split("/", 1)[1], z.read(info), mode
    for name, path in EXTRA.items():
        with open(path, "rb") as f:
            yield name, f.read(), 0o644


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else os.path.join(repo, "dist")
    made = 0
    for wheel in sorted(os.listdir(folder)):
        m = re.fullmatch(r"cvvdp_halide-([^-]+)-py3-none-(.+)\.whl", wheel)
        if not m or m.group(2) not in PLATFORMS:
            continue
        version, (system, kind) = m.group(1), PLATFORMS[m.group(2)]
        top = f"cvvdp-halide-{version}-{system}"
        out = os.path.join(folder, f"{top}.{kind}")
        files = list(files_of(os.path.join(folder, wheel)))
        if kind == "zip":
            with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
                for name, data, mode in files:
                    info = zipfile.ZipInfo(f"{top}/{name}", date_time=(2026, 1, 1, 0, 0, 0))
                    info.external_attr = (0o100000 | mode) << 16
                    info.compress_type = zipfile.ZIP_DEFLATED
                    z.writestr(info, data)
        else:
            with tarfile.open(out, "w:gz") as t:
                for name, data, mode in files:
                    info = tarfile.TarInfo(f"{top}/{name}")
                    info.size, info.mode = len(data), mode
                    t.addfile(info, io.BytesIO(data))
        programs = [n for n, _, mode in files if n.startswith("cvvdp-halide") and mode & 0o111]
        if not programs:
            sys.exit(f"{wheel}: no executable cvvdp-halide program in it")
        print(f"made {out} ({len(files)} files, {os.path.getsize(out) / 1e6:.1f} MB)")
        made += 1
    if not made:
        sys.exit(f"no wheels in {folder}")


if __name__ == "__main__":
    main()
