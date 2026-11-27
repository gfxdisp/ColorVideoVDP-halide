"""Install the official ColorVideoVDP versions that tests/compare_jod.py
compares against, each into its own folder in build/official/.

Both are the Python package `pycvvdp`, so they can't be installed into one
environment side by side. Each is installed without its dependencies
(--no-deps): they use the torch, numpy etc. already in this venv (see
tests/requirements.txt). compare_jod.py runs each one in its own process,
with its folder first on the search path (tests/run_official.py).

    0.5.7  the official repository's main branch, at a fixed commit: the 0.5.7
           release (still its version number) plus fixes since, among them the
           pyramid's right-edge bug (see compare_pyramid.py), which the
           release on PyPI still has
    0.6.0  not released yet: the official repository's dev_0_6_0 branch, at a
           fixed commit
Each is pinned to a commit so the results don't change under us.

Usage (once, or again to reinstall):
    .venv\\Scripts\\python tests/install_official.py
"""

import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OFFICIAL_DIR = REPO / "build" / "official"

# Folder name -> what pip installs.
OFFICIAL = {
    "0.5.7": "git+https://github.com/gfxdisp/ColorVideoVDP.git"
             "@5dc1e27af6e8d2d21616e801afcf7c77b9dd1999",  # main, 20 Nov 2026
    "0.6.0": "git+https://github.com/gfxdisp/ColorVideoVDP.git"
             "@925b23e4335d7dd5b97260bfe71caf24698856aa",  # dev_0_6_0, 21 Nov 2026 (the measured band peaks)
}


def main():
    for name, requirement in OFFICIAL.items():
        target = OFFICIAL_DIR / name
        if target.exists():
            shutil.rmtree(target)
        print(f"Installing official {name} ({requirement}) into {target}")
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-compile",
                        "--target", str(target), requirement], check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
