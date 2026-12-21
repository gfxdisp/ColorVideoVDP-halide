"""Install the pycvvdp (official ColorVideoVDP) that the tests compare
against into test_data/official/dev_0_6_0/.

It's the official repository's dev_0_6_0 branch (0.6.0 isn't released yet),
which has both versions: 0.6.0 (pycvvdp.cvvdp, cvvdp_parameters.json) and
0.5.8 (pycvvdp.cvvdp_0_5_8, cvvdp_parameters-0_5_8.json: the 0.5.7 release's
parameters, run on 0.6.0's code). It's installed without its dependencies
(--no-deps): it uses the torch, numpy etc. already in this venv (see
tests/requirements.txt), in its own folder because the venv may have another
pycvvdp. The tests run it in its own process, with its folder first on the
search path (tests/run_official.py). It's pinned to a commit so the results
don't change under us; after changing the pin, rerun compare_jod.py with
--refresh-official (its cached results don't know which commit made them).

Usage (once, or again to reinstall):
    .venv\\Scripts\\python tests/install_official.py
"""

import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OFFICIAL_DIR = REPO / "test_data" / "official"

# Folder name -> what pip installs.
OFFICIAL = {
    "dev_0_6_0": "git+https://github.com/gfxdisp/ColorVideoVDP.git"
                 "@176359bb8a05e04c43f7d09d02f4ecb8a231b223",  # dev_0_6_0, 21 Dec 2026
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
