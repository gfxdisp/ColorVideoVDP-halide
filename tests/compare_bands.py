"""Check each display's pixels per degree and the spatial frequency bands
(stage 5's band count and peak frequencies) against the official code.

Runs tests/dump_bands for several sizes, then computes the same with the
official vvdp_display_geometry (reading our data/display_models.json) and
lpyr_dec, for every display.

Only checks version 0.5.6: the installed pycvvdp is 0.5.7, whose lpyr_dec is
the same as 0.5.6's. (0.6.0 keeps 2 fewer bands below 0.2 cycles/degree; see
bands_below_min_freq in data/cvvdp_versions.json. Not tested.)

Usage:
    python tests/compare_bands.py build/Release/dump_bands.exe
"""

import argparse
import subprocess
import sys
from pathlib import Path

from pycvvdp.display_model import vvdp_display_geometry
from pycvvdp.lpyr_dec import lpyr_dec

REPO = Path(__file__).resolve().parent.parent
# Common video sizes, portrait, and small images where the resolution (not
# the display) limits the number of bands.
SIZES = [(3840, 2160), (1920, 1080), (1280, 720), (720, 1280), (640, 480), (512, 384),
         (256, 256), (100, 75), (64, 48), (8, 8), (3, 2)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("exe", type=Path, help="path to the dump_bands executable")
    parser.add_argument("--tolerance", type=float, default=1e-12,
                        help="largest allowed relative error in ppd and frequencies")
    args = parser.parse_args()

    sizes = [str(n) for size in SIZES for n in size]
    output = subprocess.run([str(args.exe), "0.5.6", *sizes], capture_output=True, text=True,
                            check=True)

    failures = 0
    lines = output.stdout.split("\n")
    lines = [line for line in lines if line.strip()]
    for line in lines:
        fields = line.split()
        name, width, height = fields[0], int(fields[1]), int(fields[2])
        ppd, count = float(fields[3]), int(fields[4])
        frequencies = [float(f) for f in fields[5:]]

        official_ppd = vvdp_display_geometry.load(name, config_paths=[str(REPO / "data")]).get_ppd()
        pyramid = lpyr_dec(width, height, official_ppd, "cpu")
        official = list(pyramid.get_freqs())

        problems = []
        if abs(ppd - official_ppd) > args.tolerance * official_ppd:
            problems.append(f"ppd {ppd:.6g} vs {official_ppd:.6g}")
        if count != pyramid.get_band_count():
            problems.append(f"{count} bands vs {pyramid.get_band_count()}")
        elif any(abs(a - b) > args.tolerance * b for a, b in zip(frequencies, official)):
            problems.append(f"frequencies {frequencies} vs {official}")
        if problems:
            failures += 1
            print(f"FAIL {name} {width}x{height}: {'; '.join(problems)}")

    print(f"{len(lines) - failures}/{len(lines)} display x size cases match "
          f"({len(lines) // len(SIZES)} displays, {len(SIZES)} sizes)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
