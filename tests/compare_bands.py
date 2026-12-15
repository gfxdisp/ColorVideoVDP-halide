"""Check each display's pixels per degree and the spatial frequency bands
(stage 5's band count and peak frequencies) against the official code.

Runs tests/dump_bands for several sizes, then computes the same with the
official vvdp_display_geometry (reading our data/display_models.json) and
lpyr_dec, for every display, for both versions (0.5.8: old_band_peaks true,
0.6.0: false), with pycvvdp's dev_0_6_0 from test_data/official/dev_0_6_0
(tests/install_official.py).

Usage:
    python tests/compare_bands.py build-win/Release/dump_bands.exe
"""

import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "test_data" / "official" / "dev_0_6_0"))
from pycvvdp.display_model import vvdp_display_geometry  # noqa: E402
from pycvvdp.lpyr_dec import lpyr_dec  # noqa: E402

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
    failures = 0
    for version, old_band_peaks in (("0.5.8", True), ("0.6.0", False)):
        failures += check_version(args, version, old_band_peaks, sizes)
    return 1 if failures else 0


def check_version(args, version, old_band_peaks, sizes):
    """One version's cases; returns the number that failed."""
    output = subprocess.run([str(args.exe), version, *sizes], capture_output=True, text=True,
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
        try:
            pyramid = lpyr_dec(width, height, official_ppd, "cpu", padding_type="symmetric",
                               old_band_peaks=old_band_peaks)
        except Exception as e:  # e.g. too small: ours must have no bands then
            if count != 0:
                failures += 1
                print(f"FAIL {version} {name} {width}x{height}: {count} bands, but the official "
                      f"refuses it ({e})")
            continue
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
            print(f"FAIL {version} {name} {width}x{height}: {'; '.join(problems)}")

    print(f"{version}: {len(lines) - failures}/{len(lines)} display x size cases match "
          f"({len(lines) // len(SIZES)} displays, {len(SIZES)} sizes)")
    return failures


if __name__ == "__main__":
    sys.exit(main())
