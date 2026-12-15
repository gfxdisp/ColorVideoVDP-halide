"""Check stage 6 (contrast sensitivity, castleCSF "weber_fixed_size") against
the official PyTorch ColorVideoVDP.

For each case, this runs tests/dump_pyramid at stage 6, which feeds a pair of
videos through stages 1-6 exactly as main does and saves the last frame's
S_test and S_ref per level. It then computes the same with the official code:
stages 1-5 as in compare_pyramid.py (official log10 L_bkg per level), then
the official castleCSF.sensitivity per band and channel, as the version's
compute_CSF does it:
    0.5.6: both images use the reference's L_bkg, interp1q (installed pycvvdp)
    0.6.0: each uses its own L_bkg, interp1d_equally_spaced (copied below
           from the dev_0_6_0 branch, as the installed pycvvdp is 0.5.7)
times 10^(sensitivity_correction / 20) from data/cvvdp_versions.json.

The installed 0.5.7 pyramid uses 0.5.6's band count, so the 0.6.0 cases use
clips with a side small enough (5 pixels) that the resolution, not the
version, sets the count.
(The extrapolation above 10000 cd/m^2 that 0.6.0 adds isn't reached: no case
has backgrounds that bright.)

Usage:
    python tests/compare_csf.py build-win/Release/dump_pyramid.exe
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from pycvvdp import lpyr_dec as lpyr_module
from pycvvdp.csf import castleCSF
from pycvvdp.lpyr_dec import lpyr_dec

from compare_pyramid import fixed_gausspyr_reduce, official_pyramid

REPO = Path(__file__).resolve().parent.parent
TEST_MEDIA = REPO / "test_media"
CHANNELS = ["sus A", "sus RG", "sus YV", "trans A"]

# (test video, reference video, version, display, number of frames); the
# videos are in test_media/.
CASES = [
    # 720p, 9 bands (0.5.6).
    ("chroma_upsampling/test.mp4", "chroma_upsampling/ref.mp4", "0.5.6", "standard_4k", 3),
    # A low-ppd display, 7 bands: different band frequencies.
    ("chroma_upsampling/test.mp4", "chroma_upsampling/ref.mp4", "0.5.6", "standard_hmd", 3),
    # 0.6.0: own-background adaptation. A 5-pixel side: few bands, set by the
    # resolution.
    ("edge_cases/thin_video/test.mkv", "edge_cases/thin_video/ref.mkv", "0.6.0", "standard_4k", 12),
    ("edge_cases/tall_video/test.mkv", "edge_cases/tall_video/ref.mkv", "0.6.0", "standard_4k", 12),
    # An HDR (PQ) display: much brighter backgrounds, both versions.
    ("edge_cases/thin_video/test.mkv", "edge_cases/thin_video/ref.mkv", "0.6.0", "standard_hdr_pq", 12),
    ("edge_cases/thin_video/test.mkv", "edge_cases/thin_video/ref.mkv", "0.5.6", "standard_hdr_pq", 12),
]


def interp1d_equally_spaced(v, x_q, start=0.0, end=1.0):
    """pycvvdp/interp.py interp1d_equally_spaced from the dev_0_6_0 branch
    (0.6.0's luminance lookup), copied unchanged."""
    shp = x_q.shape
    x_q = x_q.flatten()
    N = v.shape[-1]
    x_grid = (x_q - start) / (end - start) * (N - 1)
    idx0 = x_grid.floor().long().clamp(0, N - 2)
    idx1 = idx0 + 1
    weight = x_grid - idx0.float()
    y0 = v[idx0]
    y1 = v[idx1]
    return torch.lerp(y0, y1, weight).reshape(shp)


def sensitivity_060(csf, rho, omega, logL_bkg, cc, sigma):
    """castleCSF.sensitivity from the dev_0_6_0 branch: the same as the
    installed (0.5.6) one except for its last step."""
    oo = 0 if omega == 0 else 1
    rho_str = f"o{oo}_c{cc}_rho{rho}"
    csf.sensitivity(rho, omega, logL_bkg[..., :1], cc, sigma)  # fills the rho cache
    logS_r = csf.logS_rho[rho_str]
    return 10 ** interp1d_equally_spaced(logS_r, logL_bkg, start=csf.log_L_bkg[0],
                                         end=csf.log_L_bkg[-1])


def official_csf(levels, ppd, version, params):
    """compute_CSF for every level: per level a (8, h, w) array, S_test for the
    4 channels then S_ref, as dump_pyramid writes them. `levels` are
    official_pyramid()'s, whose channels 8 and 9 are the test and reference
    log10 L_bkg."""
    csf = castleCSF(csf_version="weber_fixed_size", device=torch.device("cpu"))
    height, width = levels[0].shape[-2:]
    rho_band = lpyr_dec(width, height, ppd, torch.device("cpu")).get_freqs()
    rho_band[len(levels) - 1] = 0.1  # baseband
    correction = 10.0 ** (torch.as_tensor(params["sensitivity_correction"]) / 20.0)
    sigma = torch.as_tensor(-1.5)  # csf_sigma: passed but unused by castleCSF
    omega = [0, 5]

    result = []
    for bb, level in enumerate(levels):
        log_test = torch.from_numpy(level[8].copy())
        log_ref = torch.from_numpy(level[9].copy())
        S_test, S_ref = [], []
        for cc in range(4):
            tch = 0 if cc < 3 else 1  # sustained or transient
            cch = cc if cc < 3 else 0  # A, RG, YV
            if params["lum_adapt_reference"]:  # 0.5.6
                s = csf.sensitivity(rho_band[bb], omega[tch], log_ref, cch, sigma) * correction
                S_test.append(s)
                S_ref.append(s)
            else:  # 0.6.0
                both = torch.stack([log_test, log_ref])
                s = sensitivity_060(csf, rho_band[bb], omega[tch], both, cch, sigma) * correction
                S_test.append(s[0])
                S_ref.append(s[1])
        result.append(torch.stack(S_test + S_ref).numpy())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("exe", type=Path, help="path to the dump_pyramid executable")
    parser.add_argument("--work-dir", type=Path, default=REPO / "test_data" / "csf_cases")
    parser.add_argument("--tolerance", type=float, default=1e-4,
                        help="largest allowed error, relative to each channel's largest "
                             "value at that level (default: 1e-4)")
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    exe = str(args.exe.resolve())
    lpyr_module.lpyr_dec.gausspyr_reduce = fixed_gausspyr_reduce  # as compare_pyramid.py
    versions = json.loads((REPO / "data" / "cvvdp_versions.json").read_text())["versions"]
    params_of = {v["version"]: v for v in versions}

    failures = 0
    for test_name, ref_name, version, display, frame_count in CASES:
        name = f"{Path(test_name).parent.name}, {display}, {version}, frame {frame_count - 1}"
        test_path, ref_path = TEST_MEDIA / test_name, TEST_MEDIA / ref_name
        raw = args.work_dir / "csf.raw"
        result = subprocess.run([exe, "6", str(test_path), str(ref_path), version, display,
                                 str(frame_count), str(raw)], capture_output=True, text=True)
        if result.returncode != 0:
            failures += 1
            message = (result.stderr + result.stdout).strip()
            print(f"{name}: FAIL (exit {result.returncode}): {message}\n")
            continue
        band_count = int(result.stdout.split()[4])

        official_count, ppd, levels = official_pyramid(test_path, ref_path, version, display,
                                                       frame_count)
        print(f"{name}: {band_count} bands (official {official_count})")
        if band_count != official_count:
            failures += 1
            print("  FAIL: band count differs\n")
            continue
        expected = official_csf(levels, ppd, version, params_of[version])

        data = np.fromfile(raw, dtype=np.float32)
        offset = 0
        ok = True
        print(f"  {'level':<6} {'size':<10} max rel. error of S ({', '.join(CHANNELS)}) "
              f"[test/ref combined]   S range")
        for b, official in enumerate(expected):
            h, w = official.shape[-2:]
            halide = data[offset:offset + 8 * h * w].reshape(8, h, w)
            offset += 8 * h * w
            diff = np.abs(halide - official).reshape(8, -1).max(axis=1)
            scale = np.abs(official).reshape(8, -1).max(axis=1)
            errors = diff / scale
            per_channel = np.maximum(errors[0:4], errors[4:8])
            level_ok = bool((errors <= args.tolerance).all())
            ok = ok and level_ok
            kind = "baseband" if b == len(expected) - 1 else ""
            print(f"  {b:<6} {f'{w}x{h}':<10} {', '.join(f'{e:.1e}' for e in per_channel)}"
                  f"   {official.min():.3g}-{official.max():.3g}"
                  f"   {'ok' if level_ok else 'FAIL'} {kind}")
        if offset != data.size:
            ok = False
            print(f"  FAIL: dump has {data.size} values, expected {offset}")
        failures += not ok
        print()

    print(f"{len(CASES) - failures}/{len(CASES)} cases passed (tolerance {args.tolerance:g})")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
