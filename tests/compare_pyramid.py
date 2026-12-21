"""Check stage 5 (spatial decomposition: Laplacian pyramid, weber_g1 contrast)
against the official PyTorch ColorVideoVDP.

For each case, this runs tests/dump_pyramid, which feeds a pair of videos
through stages 1-5 frame by frame exactly as main does and saves the last
frame's pyramid. It then runs the official code on the same frames:
    cvvdp.read_block_of_frames            (stages 1-4, as compare_temporal.py)
    weber_contrast_pyr(..., "weber_g1").decompose and get_band   (stage 5)
and compares the band count and every level's contrast and log10 L_bkg.

The official gausspyr_reduce has a bug at the right edge: it checks the
number of rows where it means columns, so the last column of a level is
wrong when the two differ in parity (e.g. 80x45 -> 40x23 at 720p). We use
the correct mirrored edge instead, so the official function is patched here
to do the same (only that one check changes).

Usage:
    python tests/compare_pyramid.py build-win/Release/dump_pyramid.exe
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import pycvvdp
from pycvvdp import lpyr_dec as lpyr_module
from pycvvdp.cvvdp_metric import cvvdp_frame_buffers
from pycvvdp.lpyr_dec import weber_contrast_pyr
from pycvvdp.video_source import video_source_array

from compare_temporal import PADDING, decode_rgb

REPO = Path(__file__).resolve().parent.parent
TEST_MEDIA = REPO / "test_media"
CHANNELS = ["sus A", "sus RG", "sus YV", "trans A"]

# (test video, reference video, version, display, number of frames); the
# videos are in test_media/. All 0.5.6: the installed pycvvdp is 0.5.7, whose
# pyramid and band count are 0.5.6's. (0.6.0's pyramid is the same, but it
# uses fewer bands.)
CASES = [
    # 720p: 9 bands, levels down to 5x3; 80x45 -> 40x23 hits the official edge bug.
    ("chroma_upsampling/test.mp4", "chroma_upsampling/ref.mp4", "0.5.6", "standard_4k", 3),
    # A low-ppd display: 7 bands, so the baseband is a bigger level (20x12).
    ("chroma_upsampling/test.mp4", "chroma_upsampling/ref.mp4", "0.5.6", "standard_hmd", 3),
    # Portrait 720x1280: the levels turn odd (45x80 -> 23x40), so mixed
    # odd/even level sizes.
    ("sdr_720x1280_30fps/test.mkv", "sdr_720x1280_30fps/ref.mkv", "0.5.6", "standard_4k", 12),
    # A 5-pixel side: few bands, limited by the resolution, in each direction.
    ("edge_cases/thin_video/test.mkv", "edge_cases/thin_video/ref.mkv", "0.5.6", "standard_4k", 12),
    ("edge_cases/tall_video/test.mkv", "edge_cases/tall_video/ref.mkv", "0.5.6", "standard_4k", 12),
]


def fixed_gausspyr_reduce(self, x, kernel_a=0.4):
    """The official lpyr_dec.gausspyr_reduce with its right-edge check fixed:
    the horizontal pass tests the number of columns, x.shape[-1], where the
    official tests x.shape[-2]. Everything else is copied unchanged."""
    K_vert, K_horiz = self.get_kernels(x, kernel_a)

    H, W = x.shape[-2], x.shape[-1]
    y_a = F.conv2d(x.view(-1, 1, H, W), K_vert, stride=(2, 1), padding=(2, 0)).view(
        x.shape[0:-2] + (-1, W))

    y_a[..., 0, :] += x[..., 0, :] * K_vert[..., 1, 0] + x[..., 1, :] * K_vert[..., 0, 0]
    if (x.shape[-2] % 2) == 1:  # odd number of rows
        y_a[..., -1, :] += x[..., -1, :] * K_vert[..., 3, 0] + x[..., -2, :] * K_vert[..., 4, 0]
    else:
        y_a[..., -1, :] += x[..., -1, :] * K_vert[..., 4, 0]

    H = y_a.shape[-2]
    y = F.conv2d(y_a.view(-1, 1, H, W), K_horiz, stride=(1, 2), padding=(0, 2)).view(
        x.shape[0:-2] + (H, -1))

    y[..., :, 0] += y_a[..., :, 0] * K_horiz[..., 0, 1] + y_a[..., :, 1] * K_horiz[..., 0, 0]
    if (x.shape[-1] % 2) == 1:  # odd number of columns (the fix: official has shape[-2])
        y[..., :, -1] += y_a[..., :, -1] * K_horiz[..., 0, 3] + y_a[..., :, -2] * K_horiz[..., 0, 4]
    else:
        y[..., :, -1] += y_a[..., :, -1] * K_horiz[..., 0, 4]

    return y


def official_pyramid(test_path, ref_path, version, display, frame_count):
    """Stages 1-5 with the official code, for the last of frame_count frames.
    Returns the band count, the ppd, and per level a (10, h, w) array with
    the same channels as dump_pyramid."""
    test, fps = decode_rgb(test_path, frame_count)
    ref, _ = decode_rgb(ref_path, frame_count)

    metric = pycvvdp.cvvdp(display_name=display, device=torch.device("cpu"), quiet=True,
                           temp_padding=PADDING[version])
    metric.F, _ = metric.get_temporal_filters(fps)
    metric.filter_len = metric.F[0].numel()
    source = video_source_array(test, ref, fps, dim_order="FHWC", display_photometry=display)
    buffers = cvvdp_frame_buffers()
    for ff in range(frame_count):
        # (1, 8, 1, H, W), channels interleaved test, ref, test, ref, ...
        R = metric.read_block_of_frames(source, 4, buffers, 1, "DKLd65", ff, 1)

    _, _, _, height, width = R.shape
    pyramid = weber_contrast_pyr(width, height, metric.pix_per_deg, torch.device("cpu"),
                                 contrast="weber_g1")
    bands, log_bkg = pyramid.decompose(R)
    levels = []
    for b in range(len(bands)):
        contrast = pyramid.get_band(bands, b)[0, :, 0]       # (8, h, w), interleaved
        h, w = contrast.shape[-2:]
        bkg = log_bkg[b][0, :, 0].expand(2, h, w)            # (2, h, w) [test, ref]
        level = torch.cat([contrast[0::2], contrast[1::2], bkg], 0)
        levels.append(level.numpy())
    return pyramid.get_band_count(), metric.pix_per_deg, levels


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("exe", type=Path, help="path to the dump_pyramid executable")
    parser.add_argument("--work-dir", type=Path, default=REPO / "test_data" / "pyramid_cases")
    parser.add_argument("--tolerance", type=float, default=1e-4,
                        help="largest allowed error, relative to each channel's largest "
                             "value at that level (default: 1e-4)")
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    exe = str(args.exe.resolve())
    lpyr_module.lpyr_dec.gausspyr_reduce = fixed_gausspyr_reduce

    failures = 0
    for test_name, ref_name, version, display, frame_count in CASES:
        name = f"{Path(test_name).parent.name}, {display}, {version}, frame {frame_count - 1}"
        test_path, ref_path = TEST_MEDIA / test_name, TEST_MEDIA / ref_name
        raw = args.work_dir / "pyramid.raw"
        result = subprocess.run([exe, "5", str(test_path), str(ref_path), version, display,
                                 str(frame_count), str(raw)], capture_output=True, text=True)
        if result.returncode != 0:
            failures += 1
            message = (result.stderr + result.stdout).strip()
            print(f"{name}: FAIL (exit {result.returncode}): {message}\n")
            continue
        fields = result.stdout.split()
        width, height, band_count = int(fields[0]), int(fields[1]), int(fields[4])

        official_count, ppd, expected = official_pyramid(test_path, ref_path, version, display,
                                                         frame_count)
        print(f"{name}: {band_count} bands (official {official_count}), ppd {ppd:.4g}")
        if band_count != official_count:
            failures += 1
            print("  FAIL: band count differs\n")
            continue

        # Halide writes each level as (x, y, channel): as an array that's
        # (channel, h, w), the same layout as `expected`.
        data = np.fromfile(raw, dtype=np.float32)
        offset = 0
        ok = True
        print(f"  {'level':<6} {'size':<10} max rel. error: contrast "
              f"({', '.join(CHANNELS)}), log L_bkg   [test/ref combined]")
        for b, official in enumerate(expected):
            h, w = official.shape[-2:]
            halide = data[offset:offset + 10 * h * w].reshape(10, h, w)
            offset += 10 * h * w
            # Error relative to each channel's largest magnitude at this level,
            # the larger of test and reference.
            diff = np.abs(halide - official).reshape(10, -1).max(axis=1)
            scale = np.abs(official).reshape(10, -1).max(axis=1)
            errors = diff / np.maximum(scale, 1e-30)
            per_channel = np.maximum(errors[0:4], errors[4:8])
            log_bkg = max(errors[8], errors[9])
            level_ok = bool((errors <= args.tolerance).all())
            ok = ok and level_ok
            kind = "baseband" if b == len(expected) - 1 else ""
            print(f"  {b:<6} {f'{w}x{h}':<10} "
                  f"{', '.join(f'{e:.1e}' for e in per_channel)}, {log_bkg:.1e}"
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
