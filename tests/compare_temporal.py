"""Check stage 4 (temporal filtering) against the official PyTorch ColorVideoVDP.

For each case, this runs tests/dump_temporal, which feeds a pair of videos
through stages 1-4 frame by frame exactly as main does (look-ahead, padding,
ring buffers, temporal filters) and saves the 4 temporal channels of every
frame. It then runs the official code on the same frames:
    video_reader_yuv_pytorch.unpack (YUV -> RGB, as in compare_colour.py)
    cvvdp.read_block_of_frames      (display model, colour, temporal filters)
with the official temp_padding set to match the version (0.5.6: replicate,
0.6.0: symmetric), and compares every frame and channel.

Usage:
    python tests/compare_temporal.py build-win/Release/dump_temporal.exe
"""

import argparse
import subprocess
import sys
from pathlib import Path

import av
import numpy as np
import torch

import pycvvdp
from pycvvdp.cvvdp_metric import cvvdp_frame_buffers
from pycvvdp.video_source import video_source_array

from compare_colour import official_rgb

REPO = Path(__file__).resolve().parent.parent
TEST_MEDIA = REPO / "test_media"
DISPLAY = "standard_4k"  # the display model is checked by compare_colour.py
PADDING = {"0.5.6": "replicate", "0.6.0": "symmetric"}
CHANNELS = ["sustained A", "sustained RG", "sustained YV", "transient A"]

# (test video, reference video, version, number of frames); the videos are in
# test_media/. The 4-frame cases are shorter than the filter (9 frames at 25
# fps), so symmetric padding has to bounce back and forth through the video.
CASES = [
    ("chroma_upsampling/test.mp4", "chroma_upsampling/ref.mp4", "0.6.0", 15),
    ("chroma_upsampling/test.mp4", "chroma_upsampling/ref.mp4", "0.5.6", 15),
    ("chroma_upsampling/test.mp4", "chroma_upsampling/ref.mp4", "0.6.0", 4),
    ("chroma_upsampling/test.mp4", "chroma_upsampling/ref.mp4", "0.5.6", 4),
]


def decode_rgb(path, frame_count):
    """The first frame_count frames as official display-encoded RGB,
    (frames, H, W, 3) float32, plus the frame rate (r_frame_rate)."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.base_rate)  # FFmpeg's r_frame_rate, as the official uses
        colorspace = stream.codec_context.colorspace
        frames = []
        for frame in container.decode(video=0):
            frames.append(official_rgb(frame, colorspace)[0])
            if len(frames) == frame_count:
                break
    return torch.stack(frames), fps


def official_temporal(test_path, ref_path, version, frame_count):
    """Stage 4 with the official code: (frames, 4 channels, 2 [test, ref], H, W),
    plus the official filter length."""
    test, fps = decode_rgb(test_path, frame_count)
    ref, _ = decode_rgb(ref_path, frame_count)

    metric = pycvvdp.cvvdp(display_name=DISPLAY, device=torch.device("cpu"), quiet=True,
                           temp_padding=PADDING[version])
    # What predict_video_source sets up before reading frames.
    metric.F, _ = metric.get_temporal_filters(fps)
    metric.filter_len = metric.F[0].numel()
    source = video_source_array(test, ref, fps, dim_order="FHWC", display_photometry=DISPLAY)

    buffers = cvvdp_frame_buffers()
    results = []
    for ff in range(frame_count):
        # One frame at a time: block_N_frames = cur_block_N_frames = 1.
        R = metric.read_block_of_frames(source, 4, buffers, 1, "DKLd65", ff, 1)
        # R is (1, 8, 1, H, W) with channels interleaved test, ref, test, ref...
        _, _, _, height, width = R.shape
        results.append(R[0, :, 0].reshape(4, 2, height, width).numpy())
    return np.stack(results), metric.filter_len


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("exe", type=Path, help="path to the dump_temporal executable")
    parser.add_argument("--work-dir", type=Path, default=REPO / "test_data" / "temporal_cases")
    parser.add_argument("--tolerance", type=float, default=1e-5,
                        help="largest allowed error, relative to each channel's largest "
                             "value (default: 1e-5)")
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    exe = str(args.exe.resolve())

    print(f"{'case':<40} max rel. error per channel (sustained A, RG, YV, transient A)")
    failures = 0
    for test_name, ref_name, version, frame_count in CASES:
        name = f"{Path(test_name).parent.name} {version} ({PADDING[version]}), {frame_count} frames"
        test_path, ref_path = TEST_MEDIA / test_name, TEST_MEDIA / ref_name
        raw = args.work_dir / "temporal.raw"
        result = subprocess.run([exe, str(test_path), str(ref_path), version, DISPLAY,
                                 str(frame_count), str(raw)], capture_output=True, text=True)
        if result.returncode != 0:
            failures += 1
            # Halide prints its own errors to stdout, so show both.
            message = (result.stderr + result.stdout).strip()
            print(f"{name:<40} FAIL (exit {result.returncode}): {message}")
            continue
        width, height, fl, frames = map(int, result.stdout.split())

        expected, official_fl = official_temporal(test_path, ref_path, version, frame_count)
        # Halide writes (x, y, channel, which) per frame: as an array that's
        # (frames, which, channel, H, W); reorder to match (frames, channel, which, H, W).
        halide = np.fromfile(raw, dtype=np.float32).reshape(frames, 2, 4, height, width)
        halide = halide.transpose(0, 2, 1, 3, 4)

        if fl != official_fl or halide.shape != expected.shape:
            failures += 1
            print(f"{name:<40} FAIL: filter length {fl} vs official {official_fl}, "
                  f"shape {halide.shape} vs {expected.shape}")
            continue

        # Error relative to each channel's largest magnitude (over all frames,
        # test and reference): the channels have very different scales.
        diff = np.abs(halide - expected).max(axis=(0, 2, 3, 4))
        scale = np.abs(expected).max(axis=(0, 2, 3, 4))
        errors = diff / scale
        ok = bool((errors <= args.tolerance).all())
        failures += not ok
        print(f"{name:<40} {', '.join(f'{e:.1e}' for e in errors)}   {'ok' if ok else 'FAIL'}")

    print(f"\n{len(CASES) - failures}/{len(CASES)} cases passed (tolerance {args.tolerance:g})")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
