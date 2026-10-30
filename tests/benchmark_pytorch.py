"""Time the official PyTorch ColorVideoVDP on a pair of videos, to compare
with cvvdp_halide's "Time:" line.

Decodes both videos with PyAV first (as the other tests do; the official
command line needs an ffmpeg executable), then times the official metric's
predict_video_source on them. A short warm-up run comes first, so one-off
start-up costs (CUDA initialisation, loading kernels) aren't counted.

Prints the decode time, the metric time, ms per frame, and the JOD. The
metric uses the installed pycvvdp's own parameters (0.5.7, the same model
as 0.5.6); parameter values don't change the amount of work.

Usage:
    python tests/benchmark_pytorch.py <test video> <ref video> [--device cuda|cpu]
                                      [--display standard_4k] [--frames N]
"""

import argparse
import sys
import time
from pathlib import Path

import torch

import pycvvdp
from pycvvdp.video_source import video_source_array

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_temporal import decode_rgb  # noqa: E402


def run(metric, test, ref, fps, display, device):
    source = video_source_array(test, ref, fps, dim_order="FHWC", display_photometry=display)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        jod, _ = metric.predict_video_source(source)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return float(jod), time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("test", type=Path)
    parser.add_argument("ref", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--display", default="standard_4k")
    parser.add_argument("--frames", type=int, default=1 << 30,
                        help="use only the first N frames (default: all)")
    args = parser.parse_args()
    device = torch.device(args.device)

    start = time.perf_counter()
    test, fps = decode_rgb(args.test, args.frames)
    ref, _ = decode_rgb(args.ref, args.frames)
    decode_s = time.perf_counter() - start
    frames, height, width = test.shape[0], test.shape[1], test.shape[2]
    print(f"{args.test.name}: {width}x{height}, {frames} frames, {fps:g} fps; device {device}"
          + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""))
    print(f"Decode (PyAV, not timed below): {decode_s * 1000:.0f} ms")

    metric = pycvvdp.cvvdp(display_name=args.display, device=device, quiet=True)
    # Warm-up on the first few frames (one-off start-up costs).
    warm = min(frames, 3)
    run(metric, test[:warm], ref[:warm], fps, args.display, device)

    jod, seconds = run(metric, test, ref, fps, args.display, device)
    print(f"Metric: {seconds * 1000:.1f} ms ({seconds * 1000 / frames:.1f} ms/frame)")
    print(f"JOD: {jod:.6f}")


if __name__ == "__main__":
    main()
