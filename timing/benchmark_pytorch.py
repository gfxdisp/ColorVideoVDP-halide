"""Time the official PyTorch ColorVideoVDP on a pair of videos, to compare
with cvvdp-halide.

Decodes both videos with PyAV first (as the other tests do; the official
command line needs an ffmpeg executable) and keeps the frames as YUV, as
decoded. Then it times the official metric's predict_video_source on them,
with each frame converted to RGB on the device with the official reader's own
YUV -> RGB conversion (video_reader_yuv_pytorch.unpack) when the metric asks
for it, as the official video_source_file does. So the timed part starts from
YUV frames, as cvvdp-halide's does (its stage 1 is that conversion), and RAM
stays low: a 4K 4:2:0 frame is 12 MB as YUV, 100 MB as float RGB (keeping 50
4K frames of both videos as float RGB ran a 16 GB PC out of memory). A short
warm-up run comes first, so one-off start-up costs (CUDA initialisation,
loading kernels) aren't counted.

Prints the decode time, the metric time, ms per frame, and the JOD. The
metric uses the imported pycvvdp's own parameters (the venv's 0.5.7, or the
version on PYTHONPATH); parameter values don't change the amount of work.

Usage:
    python timing/benchmark_pytorch.py <test video> <ref video> [--device cuda|mps|cpu]
                                      [--display standard_4k] [--frames N] [--runs N] [--json]
"""

import argparse
import inspect
import json
import sys
import time
from pathlib import Path

import av
import torch

import pycvvdp
from pycvvdp.video_source import video_source_dm

# official_yuv is in tests/compare_colour.py (the colour test's way of
# reading the official's frames).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from compare_colour import official_yuv  # noqa: E402


def decode_yuv(path, frame_count):
    """The first frame_count frames as the official reader receives them
    (flat YUV NumPy arrays, see official_yuv), the official reader object that
    converts them, and the frame rate."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.base_rate)  # FFmpeg's r_frame_rate, as the official uses
        colorspace = stream.codec_context.colorspace
        frames, reader = [], None
        for frame in container.decode(video=0):
            flat, reader = official_yuv(frame, colorspace)
            frames.append(flat)
            if len(frames) == frame_count:
                break
    return frames, reader, fps


class YuvSource(video_source_dm):
    """A video source for the official metric holding YUV frames, converted to
    display-encoded RGB on the device (by the official reader's unpack), then
    through the display model, when the metric asks for a frame: what the
    official video_source_file does after ffmpeg has decoded a frame."""

    def __init__(self, test, ref, reader, fps, display):
        super().__init__(display_photometry=display)
        self.test, self.ref, self.reader, self.fps = test, ref, reader, fps
        # 0.6.0 passes is_test to apply_dm_and_color_transform; 0.5.7 doesn't.
        self.pass_is_test = "is_test" in inspect.signature(self.apply_dm_and_color_transform).parameters

    def get_frames_per_second(self):
        return self.fps

    def get_video_size(self):
        return (self.reader.height, self.reader.width, len(self.test))

    def get_batch_size(self):
        return 1

    def get_test_frame(self, frame_no, device, colorspace):
        return self._get_frame(self.test[frame_no], device, colorspace, True)

    def get_reference_frame(self, frame_no, device, colorspace):
        return self._get_frame(self.ref[frame_no], device, colorspace, False)

    def _get_frame(self, flat, device, colorspace, is_test):
        rgb = self.reader.unpack(flat, device)                  # H x W x 3
        frame = rgb.permute(2, 0, 1)[None, :, None, :, :]       # batch, colour, frame, H, W
        if self.pass_is_test:
            return self.apply_dm_and_color_transform(frame, colorspace, is_test)
        return self.apply_dm_and_color_transform(frame, colorspace)


def synchronize(device):
    """Waits until the GPU (CUDA, or the Mac's through MPS) has finished all
    its work, so the timer covers the work, not just queuing it. Nothing to
    wait for on the CPU."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def run(metric, test, ref, reader, fps, display, device):
    source = YuvSource(test, ref, reader, fps, display)
    synchronize(device)
    start = time.perf_counter()
    with torch.no_grad():
        jod, _ = metric.predict_video_source(source)
    synchronize(device)
    return float(jod), time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("test", type=Path)
    parser.add_argument("ref", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--display", default="standard_4k")
    parser.add_argument("--frames", type=int, default=1 << 30,
                        help="use only the first N frames (default: all)")
    parser.add_argument("--runs", type=int, default=1,
                        help="time the metric this many times (the videos are decoded once)")
    parser.add_argument("--json", action="store_true",
                        help="also print the results as one JSON line (for run_benchmarks.py)")
    args = parser.parse_args()
    device = torch.device(args.device)

    start = time.perf_counter()
    test, reader, fps = decode_yuv(args.test, args.frames)
    ref, _, _ = decode_yuv(args.ref, args.frames)
    decode_s = time.perf_counter() - start
    frames = min(len(test), len(ref))
    test, ref = test[:frames], ref[:frames]
    print(f"{args.test.name}: {reader.width}x{reader.height}, {frames} frames, {fps:g} fps; "
          f"device {device}"
          + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""))
    print(f"Decode (PyAV, not timed below): {decode_s * 1000:.0f} ms")

    metric = pycvvdp.cvvdp(display_name=args.display, device=device, quiet=True)
    # Warm-up on the first few frames (one-off start-up costs).
    warm = min(frames, 3)
    run(metric, test[:warm], ref[:warm], reader, fps, args.display, device)

    times = []
    for _ in range(args.runs):
        jod, seconds = run(metric, test, ref, reader, fps, args.display, device)
        times.append(seconds)
        print(f"Metric: {seconds * 1000:.1f} ms ({seconds * 1000 / frames:.1f} ms/frame)")
    print(f"JOD: {jod:.6f}")
    if args.json:
        device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
        print(json.dumps({"seconds": times, "jod": jod, "frames": frames, "device": device_name,
                          "pycvvdp": pycvvdp.__file__}))


if __name__ == "__main__":
    main()
