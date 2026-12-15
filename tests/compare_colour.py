"""Check stages 1-3 (input -> RGB -> display model -> A, RG, YV) against the
official PyTorch ColorVideoVDP.

For each test clip and display model, this runs tests/dump_colour (the Halide
pipeline cvvdp_pad on the clip's first frame) and the official functions on
the same decoded frame:
    pycvvdp video_reader_yuv_pytorch.unpack      (YUV -> RGB)
    vvdp_display_photometry.source_2_target_colorspace(..., "DKLd65")
and compares the results.

The clips: test_media/chroma_upsampling/ref.mp4 (8-bit 4:2:0 BT.709 H.264),
and small lossless (FFV1) clips made from its first frame covering 4:2:2,
4:4:4, 10/12-bit and BT.2020.

Usage:
    python tests/compare_colour.py build-win/Release/dump_colour.exe
"""

import argparse
import subprocess
import sys
from pathlib import Path

import av
import numpy as np
import torch

import pycvvdp
from pycvvdp.video_source_file import video_reader_yuv_pytorch

REPO = Path(__file__).resolve().parent.parent

# Displays covering each EOTF used by the official display models, with the
# largest allowed error relative to each channel's largest value. Halide and
# PyTorch both compute in float32 and agree to ~1e-6 (~1e-4 for PQ, whose
# pow(V, 1/78.84) then pow(..., 6.28) magnifies float32 rounding), but the
# colour pipelines store their output as float16 (the ring buffers' type),
# which rounds each value by up to 4.9e-4 of itself. So the limit is just
# above that rounding, for every display.
DISPLAYS = {
    "standard_4k": 1e-3,          # sRGB
    "standard_hdr_pq": 1e-3,      # PQ
    "standard_hdr_hlg": 1e-3,     # HLG
    "standard_hdr_linear": 1e-3,  # linear
}

# Generated clips: name -> (pixel format, tag as BT.2020?).
CLIPS = {
    "yuv422p": ("yuv422p", False),
    "yuv444p": ("yuv444p", False),
    "yuv420p10": ("yuv420p10le", False),
    "yuv444p12": ("yuv444p12le", False),
    "yuv420p10_bt2020": ("yuv420p10le", True),
}

AVCOL_SPC_BT2020_NCL = 9


def make_clips(source, work_dir):
    """Writes one-frame FFV1 clips of the source video's first frame."""
    with av.open(str(source)) as container:
        frame = next(container.decode(video=0))
    paths = [source]
    for name, (pix_fmt, bt2020) in CLIPS.items():
        path = work_dir / f"{name}.mkv"
        with av.open(str(path), "w") as out:
            stream = out.add_stream("ffv1", rate=25)
            stream.width, stream.height, stream.pix_fmt = frame.width, frame.height, pix_fmt
            if bt2020:
                stream.codec_context.colorspace = AVCOL_SPC_BT2020_NCL
            converted = frame.reformat(format=pix_fmt)
            converted.pts = None
            for packet in stream.encode(converted):
                out.mux(packet)
            for packet in stream.encode():
                out.mux(packet)
        paths.append(path)
    return paths


def official_rgb(frame, colorspace):
    """Converts one PyAV-decoded YUV frame to display-encoded RGB with the
    official code (video_reader_yuv_pytorch.unpack). `colorspace` is the
    stream's colour space (codec_context.colorspace). Returns the H x W x 3
    float32 tensor and the official reader object (for its settings)."""
    flat, reader = official_yuv(frame, colorspace)
    return reader.unpack(flat, torch.device("cpu")), reader


def official_yuv(frame, colorspace):
    """One PyAV-decoded YUV frame as the official reader receives it from
    ffmpeg: its planes concatenated (a flat NumPy array), and an official
    video_reader_yuv_pytorch set up for it, whose unpack(flat, device) gives
    the display-encoded RGB (H x W x 3 float32) on that device."""
    pix_fmt = frame.format.name                      # e.g. yuv420p10le
    bit_depth = 8 if "p1" not in pix_fmt else int(pix_fmt.split("p")[-1][:2])
    dtype = np.uint8 if bit_depth == 8 else np.uint16

    # The planes, without FFmpeg's row padding, concatenated as the official
    # reader receives them from ffmpeg (Y, then U, then V).
    planes = []
    for plane in frame.planes:
        row_samples = plane.line_size // np.dtype(dtype).itemsize
        data = np.frombuffer(bytes(plane), dtype=dtype).reshape(plane.height, row_samples)
        planes.append(data[:, : plane.width].ravel())
    flat = np.concatenate(planes)

    # An official reader object, set up by hand instead of by its __init__
    # (which would start an ffmpeg process).
    reader = object.__new__(video_reader_yuv_pytorch)
    reader.width, reader.height = frame.width, frame.height
    reader.bit_depth = bit_depth
    reader.dtype = dtype
    reader.chroma_ss = pix_fmt[3:6]
    reader.color_space = "bt2020nc" if colorspace == AVCOL_SPC_BT2020_NCL else "bt709"
    reader.y_pixels = frame.width * frame.height
    reader.y_shape = (frame.height, frame.width)
    uv_w, uv_h = frame.planes[1].width, frame.planes[1].height
    reader.uv_pixels = uv_w * uv_h
    reader.uv_shape = (uv_h, uv_w)
    return flat, reader


def official_dkl(path, display):
    """Decodes the first frame with PyAV and runs the official conversion."""
    with av.open(str(path)) as container:
        colorspace = container.streams.video[0].codec_context.colorspace
        frame = next(container.decode(video=0))

    rgb, reader = official_rgb(frame, colorspace)        # H x W x 3, display-encoded
    rgb = rgb.permute(2, 0, 1)[None, :, None, :, :]      # B C F H W
    dm = pycvvdp.vvdp_display_photometry.load(display, [])
    dkl = dm.source_2_target_colorspace(rgb, "DKLd65")   # 1 x 3 x 1 x H x W
    expected_read = (f"{frame.width} {frame.height} {reader.bit_depth} "
                     f"{0 if reader.chroma_ss == '444' else 1}{1 if reader.chroma_ss == '420' else 0} "
                     f"{reader.color_space.replace('nc', '')}")
    return dkl[0, :, 0].numpy(), expected_read


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("exe", type=Path, help="path to the dump_colour executable")
    parser.add_argument("--work-dir", type=Path, default=REPO / "test_data" / "colour_cases")
    args = parser.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    clips = make_clips(REPO / "test_media" / "chroma_upsampling" / "ref.mp4", args.work_dir)

    print(f"{'clip':<24} {'display':<20} {'max rel. error (A, RG, YV)':<32} "
          f"{'allowed':<9} result")
    failures = 0
    for clip in clips:
        for display, tolerance in DISPLAYS.items():
            raw = args.work_dir / "dkl.raw"
            result = subprocess.run([str(args.exe), str(clip), display, str(raw)],
                                    capture_output=True, text=True)
            if result.returncode != 0:
                failures += 1
                print(f"{clip.stem:<24} {display:<20} FAIL: {result.stderr.strip()}")
                continue
            expected, expected_read = official_dkl(clip, display)
            halide = np.fromfile(raw, dtype=np.float32).reshape(expected.shape)

            # Error relative to each channel's largest magnitude: the channels
            # have very different scales (A is in cd/m^2, RG and YV are much
            # smaller), so one absolute tolerance wouldn't fit all three.
            scale = np.abs(expected).reshape(3, -1).max(axis=1)
            errors = np.abs(halide - expected).reshape(3, -1).max(axis=1) / scale
            ok = bool((errors <= tolerance).all())
            read_ok = result.stdout.strip() == expected_read
            note = "" if read_ok else (f" (read as '{result.stdout.strip()}', "
                                       f"expected '{expected_read}')")
            ok = ok and read_ok
            failures += not ok
            errors_text = ", ".join(f"{e:.1e}" for e in errors)
            print(f"{clip.stem:<24} {display:<20} {errors_text:<32} {tolerance:<9.0e} "
                  f"{'ok' if ok else 'FAIL'}{note}")

    total = len(clips) * len(DISPLAYS)
    print(f"\n{total - failures}/{total} cases passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
