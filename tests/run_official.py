"""Run one case with an official ColorVideoVDP version and print the result as
JSON (one line): {"version", "jod", "frame_q", "seconds"}.

compare_jod.py runs this in its own process for each case, with
PYTHONPATH set to the version's folder in build/official/ (see
install_official.py), so that version's pycvvdp is the one imported. Not
meant to be run by hand, but it can be:

    set PYTHONPATH=build\\official\\0.6.0
    .venv\\Scripts\\python tests/run_official.py --test T --ref R --display standard_4k

--fix-pyramid patches gausspyr_reduce's right-edge bug, in memory only (see
compare_pyramid.py): the 0.5.7 release on PyPI has the bug; the official
main branch (build/official/0.5.7) and the 0.6.0 branch have it fixed.
"""

import argparse
import json
import sys
import time


def make_fixed_gausspyr_reduce(torch):
    """compare_pyramid.fixed_gausspyr_reduce: the official gausspyr_reduce with
    its right-edge check fixed (the horizontal pass tests the number of
    columns, x.shape[-1], where 0.5.7 tests x.shape[-2])."""
    F = torch.nn.functional

    def fixed_gausspyr_reduce(self, x, kernel_a=0.4):
        K_vert, K_horiz = self.get_kernels(x, kernel_a)
        H, W = x.shape[-2], x.shape[-1]
        y_a = F.conv2d(x.view(-1, 1, H, W), K_vert, stride=(2, 1), padding=(2, 0)).view(
            x.shape[0:-2] + (-1, W))
        y_a[..., 0, :] += x[..., 0, :] * K_vert[..., 1, 0] + x[..., 1, :] * K_vert[..., 0, 0]
        if (x.shape[-2] % 2) == 1:
            y_a[..., -1, :] += x[..., -1, :] * K_vert[..., 3, 0] + x[..., -2, :] * K_vert[..., 4, 0]
        else:
            y_a[..., -1, :] += x[..., -1, :] * K_vert[..., 4, 0]
        H = y_a.shape[-2]
        y = F.conv2d(y_a.view(-1, 1, H, W), K_horiz, stride=(1, 2), padding=(0, 2)).view(
            x.shape[0:-2] + (H, -1))
        y[..., :, 0] += y_a[..., :, 0] * K_horiz[..., 0, 1] + y_a[..., :, 1] * K_horiz[..., 0, 0]
        if (x.shape[-1] % 2) == 1:  # the fix: 0.5.7 tests x.shape[-2]
            y[..., :, -1] += y_a[..., :, -1] * K_horiz[..., 0, 3] + y_a[..., :, -2] * K_horiz[..., 0, 4]
        else:
            y[..., :, -1] += y_a[..., :, -1] * K_horiz[..., 0, 4]
        return y

    return fixed_gausspyr_reduce


def frame_q(metric, Q_per_ch, torch):
    """The official do_pooling_and_jods without the pooling over frames (and
    without image_int): Q per frame from Q_per_ch[batch, channel, frame, band]."""
    Q_per_ch = torch.as_tensor(Q_per_ch, device=metric.device)
    no_channels, no_bands = Q_per_ch.shape[1], Q_per_ch.shape[3]
    per_ch_w = metric.get_ch_weights(no_channels)
    per_sband_w = torch.ones((1, no_channels, 1, no_bands), dtype=torch.float32,
                             device=metric.device)
    per_sband_w[:, :, 0, -1] = metric.baseband_weight[0:no_channels]
    Q_sc = metric.lp_norm(Q_per_ch * per_ch_w * per_sband_w, metric.beta_sch, dim=3,
                          normalize=False)
    Q_tc = metric.lp_norm(Q_sc, metric.beta_tch, dim=1, normalize=False)
    return Q_tc.flatten().cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--test", required=True)
    parser.add_argument("--ref", required=True)
    parser.add_argument("--display", required=True)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--fix-pyramid", action="store_true")
    # The official run_cvvdp.py's options (compare_jod.py's command-line
    # tests), applied the way it applies them.
    parser.add_argument("--full-screen-resize", "-f", default=None,
                        choices=["bilinear", "bicubic", "nearest", "area"])
    parser.add_argument("--temp-resample", type=float, nargs="?", const=0, default=-1)
    # first:step:last, first:last or first: (image sequences only).
    parser.add_argument("--frames", type=str, default=None)
    # The official --count-frames: count a video's frames by decoding it,
    # rather than floor(duration * fps) from the file's tags, which drops the
    # last frame of short .mkv files (and leaves a 1-frame one empty).
    parser.add_argument("--count-frames", action="store_true")
    parser.add_argument("--temp-padding", default=None, choices=["replicate", "symmetric"])
    parser.add_argument("--pix-per-deg", type=float, default=None)
    parser.add_argument("--fps", type=float, default=None)
    # The official's --ffmpeg-cc: ffmpeg converts frames to RGB (rgb24/rgb48),
    # the only way the official reads RGB videos.
    parser.add_argument("--ffmpeg-cc", action="store_true")
    args = parser.parse_args()

    import torch
    import pycvvdp
    from pycvvdp import lpyr_dec

    if args.fix_pyramid:
        lpyr_dec.lpyr_dec.gausspyr_reduce = make_fixed_gausspyr_reduce(torch)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"

    # The display's own photometry and geometry (its ppd), and the version's
    # own parameters and temporal padding, unless an option overrides them.
    # --pix-per-deg: as run_cvvdp.py, a 1024x1024 display with that ppd.
    if args.pix_per_deg is None:
        geometry = pycvvdp.vvdp_display_geometry.load(args.display)
    else:
        geometry = pycvvdp.vvdp_display_geometry([1024, 1024], ppd=args.pix_per_deg)
    metric_args = dict(display_name=args.display, display_geometry=geometry,
                       device=torch.device(device_name), quiet=True)
    if args.temp_padding is not None:
        metric_args["temp_padding"] = args.temp_padding
    metric = pycvvdp.cvvdp(**metric_args)
    # As run_cvvdp.py: -2 asks the reader to count the frames (and -n, the
    # frame count, isn't used here, so -1: all frames).
    frames = -2 if args.count_frames else -1
    # As run_cvvdp.py: --frames is a Matlab-style range, given to the image
    # sequence reader (video_source_image_frames) only.
    frame_range = None
    if args.frames is not None:
        ss = args.frames.split(':')
        sn = [0, 1, 10000] if len(ss) == 3 else [0, 10000]
        for kk in range(len(ss)):
            if ss[kk].isnumeric():
                sn[kk] = int(ss[kk])
        if len(ss) == 3:
            frame_range = range(sn[0], sn[2] + 1, sn[1])
        else:
            frame_range = range(sn[0], sn[1] + 1)
    if args.temp_resample >= 0:
        if args.temp_resample > 0:
            pycvvdp.video_source_temp_resample_file.max_fps = args.temp_resample
        source = pycvvdp.video_source_temp_resample_file(
            args.test, args.ref, display_photometry=args.display,
            full_screen_resize=args.full_screen_resize, resize_resolution=geometry.resolution,
            frames=frames)
    else:
        source = pycvvdp.video_source_file(
            args.test, args.ref, display_photometry=args.display,
            full_screen_resize=args.full_screen_resize, resize_resolution=geometry.resolution,
            frames=frames, fps=args.fps, frame_range=frame_range, ffmpeg_cc=args.ffmpeg_cc)
    start = time.perf_counter()
    with torch.no_grad():
        jod, stats = metric.predict_video_source(source)
        jod = float(jod)
    seconds = time.perf_counter() - start
    q = frame_q(metric, stats["Q_per_ch"], torch)
    print(json.dumps({"version": metric.version, "jod": jod,
                      "frame_q": [float(v) for v in q], "seconds": seconds,
                      "pycvvdp": pycvvdp.__file__}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
