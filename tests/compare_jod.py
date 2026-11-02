"""Check whole videos, stages 1-9 and the JOD score, against the official
PyTorch ColorVideoVDP.

For each case, this runs cvvdp_halide on a pair of videos with --frame-q, so
it gets the JOD score and every frame's Q, and compares them with the
official code:

  0.5.6: the whole official metric, cvvdp.predict_video_source, with the
         0.5.6 parameters from data/cvvdp_versions.json put in. The installed
         pycvvdp is 0.5.7, whose code only differs from 0.5.6 in symmetric
         temporal padding, which 0.5.6 doesn't use. Its per-frame Q comes from
         stats["Q_per_ch"] pooled over bands and channels with the official
         functions. Also printed, for information only: the JOD of the
         unpatched official code (see below), to show how much its pyramid
         edge bug changes the score.
  0.6.0: there is no complete official 0.6.0 here, so only the last frame's
         Q is checked: the official stages 1-7 as in compare_masking.py, then
         the official spatial pooling and do_pooling_and_jods steps.

As in compare_pyramid.py, the official gausspyr_reduce is patched to use the
correct mirrored right edge, which we use.

Usage:
    python tests/compare_jod.py build/Release/cvvdp_halide.exe
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import pycvvdp
from pycvvdp import lpyr_dec as lpyr_module
from pycvvdp.video_source import video_source_array

from compare_csf import official_csf
from compare_masking import DISPLAY_TOLERANCE, official_masking
from compare_pyramid import fixed_gausspyr_reduce, official_pyramid
from compare_temporal import decode_rgb

REPO = Path(__file__).resolve().parent.parent
ALL_FRAMES = 1 << 30

# (test video, reference video, version, display).
CASES = [
    ("ferris-nearest-bicubic.mp4", "ferris-ref.mp4", "0.5.6", "standard_4k"),
    ("ferris-nearest-bicubic-333x197.mkv", "ferris-ref-333x197.mkv", "0.5.6", "standard_4k"),
    ("ferris-nearest-bicubic-37x21.mkv", "ferris-ref-37x21.mkv", "0.5.6", "standard_4k"),
    ("ferris-nearest-bicubic-333x197.mkv", "ferris-ref-333x197.mkv", "0.5.6", "standard_hdr_pq"),
    # 0.6.0: last frame only. The installed pyramid has 0.5.6's band count, so
    # these clips are small enough for the resolution to set it.
    ("ferris-nearest-bicubic-333x197.mkv", "ferris-ref-333x197.mkv", "0.6.0", "standard_4k"),
    ("ferris-nearest-bicubic-37x21.mkv", "ferris-ref-37x21.mkv", "0.6.0", "standard_4k"),
]
# Parameters copied into the official metric object for 0.5.6.
VERSION_KEYS = ["mask_p", "mask_q", "xcm_weights", "d_max", "sensitivity_correction",
                "jod_a", "jod_exp", "ch_trans_w", "baseband_weight", "image_int"]


def official_metric(display, params):
    metric = pycvvdp.cvvdp(display_name=display, device=torch.device("cpu"), quiet=True,
                           temp_padding="replicate")
    for key in VERSION_KEYS:
        metric.__dict__[key] = torch.as_tensor(params[key], dtype=torch.float32)
    return metric


def frame_q(metric, Q_per_ch):
    """do_pooling_and_jods without the pooling over frames: Q per frame from
    Q_per_ch[batch, channel, frame, band]."""
    no_channels, no_bands = Q_per_ch.shape[1], Q_per_ch.shape[3]
    per_ch_w = metric.get_ch_weights(no_channels)
    per_sband_w = torch.ones((1, no_channels, 1, no_bands), dtype=torch.float32)
    per_sband_w[:, :, 0, -1] = metric.baseband_weight[0:no_channels]
    Q_sc = metric.lp_norm(Q_per_ch * per_ch_w * per_sband_w, metric.beta_sch, dim=3,
                          normalize=False)
    Q_tc = metric.lp_norm(Q_sc, metric.beta_tch, dim=1, normalize=False)
    return Q_tc.flatten().numpy()


def official_056(test_path, ref_path, display, params):
    """The whole official metric: (JOD, per-frame Q)."""
    test, fps = decode_rgb(test_path, ALL_FRAMES)
    ref, _ = decode_rgb(ref_path, ALL_FRAMES)
    metric = official_metric(display, params)
    source = video_source_array(test, ref, fps, dim_order="FHWC", display_photometry=display)
    with torch.no_grad():
        jod, stats = metric.predict_video_source(source)
    Q_per_ch = torch.as_tensor(stats["Q_per_ch"])
    return float(jod), frame_q(metric, Q_per_ch)


def official_060_last_frame(test_path, ref_path, display, params, frame_count):
    """The last frame's Q: official stages 1-7, then the official pooling."""
    _, ppd, levels = official_pyramid(test_path, ref_path, "0.6.0", display, frame_count)
    sensitivities = official_csf(levels, ppd, "0.6.0", params)
    differences = official_masking(levels, sensitivities, "0.6.0", params)
    metric = official_metric(display, params)
    # Stage 8, as process_block_of_frames: Q_per_ch[batch, channel, frame, band].
    Q_per_ch = torch.empty((1, 4, 1, len(differences)))
    for bb, D in enumerate(differences):
        D = torch.from_numpy(D)[None, :, None]
        Q_per_ch[:, :, :, bb] = metric.lp_norm(D, metric.beta, dim=(-2, -1), normalize=True,
                                               keepdim=False)
    return frame_q(metric, Q_per_ch)[0]


def halide(exe, test_path, ref_path, version, display, work_dir, device):
    """cvvdp_halide's JOD and per-frame Q (or an error message), run on
    `device` (cpu or cuda)."""
    q_file = work_dir / "frame_q.txt"
    result = subprocess.run([exe, "--test", str(test_path), "--ref", str(ref_path), "--version",
                             version, "--display", display, "--frame-q", str(q_file),
                             "--device", device],
                            capture_output=True, text=True)
    if result.returncode != 0:
        return None, None, (result.stderr + result.stdout).strip()
    jod = next(float(line.split()[1]) for line in result.stdout.splitlines()
               if line.startswith("JOD:"))
    time_ms = next(line for line in result.stdout.splitlines() if line.startswith("Time:"))
    return jod, np.loadtxt(q_file, ndmin=1), time_ms


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("exe", type=Path, help="path to the cvvdp_halide executable")
    parser.add_argument("--work-dir", type=Path, default=REPO / "build" / "jod_cases")
    parser.add_argument("--jod-tolerance", type=float, default=1e-3,
                        help="largest allowed JOD difference (default: 1e-3)")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                        help="where cvvdp_halide runs (default: cpu)")
    parser.add_argument("--q-tolerance", type=float, default=1e-4,
                        help="largest allowed relative error of each frame's Q (default: 1e-4; "
                             "more for the displays in compare_masking.DISPLAY_TOLERANCE)")
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    exe = str(args.exe.resolve())
    versions = json.loads((REPO / "data" / "cvvdp_versions.json").read_text())["versions"]
    params_of = {v["version"]: v for v in versions}
    official_reduce = lpyr_module.lpyr_dec.gausspyr_reduce

    failures = 0
    for test_name, ref_name, version, display in CASES:
        name = f"{Path(test_name).stem}, {display}, {version}"
        test_path, ref_path = REPO / "videos" / test_name, REPO / "videos" / ref_name
        params = params_of[version]
        # The display's extra tolerance (PQ) scales both checks.
        scale = max(1.0, DISPLAY_TOLERANCE.get(display, 0.0) / 1e-4)
        q_tolerance = args.q_tolerance * scale
        jod_tolerance = args.jod_tolerance * scale

        jod, q, info = halide(exe, test_path, ref_path, version, display, args.work_dir,
                              args.device)
        if jod is None:
            failures += 1
            print(f"{name}: FAIL: {info}\n")
            continue

        lpyr_module.lpyr_dec.gausspyr_reduce = fixed_gausspyr_reduce
        if version == "0.5.6":
            official_jod, official_q = official_056(test_path, ref_path, display, params)
            lpyr_module.lpyr_dec.gausspyr_reduce = official_reduce
            unpatched_jod, _ = official_056(test_path, ref_path, display, params)
            q_errors = np.abs(q - official_q) / np.abs(official_q)
            ok = (len(q) == len(official_q) and abs(jod - official_jod) <= jod_tolerance
                  and bool((q_errors <= q_tolerance).all()))
            print(f"{name}: {len(q)} frames ({info})")
            print(f"  JOD {jod:.6f}, official {official_jod:.6f} (difference "
                  f"{jod - official_jod:+.1e}, allowed {jod_tolerance:g})")
            print(f"  per-frame Q: max rel. error {q_errors.max():.1e} (allowed {q_tolerance:g})"
                  f"   {'ok' if ok else 'FAIL'}")
            print(f"  (unpatched official, with its pyramid edge bug: JOD {unpatched_jod:.6f}, "
                  f"{unpatched_jod - official_jod:+.4f})")
        else:
            official_last = official_060_last_frame(test_path, ref_path, display, params, len(q))
            error = abs(q[-1] - official_last) / abs(official_last)
            ok = bool(error <= q_tolerance)
            print(f"{name}: {len(q)} frames ({info}), JOD {jod:.6f}")
            print(f"  last frame's Q {q[-1]:.6g}, official {official_last:.6g}: rel. error "
                  f"{error:.1e} (allowed {q_tolerance:g})   {'ok' if ok else 'FAIL'}")
        lpyr_module.lpyr_dec.gausspyr_reduce = official_reduce
        failures += not ok
        print()

    print(f"{len(CASES) - failures}/{len(CASES)} cases passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
