"""Check stage 7 (masking, "mult-mutual", and the baseband's difference)
against the official PyTorch ColorVideoVDP.

For each case, this runs tests/dump_pyramid at stage 7, which feeds a pair of
videos through stages 1-7 exactly as main does and saves the last frame's D
per level. It then computes the same with the official code: stages 1-5 as
in compare_pyramid.py, stage 6 as in compare_csf.py, then
    0.5.6: cvvdp.apply_masking_model (installed pycvvdp) for the bands, and
           |T - R| * S for the baseband;
    0.6.0: its mult-mutual branch and SeparableGaussianBlur, copied below
           from the dev_0_6_0 branch (the installed pycvvdp is 0.5.7), with
           the installed helpers (mask_pool, safe_pow, clamp_diffs), and
           |T * S_test - R * S_ref| for the baseband;
with mask_p, mask_q, xcm_weights and d_max from data/cvvdp_versions.json.

Usage:
    python tests/compare_masking.py build-win/Release/dump_pyramid.exe
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import pycvvdp
from pycvvdp import lpyr_dec as lpyr_module
from pycvvdp.cvvdp_metric import safe_pow

from compare_csf import CASES, TEST_MEDIA, official_csf
from compare_pyramid import fixed_gausspyr_reduce, official_pyramid

REPO = Path(__file__).resolve().parent.parent
CHANNELS = ["sus A", "sus RG", "sus YV", "trans A"]
# Larger tolerances for some displays. PQ: Halide's and PyTorch's float32 PQ
# EOTFs differ by ~1e-4 (see compare_colour.py), which reaches the contrasts
# (~1.6e-4 at stage 5) and roughly doubles through D's power p ~ 2.
DISPLAY_TOLERANCE = {"standard_hdr_pq": 3e-4}


class SeparableGaussianBlur:
    """pycvvdp/cvvdp_metric.py SeparableGaussianBlur from the dev_0_6_0
    branch (0.6.0's phase-uncertainty blur), copied unchanged."""

    def __init__(self, kernel_size, sigma, device=None, dtype=torch.float32):
        k = int(kernel_size)
        half = (k - 1) * 0.5
        x = torch.linspace(-half, half, k, device=device, dtype=dtype)
        pdf = torch.exp(-0.5 * (x / float(sigma)) ** 2)
        k1d = pdf / pdf.sum()
        self.pad = (k // 2,) * 4
        self.k_vert = k1d.view(1, 1, k, 1)
        self.k_horiz = k1d.view(1, 1, 1, k)

    def forward(self, img):
        x = F.pad(img, self.pad, mode="reflect")
        x = F.conv2d(x, self.k_vert)
        x = F.conv2d(x, self.k_horiz)
        return x


def masking_060(metric, T, R, S_test, S_ref):
    """The "mult-mutual" branch of apply_masking_model from the dev_0_6_0
    branch, copied unchanged (metric's pu_blur is SeparableGaussianBlur)."""
    num_ch = T.shape[-4]
    ch_gain = torch.reshape(torch.as_tensor([1, 1.45, 1, 1.], device=T.device),
                            (1, 4, 1, 1, 1))[:, :num_ch, ...]
    T_p = T * S_test * ch_gain
    R_p = R * S_ref * ch_gain
    M_mm = metric.phase_uncertainty(torch.min(torch.abs(T_p), torch.abs(R_p)))
    p = metric.mask_p
    q = metric.mask_q[0:num_ch].view(num_ch, 1, 1, 1)
    M = metric.mask_pool(safe_pow(M_mm, q))
    D_u = safe_pow(torch.abs(T_p - R_p), p) / (1 + M)
    return metric.clamp_diffs(D_u)


def make_metric(params, version):
    """An official cvvdp object with the version's masking values."""
    metric = pycvvdp.cvvdp(display_name="standard_4k", device=torch.device("cpu"), quiet=True)
    for key in ["mask_p", "mask_q", "xcm_weights", "d_max"]:
        metric.__dict__[key] = torch.as_tensor(params[key], dtype=torch.float32)
    if version == "0.6.0":
        metric.pu_blur = SeparableGaussianBlur(int(metric.pu_dilate * 4) + 1, metric.pu_dilate)
    return metric


def official_masking(levels, sensitivities, version, params):
    """D per level, (4, h, w), from official_pyramid()'s levels (contrast in
    channels 0-3 test, 4-7 reference) and official_csf()'s S (0-3 test, 4-7
    reference)."""
    metric = make_metric(params, version)
    result = []
    for bb, (level, S) in enumerate(zip(levels, sensitivities)):
        # Shaped like the official: (batch, channel, frame, h, w).
        T = torch.from_numpy(level[0:4].copy())[None, :, None]
        R = torch.from_numpy(level[4:8].copy())[None, :, None]
        S_test = torch.from_numpy(S[0:4].copy())[None, :, None]
        S_ref = torch.from_numpy(S[4:8].copy())[None, :, None]
        is_baseband = bb == len(levels) - 1
        with torch.no_grad():
            if version == "0.5.6":
                # S_test is S_ref: the reference's adaptation.
                D = torch.abs(T - R) * S_ref if is_baseband else \
                    metric.apply_masking_model(T, R, S_ref)
            else:
                D = torch.abs(T * S_test - R * S_ref) if is_baseband else \
                    masking_060(metric, T, R, S_test, S_ref)
        result.append(D[0, :, 0].numpy())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("exe", type=Path, help="path to the dump_pyramid executable")
    parser.add_argument("--work-dir", type=Path, default=REPO / "test_data" / "masking_cases")
    parser.add_argument("--tolerance", type=float, default=1e-4,
                        help="largest allowed error, relative to each channel's largest "
                             "value at that level (default: 1e-4; more for the displays in "
                             "DISPLAY_TOLERANCE)")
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
        raw = args.work_dir / "masking.raw"
        result = subprocess.run([exe, "7", str(test_path), str(ref_path), version, display,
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
        sensitivities = official_csf(levels, ppd, version, params_of[version])
        expected = official_masking(levels, sensitivities, version, params_of[version])

        data = np.fromfile(raw, dtype=np.float32)
        offset = 0
        ok = True
        tolerance = max(args.tolerance, DISPLAY_TOLERANCE.get(display, 0.0))
        print(f"  {'level':<6} {'size':<10} max rel. error of D ({', '.join(CHANNELS)})"
              f"   largest D   (tolerance {tolerance:g})")
        for b, official in enumerate(expected):
            h, w = official.shape[-2:]
            halide = data[offset:offset + 4 * h * w].reshape(4, h, w)
            offset += 4 * h * w
            diff = np.abs(halide - official).reshape(4, -1).max(axis=1)
            scale = np.abs(official).reshape(4, -1).max(axis=1)
            errors = diff / np.maximum(scale, 1e-30)
            level_ok = bool((errors <= tolerance).all())
            ok = ok and level_ok
            kind = "baseband" if b == len(expected) - 1 else ""
            print(f"  {b:<6} {f'{w}x{h}':<10} {', '.join(f'{e:.1e}' for e in errors)}"
                  f"   {official.max():.3g}   {'ok' if level_ok else 'FAIL'} {kind}")
        if offset != data.size:
            ok = False
            print(f"  FAIL: dump has {data.size} values, expected {offset}")
        failures += not ok
        print()

    print(f"{len(CASES) - failures}/{len(CASES)} cases passed (tolerance {args.tolerance:g})")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
