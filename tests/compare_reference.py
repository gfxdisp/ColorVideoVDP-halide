"""Compare the Halide ColorVideoVDP port against the official PyTorch version.

For each test case (a test image and a reference image), this computes the JOD
score with the official pycvvdp (its dev_0_6_0 branch, from
test_data/official/dev_0_6_0: tests/install_official.py) and with the Halide
app, for one version (--metric, default 0.5.8: pycvvdp's cvvdp_0_5_8; 0.6.0:
its cvvdp), and fails if they differ by more than --tolerance.

Usage:
    python tests/compare_reference.py build-win/Release/cvvdp-halide.exe
    python tests/compare_reference.py <exe> --case parrot      # only matching cases
    python tests/compare_reference.py <exe> --pair test.png ref.png

Every case's images are decoded once with Pillow and written out as PNGs to
--work-dir, so both implementations read identical pixels: JPEG decoders can
differ slightly, but PNG decoding is exact.
"""

import argparse
import math
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

REPO = Path(__file__).resolve().parent.parent
IMAGES = REPO / "images"


def load_rgb(path):
    return Image.open(path).convert("RGB")


def add_noise(image, sigma, seed=0):
    rng = np.random.default_rng(seed)
    pixels = np.asarray(image).astype(np.float32)
    noisy = pixels + rng.normal(0.0, sigma, pixels.shape)
    return Image.fromarray(np.clip(np.rint(noisy), 0, 255).astype(np.uint8))


def jpeg(image, quality):
    from io import BytesIO
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return load_rgb(buffer)


# Distortions applied to each source image: name -> function(image) -> image.
DISTORTIONS = {
    "identical": lambda im: im,
    "noise": lambda im: add_noise(im, sigma=8.0),
    "blur": lambda im: im.filter(ImageFilter.GaussianBlur(radius=2)),
    "jpeg_q15": lambda im: jpeg(im, quality=15),
    "darker": lambda im: ImageEnhance.Brightness(im).enhance(0.8),
    "desaturated": lambda im: ImageEnhance.Color(im).enhance(0.5),
}

SOURCES = ["parrot.jpg", "wavy_facade.png"]


def default_cases():
    """Yields (name, test_image, reference_image)."""
    for source in SOURCES:
        ref = load_rgb(IMAGES / source)
        for name, distort in DISTORTIONS.items():
            yield f"{Path(source).stem}_{name}", distort(ref), ref
    yield "blurry_parrot", load_rgb(IMAGES / "blurry_parrot.png"), load_rgb(IMAGES / "parrot.jpg")


def pick_device(force_cpu):
    """Returns (torch device, reason). Uses the GPU unless it's missing or unusable."""
    import torch
    if force_cpu:
        return torch.device("cpu"), "--force-cpu"
    if not torch.cuda.is_available():
        return torch.device("cpu"), "no CUDA GPU found"
    try:
        # Catches GPUs this PyTorch build has no code for ("no kernel image").
        (torch.ones(8, device="cuda") * 2).sum().item()
    except RuntimeError as e:
        return torch.device("cpu"), f"CUDA GPU unusable: {e}"
    return torch.device("cuda"), torch.cuda.get_device_name(0)


def pytorch_jod(metric, test_path, ref_path, warm_up=False):
    """Returns (jod, milliseconds). Times only predict(), not image loading."""
    import torch
    test = np.asarray(load_rgb(test_path))
    ref = np.asarray(load_rgb(ref_path))
    if warm_up:
        # One untimed run so one-off set-up (CUDA start-up, building filters
        # for this image size) isn't counted in the time.
        metric.predict(test, ref, dim_order="HWC")
    start = time.perf_counter()
    jod, _ = metric.predict(test, ref, dim_order="HWC")
    jod = float(jod)  # waits for the GPU to finish
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return jod, (time.perf_counter() - start) * 1000


def halide_jod(exe, test_path, ref_path, version):
    """Returns (jod or None, milliseconds or None, error message or None).

    The time is the one the app reports for its pipeline call, which leaves
    out process start-up and image loading.
    """
    result = subprocess.run([str(exe), "--test", str(test_path), "--ref", str(ref_path),
                             "--metric", version], capture_output=True, text=True)
    if result.returncode != 0:
        return None, None, f"exit code {result.returncode}: {result.stderr.strip()}"
    time_match = re.search(r"Time:\s*([\d.]+)\s*ms", result.stdout)
    ms = float(time_match.group(1)) if time_match else None
    match = re.search(r"JOD:\s*(\S+)", result.stdout)
    if not match:
        return None, ms, f"no 'JOD:' line in output: {result.stdout.strip()!r}"
    jod = float(match.group(1))
    if math.isnan(jod):
        return None, ms, "returned NaN (JOD not implemented yet?)"
    return jod, ms, None


def fmt(value, width, spec):
    """Formats a number right-aligned in `width` columns, or "-" if it's None."""
    return f"{'-' if value is None else format(value, spec):>{width}}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("exe", type=Path, help="path to the cvvdp-halide executable")
    parser.add_argument("--work-dir", type=Path, default=REPO / "test_data" / "test_cases",
                        help="where the test case PNGs are written")
    parser.add_argument("--metric", default="0.5.8", choices=["0.5.8", "0.6.0"],
                        help="the version to compare (default 0.5.8)")
    parser.add_argument("--display", default="standard_4k",
                        help="ColorVideoVDP display model (default: standard_4k)")
    parser.add_argument("--force-cpu", action="store_true",
                        help="run PyTorch on the CPU even if a CUDA GPU is available")
    parser.add_argument("--tolerance", type=float, default=0.01,
                        help="largest allowed JOD difference (default: 0.01)")
    parser.add_argument("--case", help="only run cases whose name matches this regex")
    parser.add_argument("--pair", nargs=2, action="append", metavar=("TEST", "REF"),
                        help="compare this image pair instead of the default cases (repeatable)")
    args = parser.parse_args()

    if not args.exe.exists():
        sys.exit(f"Halide executable not found: {args.exe}")

    if args.pair:
        cases = ((f"{Path(t).stem}_vs_{Path(r).stem}", load_rgb(t), load_rgb(r)) for t, r in args.pair)
    else:
        cases = default_cases()

    # Imported here so --help works without PyTorch's slow start-up.
    sys.path.insert(0, str(REPO / "test_data" / "official" / "dev_0_6_0"))
    import pycvvdp
    device, reason = pick_device(args.force_cpu)
    if args.metric == "0.5.8":
        # config_paths=[]: cvvdp_0_5_8 adds its file to the list it's given.
        metric = pycvvdp.cvvdp_0_5_8(display_name=args.display, device=device, quiet=True,
                                     config_paths=[])
    else:
        metric = pycvvdp.cvvdp(display_name=args.display, device=device, quiet=True)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    print(f"Version {args.metric}, display: {args.display}, PyTorch device: {device.type} ({reason}), "
          f"tolerance: {args.tolerance} JOD")
    print(f"{'case':<28} {'pytorch':>9} {'halide':>9} {'diff':>9} "
          f"{'pytorch ms':>11} {'halide ms':>10}  result")
    failures = 0
    count = 0
    pytorch_total = halide_total = 0.0
    seen_sizes = set()
    for name, test_image, ref_image in cases:
        if args.case and not re.search(args.case, name):
            continue
        count += 1
        test_path = args.work_dir / f"{name}_test.png"
        ref_path = args.work_dir / f"{name}_ref.png"
        test_image.save(test_path)
        ref_image.save(ref_path)

        # PyTorch redoes some set-up for each new image size, so warm up per size.
        new_size = ref_image.size not in seen_sizes
        seen_sizes.add(ref_image.size)
        expected, pytorch_ms = pytorch_jod(metric, test_path, ref_path, warm_up=new_size)
        actual, halide_ms, error = halide_jod(args.exe, test_path, ref_path, args.metric)
        pytorch_total += pytorch_ms
        halide_total += halide_ms or 0.0
        diff = None if error else actual - expected
        ok = not error and abs(diff) <= args.tolerance
        failures += not ok
        result = "ok" if ok else f"FAIL: {error}" if error else "FAIL"
        print(f"{name:<28} {expected:>9.4f} {fmt(actual, 9, '.4f')} {fmt(diff, 9, '+.4f')} "
              f"{pytorch_ms:>11.1f} {fmt(halide_ms, 10, '.1f')}  {result}")

    if count == 0:
        sys.exit("No cases matched")
    print(f"\n{count - failures}/{count} cases passed")
    print(f"Total time: PyTorch {pytorch_total:.1f} ms, Halide {halide_total:.1f} ms "
          f"(metric only, excluding start-up and image loading)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
