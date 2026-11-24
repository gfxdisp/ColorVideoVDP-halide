"""Benchmark the official PyTorch ColorVideoVDP and cvvdp-halide on the
50-frame road videos at 720p, 1080p, 1440p and 2160p, and plot the times
(Fig. 8 of the ColorVideoVDP paper).

Only the metric is timed: not decoding the videos, and not one-off start-up
costs. Each program does one warm-up run per resolution, which is left out,
then --runs timed runs, which are averaged:
  - PyTorch: timing/benchmark_pytorch.py decodes the videos once, then times
    predict_video_source (GPU synchronised) runs + 1 times in one process.
  - Halide: cvvdp-halide -i, the same comparison on runs + 1 lines in one
    process (so later runs have the pipelines loaded and the GPU memory pool
    warm), each with --verbose; the time is its "metric only" line (every
    frame's cvvdp_push_frame call into the library, and the finish).
Both compare the same version (--version; the PyTorch one is the official
code in build/official/, as the tests use) on the same display.

Writes <output dir>/results.json (every run's time), results.csv (the
averages) and timing.svg and timing.png (the plot), and opens the .svg
(--no-show: don't). To redraw the plot later from results.json (e.g. with
another title):
    python timing/plot_timing.py --json <output dir>/results.json -o timing.svg

Usage:
    python timing/run_benchmarks.py                      # everything, 5 runs each
    python timing/run_benchmarks.py --no-2160p           # e.g. a GPU with little memory
    python timing/run_benchmarks.py --runs 3 --only halide --device cpu
    python timing/run_benchmarks.py build-macos/cvvdp-halide --device metal   # a Mac's GPU
"""

import argparse
import datetime
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_timing import RESOLUTIONS, plot_results  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
VIDEOS = REPO / "videos"
OFFICIAL_DIR = REPO / "build" / "official"
# Our version -> the official one it's compared with (as compare_jod.py).
OFFICIAL = {"0.5.6": "0.5.7", "0.6.0": "0.6.0"}


def video_pair(resolution):
    return VIDEOS / f"road-test-{resolution}.mkv", VIDEOS / f"road-ref-{resolution}.mkv"


# --device -> the PyTorch device for the official code: on a Mac, PyTorch
# reaches the GPU through MPS (Metal Performance Shaders).
PYTORCH_DEVICE = {"cuda": "cuda", "metal": "mps", "cpu": "cpu"}


def time_pytorch(args, resolution):
    """The official code's metric times in seconds (warm-up left out), and
    the device name."""
    test, ref = video_pair(resolution)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(OFFICIAL_DIR / OFFICIAL[args.version])
    command = [sys.executable, str(REPO / "timing" / "benchmark_pytorch.py"), str(test), str(ref),
               "--device", PYTORCH_DEVICE[args.device], "--display", args.display,
               "--runs", str(args.runs + 1), "--json"]
    result = subprocess.run(command, capture_output=True, text=True, env=env)
    if result.returncode != 0:
        raise RuntimeError(f"PyTorch benchmark failed: {result.stderr.strip().splitlines()[-1:]}")
    data = json.loads(result.stdout.strip().splitlines()[-1])
    return data["seconds"][1:], data["device"], data["jod"]


def time_halide(args, resolution):
    """cvvdp-halide's metric-only times in seconds (warm-up left out)."""
    test, ref = video_pair(resolution)
    # Forward slashes: in -i, a backslash is an escape character (as in the
    # official's shlex).
    # --metric takes the official release (model 0.5.6 is release 0.5.7).
    words = ["-t", test.as_posix(), "-r", ref.as_posix(), "--metric", OFFICIAL[args.version],
             "--display", args.display, "--device", args.device, "--verbose"]
    line = " ".join(f'"{w}"' for w in words)
    result = subprocess.run([str(args.exe), "-i"], input="\n".join([line] * (args.runs + 1)) + "\n",
                            capture_output=True, text=True)
    times = [float(m) / 1000 for m in
             re.findall(r"metric only \(push \+ finish\):\s+([\d.]+) ms", result.stdout)]
    jods = [float(m) for m in re.findall(r"^JOD: (\S+)", result.stdout, re.MULTILINE)]
    if result.returncode != 0 or len(times) != args.runs + 1:
        error = (result.stderr.strip().splitlines() or ["?"])[-1]
        raise RuntimeError(f"cvvdp-halide gave {len(times)} of {args.runs + 1} timings: {error}")
    return times[1:], jods[-1]


def mac_chip_name():
    """The Mac's chip, e.g. "Apple M2" (its GPU is part of it), or None."""
    try:
        result = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                capture_output=True, text=True, timeout=30)
        if result.returncode != 0 or not result.stdout.strip():
            return None
        return result.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None


def gpu_name():
    """The GPU's name from nvidia-smi, or None."""
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=30)
        return result.stdout.strip().splitlines()[0] if result.returncode == 0 else None
    except (OSError, IndexError, subprocess.TimeoutExpired):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("exe", type=Path, nargs="?", default=REPO / "build" / "Release" / "cvvdp-halide.exe",
                        help="cvvdp-halide (default build/Release/cvvdp-halide.exe)")
    parser.add_argument("--runs", type=int, default=5, help="timed runs per resolution (default 5)")
    parser.add_argument("--no-2160p", action="store_true", help="leave out 2160p (4K)")
    parser.add_argument("--only", choices=["pytorch", "halide"], help="benchmark only one program")
    parser.add_argument("--version", default="0.6.0", choices=sorted(OFFICIAL),
                        help="model version (default 0.6.0; the PyTorch side uses the official "
                             "0.6.0 or 0.5.7 from build/official/)")
    parser.add_argument("--device", default="cuda", choices=["cuda", "metal", "cpu"],
                        help="where both programs run (default cuda; metal: the Mac's GPU, "
                             "with the official code on PyTorch's mps)")
    parser.add_argument("--display", default="standard_4k", help="display model (default standard_4k)")
    parser.add_argument("-o", "--output-dir", type=Path, default=None,
                        help="where to save the results (default build/benchmarks/<date-time>)")
    parser.add_argument("--title", default=None, help="the plot's title (default: the GPU's name)")
    parser.add_argument("--no-show", action="store_true",
                        help="don't open the plot when done (it's saved either way)")
    args = parser.parse_args()

    resolutions = RESOLUTIONS[:3] if args.no_2160p else RESOLUTIONS
    programs = [args.only] if args.only else ["pytorch", "halide"]
    for label, _, _ in resolutions:
        for path in video_pair(label):
            if not path.exists():
                sys.exit(f"missing {path}")
    if "halide" in programs and not args.exe.exists():
        sys.exit(f"missing {args.exe} (build it first)")
    output_dir = args.output_dir or REPO / "build" / "benchmarks" / datetime.datetime.now().strftime(
        "%Y-%m-%d_%H-%M")
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "cuda":
        device_name = gpu_name()
    elif args.device == "metal":
        chip = mac_chip_name()
        device_name = f"{chip} GPU (Metal)" if chip else "Mac GPU (Metal)"
    else:
        device_name = "CPU"
    # "title": --title, if given (None: the plot's default, from the device
    # name and version), so a replot (timing/plot_timing.py --json) keeps it.
    results = {"version": args.version, "device": args.device, "device_name": device_name,
               "display": args.display, "runs": args.runs, "title": args.title,
               "times": {p: {} for p in programs}, "jod": {p: {} for p in programs}}
    for label, width, height in resolutions:
        for program in programs:
            print(f"{label} {program}: ", end="", flush=True)
            if program == "pytorch":
                times, name, jod = time_pytorch(args, label)
                results["device_name"] = results["device_name"] or name
            else:
                times, jod = time_halide(args, label)
            results["times"][program][label] = times
            results["jod"][program][label] = jod
            print(f"mean {statistics.mean(times):.3f} s  (runs: "
                  f"{', '.join(f'{t:.3f}' for t in times)}; JOD {jod:.4f})", flush=True)

    (output_dir / "results.json").write_text(json.dumps(results, indent=1))
    with open(output_dir / "results.csv", "w") as csv:
        csv.write("resolution,megapixels," + ",".join(f"{p}_mean_s,{p}_stdev_s" for p in programs) + "\n")
        for label, width, height in resolutions:
            cells = [label, f"{width * height / 1e6:.3f}"]
            for p in programs:
                times = results["times"][p][label]
                cells += [f"{statistics.mean(times):.4f}",
                          f"{statistics.stdev(times) if len(times) > 1 else 0.0:.4f}"]
            csv.write(",".join(cells) + "\n")

    # The plot, drawn from results.json's data as timing/plot_timing.py --json
    # would draw it (each point the mean of the runs).
    plot_path, _ = plot_results(results, output_dir / "timing.svg")  # also saves timing.png
    print(f"\nSaved {output_dir / 'results.json'}, results.csv, timing.svg and timing.png "
          f"(replot: python timing/plot_timing.py --json {output_dir / 'results.json'})")
    # Open the plot in the system's default viewer for .svg files, usually a
    # web browser (Windows; elsewhere, xdg-open/open).
    if not args.no_show:
        try:
            if hasattr(os, "startfile"):
                os.startfile(plot_path)
            else:
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(plot_path)])
        except OSError as error:
            print(f"(couldn't open the plot: {error})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
