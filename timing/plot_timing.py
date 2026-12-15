"""Plot processing time against frame resolution, like Fig. 8 of the
ColorVideoVDP paper: the official PyTorch ColorVideoVDP vs cvvdp-halide on
50-frame videos at 720p, 1080p, 1440p and 2160p (videos/road-*-<res>.mkv).

Two ways to give the times:
  - --json FILE: a results.json, as timing/run_benchmarks.py writes it (or as
    this script writes it, see below). Each point is the mean of the file's
    runs. Use it to replot a benchmark, e.g. with another title.
  - --pytorch / --halide: each program's time in seconds for the
    resolutions, in order from 720p; fewer than four values means the first
    ones (e.g. three: without 2160p). Either program can be left out. The
    times are also saved in results.json's format, next to the image with
    the extension .json (timing.svg -> timing.json), so they can be replotted
    with --json.

The plot is saved twice, whatever the output's extension: as .svg (a vector
image, sharp at any size, e.g. in the README) and .png (e.g. -o timingH100.svg
saves timingH100.svg and timingH100.png).

Usage:
    python timing/plot_timing.py --json test_data/benchmarks/<date-time>/results.json
    python timing/plot_timing.py --json results.json -o timingH100.svg --title "H100"
    python timing/plot_timing.py --pytorch 0.55 1.2 2.1 4.9 --halide 0.2 0.4 0.7 1.5
    python timing/plot_timing.py --pytorch ... --halide ... -o timing.svg --title "GTX 1070"
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

import matplotlib.pyplot as plt

# The four resolutions: label, width, height.
RESOLUTIONS = [("720p", 1280, 720), ("1080p", 1920, 1080), ("1440p", 2560, 1440),
               ("2160p", 3840, 2160)]

# The programs, as results.json names them, and their lines' labels.
LABELS = {"pytorch": "ColorVideoVDP (PyTorch)", "halide": "ColorVideoVDP (Halide)"}

# Each program's line style: marker and its options.
STYLES = {"ColorVideoVDP (PyTorch)": dict(marker="o", fillstyle="none"),
          "ColorVideoVDP (Halide)": dict(marker="*", markersize=9)}
# Where each line's time labels go: (offset in points, horizontal alignment,
# vertical alignment). Above-left of each point: clear of the x-axis (the
# Halide line runs close to it), of the dashed lines and of the resolution
# labels (higher up, right of the dashed lines).
LABEL_PLACES = {"ColorVideoVDP (PyTorch)": ((-6, 5), "right", "bottom"),
                "ColorVideoVDP (Halide)": ((-6, 5), "right", "bottom")}


def plot_times(series, output, title=None, resolutions=RESOLUTIONS):
    """series: {line label: [seconds per resolution]}, each list as long as
    `resolutions` (the first ones of RESOLUTIONS); a None value is left out.
    Saves the plot as `output` with the extensions .svg and .png (whatever
    extension `output` has), and returns the two paths."""
    megapixels = [w * h / 1e6 for _, w, h in resolutions]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))

    # The paper's style: a line per program, a dashed vertical line and label
    # per resolution.
    values = []
    for label, times in series.items():
        points = [(x, t) for x, t in zip(megapixels, times) if t is not None]
        if points:
            line, = ax.plot([x for x, _ in points], [t for _, t in points], label=label,
                            **STYLES.get(label, dict(marker="s")))
            values += [t for _, t in points]
            # The time next to each point, in the line's colour.
            offset, ha, va = LABEL_PLACES.get(label, ((-6, 5), "right", "bottom"))
            for x, t in points:
                ax.annotate(f"{t:.2f} s", (x, t), textcoords="offset points", xytext=offset,
                            ha=ha, va=va, fontsize=8, color=line.get_color())
    top = max(values) * 1.15
    for (label, _, _), x in zip(resolutions, megapixels):
        ax.axvline(x, color="black", linestyle="--", linewidth=0.8)
        ax.text(x + 0.08, top * 0.62, label)

    ax.set_xlim(0, max(megapixels) * 1.15)
    ax.set_ylim(0, top)
    ax.set_xlabel("Frame resolution [million pixels]")
    ax.set_ylabel("Time [sec]")
    if title:
        ax.set_title(title)
    ax.grid(True, linewidth=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    # Both formats: .svg (a vector image, sharp at any size, e.g. in the
    # README) and .png (for places that don't show SVGs). The format follows
    # the extension; dpi only matters for the .png.
    paths = [Path(output).with_suffix(".svg"), Path(output).with_suffix(".png")]
    for path in paths:
        fig.savefig(path, dpi=200)
    plt.close(fig)
    return paths


def default_title(results):
    """The plot's title for a results.json: its "title" if it has one, else
    '<GPU name> (ColorVideoVDP <version>)', or None if it has neither."""
    if results.get("title"):
        return results["title"]
    device = results.get("device_name") or results.get("device")
    if device and results.get("version"):
        return f"{device} (ColorVideoVDP {results['version']})"
    return None


def plot_results(results, output, title=None):
    """Plots a results.json's times (each point the mean of its runs) to
    `output`, with `title` or else default_title(results). Resolutions that
    no program has are left out; a program without a resolution has no
    point there. Returns the saved paths (.svg and .png)."""
    times = results["times"]
    resolutions = [r for r in RESOLUTIONS if any(r[0] in times[p] for p in times)]
    series = {LABELS.get(p, p): [statistics.mean(times[p][label]) if label in times[p] else None
                                 for label, _, _ in resolutions]
              for p in times}
    return plot_times(series, output, title or default_title(results), resolutions)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", type=Path, metavar="FILE",
                        help="replot a results.json (from run_benchmarks.py or this script)")
    parser.add_argument("--pytorch", type=float, nargs="+", metavar="SECONDS",
                        help="PyTorch ColorVideoVDP's times: 720p 1080p [1440p [2160p]]")
    parser.add_argument("--halide", type=float, nargs="+", metavar="SECONDS",
                        help="cvvdp-halide's times: 720p 1080p [1440p [2160p]]")
    parser.add_argument("-o", "--output", type=Path, default=Path("timing.svg"),
                        help="image file; saved as both .svg and .png, whichever "
                             "extension is given (default timing.svg: timing.svg and timing.png)")
    parser.add_argument("--title", default=None,
                        help="the plot's title, e.g. the GPU (with --json, default: the file's)")
    args = parser.parse_args()

    if args.json is not None:
        if args.pytorch is not None or args.halide is not None:
            parser.error("give either --json or --pytorch/--halide, not both")
        with open(args.json, encoding="utf-8") as f:
            results = json.load(f)
        svg, png = plot_results(results, args.output, args.title)
        print(f"Saved {svg} and {png}")
        return 0

    if args.pytorch is None and args.halide is None:
        parser.error("give --json, or --pytorch and/or --halide times")
    count = max(len(args.pytorch or []), len(args.halide or []))
    if count > len(RESOLUTIONS):
        parser.error(f"at most {len(RESOLUTIONS)} times each (720p to 2160p)")
    # results.json's format, each value one run. What the times were measured
    # on isn't known here, so only the title is kept.
    results = {"version": None, "device": None, "device_name": None, "display": None,
               "runs": 1, "title": args.title, "times": {}, "jod": {}}
    for program, values in [("pytorch", args.pytorch), ("halide", args.halide)]:
        if values is not None:
            results["times"][program] = {label: [t] for (label, _, _), t
                                         in zip(RESOLUTIONS, values)}
    json_path = args.output.with_suffix(".json")
    json_path.write_text(json.dumps(results, indent=1))
    svg, png = plot_results(results, args.output)
    print(f"Saved {svg}, {png} and {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
