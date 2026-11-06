"""Plot processing time against frame resolution, like Fig. 8 of the
ColorVideoVDP paper: the official PyTorch ColorVideoVDP vs cvvdp_halide on
50-frame videos at 720p, 1080p, 1440p and 2160p (videos/road-*-<res>.mkv).

Give each program's time in seconds for the resolutions, in order from 720p
(e.g. averaged over five runs, as the paper does); fewer than four values
means the first ones (e.g. three: without 2160p). Either program can be left
out. tests/run_benchmarks.py measures the times and calls plot_times().

Usage:
    python tests/plot_timing.py --pytorch 0.55 1.2 2.1 4.9 --halide 0.2 0.4 0.7 1.5
    python tests/plot_timing.py --pytorch ... --halide ... -o timing.png --title "GTX 1070"
"""

import argparse
import sys

import matplotlib.pyplot as plt

# The four resolutions: label, width, height.
RESOLUTIONS = [("720p", 1280, 720), ("1080p", 1920, 1080), ("1440p", 2560, 1440),
               ("2160p", 3840, 2160)]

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
    Saves the plot to `output`."""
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
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pytorch", type=float, nargs="+", metavar="SECONDS",
                        help="PyTorch ColorVideoVDP's times: 720p 1080p [1440p [2160p]]")
    parser.add_argument("--halide", type=float, nargs="+", metavar="SECONDS",
                        help="cvvdp_halide's times: 720p 1080p [1440p [2160p]]")
    parser.add_argument("-o", "--output", default="timing.png", help="image file (default timing.png)")
    parser.add_argument("--title", default=None, help="optional title, e.g. the GPU")
    args = parser.parse_args()
    if args.pytorch is None and args.halide is None:
        parser.error("give --pytorch and/or --halide times")
    count = max(len(args.pytorch or []), len(args.halide or []))
    if count > len(RESOLUTIONS):
        parser.error(f"at most {len(RESOLUTIONS)} times each (720p to 2160p)")
    series = {}
    for label, times in [("ColorVideoVDP (PyTorch)", args.pytorch),
                         ("ColorVideoVDP (Halide)", args.halide)]:
        if times is not None:
            series[label] = times + [None] * (count - len(times))
    plot_times(series, args.output, args.title, RESOLUTIONS[:count])
    print(f"Saved {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
