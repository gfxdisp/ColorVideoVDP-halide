"""Plot processing time against frame resolution, like Fig. 8 of the
ColorVideoVDP paper: the official PyTorch ColorVideoVDP vs cvvdp_halide on
50-frame videos at 720p, 1080p, 1440p and 2160p (videos/road-*-<res>.mkv).

Give each program's time in seconds for the four resolutions, in that order
(e.g. averaged over five runs, as the paper does). Either program can be left
out.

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


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pytorch", type=float, nargs=4, metavar="SECONDS",
                        help="PyTorch ColorVideoVDP's times: 720p 1080p 1440p 2160p")
    parser.add_argument("--halide", type=float, nargs=4, metavar="SECONDS",
                        help="cvvdp_halide's times: 720p 1080p 1440p 2160p")
    parser.add_argument("-o", "--output", default="timing.png", help="image file (default timing.png)")
    parser.add_argument("--title", default=None, help="optional title, e.g. the GPU")
    args = parser.parse_args()
    if args.pytorch is None and args.halide is None:
        parser.error("give --pytorch and/or --halide times")

    megapixels = [w * h / 1e6 for _, w, h in RESOLUTIONS]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))

    # The paper's style: a line per program, a dashed vertical line and label
    # per resolution.
    if args.pytorch is not None:
        ax.plot(megapixels, args.pytorch, marker="o", fillstyle="none", label="ColorVideoVDP (PyTorch)")
    if args.halide is not None:
        ax.plot(megapixels, args.halide, marker="*", markersize=9, label="ColorVideoVDP (Halide)")
    top = max(max(args.pytorch or [0]), max(args.halide or [0])) * 1.15
    for (label, _, _), x in zip(RESOLUTIONS, megapixels):
        ax.axvline(x, color="black", linestyle="--", linewidth=0.8)
        ax.text(x + 0.08, top * 0.62, label)

    ax.set_xlim(0, 9.5)
    ax.set_ylim(0, top)
    ax.set_xlabel("Frame resolution [million pixels]")
    ax.set_ylabel("Time [sec]")
    if args.title:
        ax.set_title(args.title)
    ax.grid(True, linewidth=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(args.output, dpi=200)
    print(f"Saved {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
