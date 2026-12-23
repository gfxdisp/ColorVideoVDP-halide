"""Drawing distograms from the distogram data cvvdp-halide saves.

A distogram shows where in time, and in which spatial frequency band and
channel, the test differs visibly from the reference: one strip per channel
(A-sust, RG, YV and, for video, A-trans), frames left to right, bands bottom
(baseband, "BB") to top (highest frequency), coloured by the JODs lost.

    cvvdp-halide -t test.mp4 -r ref.mp4 --distogram -o results
    cvvdp-plot-distogram results/test_distogram.json        # or, from Python:
    cvvdp_halide.plot_distogram("results/test_distogram.json")

Both save results/test_distogram.png (or the given output file). Needs
matplotlib (and numpy, which matplotlib installs), imported only when a
distogram is drawn, so the rest of cvvdp_halide works without them.

The drawing code is pycvvdp's export_distogram (pycvvdp/cvvdp_metric.py,
https://github.com/gfxdisp/ColorVideoVDP), changed to read the JSON, to use
numpy instead of PyTorch, and in its colour scale:
  - every channel's strip uses the colour bar's scale (0 to jod_max).
    pycvvdp lets each strip's colours run from that channel's own smallest
    to largest value, so the same colour means different JODs in each strip
    and none of them matches the colour bar.
  - jod_max defaults to the largest difference in any channel (pycvvdp's -g
    uses 10), so the scale fits the video. jod_max=10 gives pycvvdp's scale.

    ColorVideoVDP: Copyright (c) 2024 Graphics and Displays group.
    MIT License (see pycvvdp's LICENSE).
"""

import argparse
import json
import sys
from pathlib import Path


def plot_distogram(json_path, output=None, jod_max=None):
    """Draws the distogram in json_path (the <test name>_distogram.json that
    cvvdp-halide --distogram saves) and saves it as output (default: the
    JSON's name with .png). jod_max: the JODs lost at the top of the colour
    scale (default: the largest difference in any channel). Returns the
    saved file's path."""
    json_path = Path(json_path)
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    output = Path(output) if output is not None else json_path.with_suffix(".png")
    export_distogram(data, output, jod_max=jod_max)
    return output


def met2jod(Q, jod_a, jod_exp):
    """pycvvdp's met2jod: Q to JODs, a straight line below Q_t = 0.1 (so it
    differentiates well near 0), 10 - jod_a * Q^jod_exp above it."""
    import numpy as np
    Q_t = 0.1
    jod_a_p = jod_a * (Q_t ** (jod_exp - 1.))
    return np.where(Q <= Q_t, 10. - jod_a_p * Q, 10. - jod_a * np.power(Q, jod_exp))


def export_distogram(data, fname, jod_max=None, base_size=6):
    """pycvvdp's export_distogram, from the JSON's data."""
    try:
        import numpy as np
        import matplotlib
        matplotlib.use("Agg")  # saves files only; works without a display
        import matplotlib.pyplot as plt
        import matplotlib.ticker as ticker
        from matplotlib.colors import Normalize
    except ImportError:
        raise RuntimeError("drawing a distogram needs matplotlib (pip install matplotlib)")

    # Q_per_ch[channel, frame, sp_band] (pycvvdp's [batch, channel, frame,
    # sp_band] without the batch; the JSON's is [frame][channel][band]).
    Q_per_ch = np.array(data["q_per_ch"], dtype=np.float64).transpose(1, 0, 2)
    ch_no = Q_per_ch.shape[0]

    is_image = (Q_per_ch.shape[1] == 1)

    # The baseband and channel weights (pycvvdp's get_ch_weights:
    # 1, ch_chrom_w, ch_chrom_w, ch_trans_w), times the channel count.
    baseband_weight = np.array(data["baseband_weight"][0:ch_no])
    ch_weights = np.array([1., data["ch_chrom_w"], data["ch_chrom_w"], data["ch_trans_w"]])[0:ch_no]
    Q_per_ch[:, :, -1] *= baseband_weight.reshape(-1, 1)
    Q_per_ch *= ch_weights.reshape(-1, 1, 1) * ch_no
    dmap = 10. - met2jod(Q_per_ch, data["jod_a"], data["jod_exp"])

    # Default: the top of the scale is the largest difference in any channel,
    # band and frame (so that one is yellow). 1 if there's none (identical
    # videos), to avoid dividing by 0.
    if jod_max is None:
        jod_max = float(dmap.max()) if dmap.max() > 0. else 1.

    dmap /= jod_max

    fps = data["fps"]
    frame_no = Q_per_ch.shape[1]
    rho_band = np.array(data["band_frequencies"])
    band_labels = [f"{val:.2f}" for val in np.flip(rho_band)[::2]]
    band_labels[0] = "BB"

    fig, axs = plt.subplots(nrows=ch_no, figsize=(base_size * frame_no / 60 + 1, base_size))

    ch_labels = ["A-sust", "RG", "YV", "A-trans"]
    cmap = plt.colormaps["plasma"]

    for kk in range(ch_no):
        dmap_ch = np.flip(np.transpose(dmap[kk, :, :].clip(0., 1.)), axis=0)
        # vmin/vmax: every channel's colours cover the same 0-1 (0 to jod_max
        # JODs, as the colour bar), not that channel's own smallest and
        # largest value (imshow's default).
        axs[kk].imshow(dmap_ch, cmap=cmap, aspect="auto", vmin=0., vmax=1.)
        axs[kk].set_ylabel(ch_labels[kk])
        axs[kk].yaxis.set_major_locator(ticker.FixedLocator(range(0, len(band_labels) * 2, 2)))
        axs[kk].yaxis.set_minor_locator(ticker.MultipleLocator(1.0))
        axs[kk].set_yticklabels(band_labels)
        if kk == (ch_no - 1) and not is_image:
            axs[kk].xaxis.set_major_formatter(lambda x, pos: str(int(x / fps * 1000)))
            axs[kk].set_xlabel('Time [ms]')
            axs[kk].xaxis.set_minor_locator(ticker.MultipleLocator(1.0))
        else:
            axs[kk].set_xticks([])

    if is_image:
        plt.subplots_adjust(bottom=0.1, right=0.5, top=0.9)
        cax = plt.axes([0.725, 0.1, 0.125, 0.8])
    else:
        plt.subplots_adjust(bottom=0.1, right=0.9, top=0.9)
        cax = plt.axes([0.925, 0.1, 0.025, 0.8])

    plt.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, jod_max), cmap=cmap), cax=cax, cmap=cmap)

    plt.savefig(fname, bbox_inches='tight')
    plt.close(fig)


def main():
    """The cvvdp-plot-distogram command."""
    parser = argparse.ArgumentParser(
        prog="cvvdp-plot-distogram",
        description="Draw a distogram from cvvdp-halide --distogram's <test name>_distogram.json.")
    parser.add_argument("json", type=Path, help="the _distogram.json file cvvdp-halide --distogram saved")
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="the image to save (default: the JSON's name with .png)")
    parser.add_argument("--jod-max", type=float, default=None,
                        help="the JODs lost at the top of the colour scale (default: the largest "
                             "difference in any channel; pycvvdp's -g uses 10)")
    args = parser.parse_args()
    try:
        output = plot_distogram(args.json, args.output, args.jod_max)
    except (OSError, ValueError, KeyError, RuntimeError) as e:
        print(f"cvvdp-plot-distogram: {e}", file=sys.stderr)
        return 1
    print(f"Distogram: {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
