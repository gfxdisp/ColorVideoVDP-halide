# v0.6.0 (30/12/2026)
Initial release.
* ColorVideoVDP versions 0.5.8 (the default, as the standardised version) and 0.6.0, with the same JOD scores as pycvvdp (the PyTorch version, [gfxdisp/ColorVideoVDP](https://github.com/gfxdisp/ColorVideoVDP))
* Runs on the CPU or a GPU: CUDA (NVIDIA, compute capability 6.1 or newer), Metal (macOS), Vulkan or OpenCL; `--device auto` picks the first that works
* `cvvdp-halide` command-line program: images (`.png`, `.jpg`, `.exr`), video files and image sequences, several test/reference pairs in one run, wildcards, `--temp-resample`, `--full-screen-resize`, CSV results and per-frame quality
* Heatmaps (`--heatmap`) and distograms (`--distogram`, drawn with `cvvdp-plot-distogram`)
* Display models and colour spaces from `display_models.json` and `color_spaces.json`, with your own added through `--config-paths`
* Y'CbCr video read with its own range (limited or full) and matrix (BT.709, BT.2020 or BT.601)
* C library (`libcvvdp`, header `cvvdp.h`) with a `cvvdp.pc` file for pkg-config
* Python package `cvvdp_halide`: `predict`, `Session`, `predict_files`, `CLISession` and `plot_distogram`
* FFmpeg filter `cvvdp` in `ffmpeg_integration/`, added to an FFmpeg source tree with `apply.py` and built with `--enable-libcvvdp`
