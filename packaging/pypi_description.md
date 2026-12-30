# cvvdp-halide

[ColorVideoVDP](https://github.com/gfxdisp/ColorVideoVDP), a full-reference image and video
quality metric, ported to [Halide](https://halide-lang.org/). It predicts how visible the
differences between a test and a reference are, in JOD units (just-objectionable differences;
10 means no visible difference), with the same scores as pycvvdp, the PyTorch version.
ColorVideoVDP 0.5.8 (the default, the standardised version) and 0.6.0. It runs on the CPU or a
GPU: CUDA (NVIDIA), Vulkan or OpenCL.

The package has the `cvvdp-halide` program, the library and its Python interface, and
`cvvdp-plot-distogram`:

```bash
pip install cvvdp-halide
cvvdp-halide -t test.mp4 -r ref.mp4
cvvdp-halide -t test.mp4 -r ref.mp4 --metric 0.6.0 --device cuda
```

```python
import cvvdp_halide
jod = cvvdp_halide.predict_files("test.mp4", "ref.mp4")
```

Wheels are for Windows (x86-64) and Linux (x86-64, glibc 2.28 or newer). For macOS, and for
the documentation, see [github.com/gfxdisp/ColorVideoVDP-halide](https://github.com/gfxdisp/ColorVideoVDP-halide).
