# Timings

Time to compute ColorVideoVDP 0.6.0 on a 50-frame video pair (the road video, 25 fps) at 720p,
1080p, 1440p and 2160p: the official PyTorch code against cvvdp-halide, on the same machine.
Only the metric is timed: both programs start from decoded YUV frames in memory. Each point is
the mean of several runs, after a warm-up run.

Measured with `run_benchmarks.py`; `plot_timing.py` draws the plots. The plots are in
[`plots/`](plots/).

## GPU: NVIDIA H100 PCIe

Linux (Lambda cloud machine); cvvdp-halide built for compute capability 9.0.

![Processing time against frame resolution on an NVIDIA H100 PCIe](plots/timingH100.svg)

| Resolution | PyTorch | Halide | Speed-up |
|------------|--------:|-------:|---------:|
| 720p       | 0.58 s  | 0.10 s | 5.8×     |
| 1080p      | 1.04 s  | 0.16 s | 6.5×     |
| 1440p      | 1.53 s  | 0.25 s | 6.1×     |
| 2160p      | 3.88 s  | 0.49 s | 7.9×     |

## GPU: NVIDIA A10

Linux (Lambda cloud machine); cvvdp-halide built for compute capability 8.6.

![Processing time against frame resolution on an NVIDIA A10](plots/timingA10.svg)

| Resolution | PyTorch | Halide | Speed-up |
|------------|--------:|-------:|---------:|
| 720p       | 0.73 s  | 0.12 s | 6.0×     |
| 1080p      | 1.56 s  | 0.24 s | 6.5×     |
| 1440p      | 2.76 s  | 0.41 s | 6.6×     |
| 2160p      | 6.18 s  | 0.88 s | 7.0×     |

## GPU: NVIDIA GeForce GTX 1070

Windows 10; cvvdp-halide built for compute capability 6.1.

![Processing time against frame resolution on an NVIDIA GeForce GTX 1070](plots/timing1070.svg)

| Resolution | PyTorch | Halide | Speed-up |
|------------|--------:|-------:|---------:|
| 720p       | 2.93 s  | 0.37 s | 7.9×     |
| 1080p      | 6.50 s  | 0.78 s | 8.3×     |
| 1440p      | 11.58 s | 1.33 s | 8.7×     |
| 2160p      | 26.60 s | 3.02 s | 8.8×     |

## CPU only: Intel Xeon Platinum 8358 (30 vCPUs)

Linux (the A10's Lambda cloud machine); both programs on the CPU (`--device cpu`).

![Processing time against frame resolution on an Intel Xeon Platinum 8358 CPU](plots/timingIntelXeonPlatinum8358.svg)

| Resolution | PyTorch  | Halide  | Speed-up |
|------------|---------:|--------:|---------:|
| 720p       | 13.49 s  | 1.37 s  | 9.8×     |
| 1080p      | 35.01 s  | 2.70 s  | 13.0×    |
| 1440p      | 74.70 s  | 5.62 s  | 13.3×    |
| 2160p      | 177.57 s | 11.34 s | 15.7×    |
