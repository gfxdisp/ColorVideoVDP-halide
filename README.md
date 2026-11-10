# ColorVideoVDP-halide

A port of [ColorVideoVDP](https://github.com/gfxdisp/ColorVideoVDP) to [Halide](https://halide-lang.org/).
ColorVideoVDP is a full-reference metric of image and video quality. It predicts how visible the
differences between a test and a reference video are, in JOD units (just-objectionable differences;
10 means no visible difference). This port is a single command-line program, `cvvdp_halide`, that
gives the same JOD scores as the official PyTorch code (model versions 0.5.6 and 0.6.0). It runs on
the CPU or on an NVIDIA GPU.

## Performance

![Processing time against frame resolution](timing.png)

*Time to compute ColorVideoVDP 0.6.0 on a 50-frame video pair (the road video, 25 fps) at 720p,
1080p, 1440p and 2160p, on an NVIDIA GTX 1070. Each point is the mean of 5 runs, after a warm-up
run. Only the metric is timed: both programs start from decoded YUV frames in memory. Measured with
`tests/run_benchmarks.py`.*

| Resolution | PyTorch | Halide | Speed-up |
|------------|--------:|-------:|---------:|
| 720p       | 2.85 s  | 0.96 s | 3.0×     |
| 1080p      | 6.21 s  | 1.66 s | 3.7×     |
| 1440p      | 11.29 s | 2.66 s | 4.2×     |
| 2160p      | 25.30 s | 5.37 s | 4.7×     |

## Building on Windows

### 1. Requirements

- **Visual Studio 2026** with the *Desktop development with C++* workload.
- **CMake 3.28 or newer.** The one installed with Visual Studio works, and so does the one vcpkg
  downloads.
- **vcpkg**, for FFmpeg, libpng and libjpeg-turbo.
- **Halide 22.1.0** (or a newer 22.x).
- **Python 3.12**, only for installing Halide with pip.
- For the GPU version, an **NVIDIA GPU** of compute capability 6.1 or newer (GTX 10-series or
  later) and its driver. The CUDA toolkit is *not* needed: Halide generates the GPU code itself.

Run all the commands below in the **x64 Native Tools Command Prompt for VS 2026**.

### 2. Install vcpkg and the libraries

Pick a folder for your libraries. The examples below use `C:\libs`.

```bat
cd C:\libs
git clone https://github.com/microsoft/vcpkg.git
vcpkg\bootstrap-vcpkg.bat
vcpkg\vcpkg install ffmpeg[openh264]:x64-windows libpng:x64-windows libjpeg-turbo:x64-windows
```

FFmpeg is used to read videos, and OpenH264 to write video heatmaps. Building FFmpeg takes a while.

> **Note:** Visual Studio comes with its own copy of vcpkg (in `VC\vcpkg` in its install folder),
> but that copy can't be used here: it only installs libraries for projects with a `vcpkg.json`
> file, and the `vcpkg install` command above fails with it. Use a separate clone, as above.

### 3. Install Halide 22

Install the Halide pip package into a folder of its own:

```bat
py -3.12 -m pip install --target C:\libs\halide-22 halide==22.1.0
```

This puts Halide (including its CMake files) in `C:\libs\halide-22\halide`.

### 4. Tell CMake where they are

The CMake preset reads two environment variables:

| Variable           | Points to                                      |
|--------------------|------------------------------------------------|
| `CVVDP_VCPKG_ROOT` | the vcpkg folder from step 2 (e.g. `C:\libs\vcpkg`) |
| `HALIDE_ROOT`      | the Halide folder that contains `lib\cmake\Halide` (e.g. `C:\libs\halide-22\halide`) |

Set them once with `setx`, then open a new command prompt so they take effect:

```bat
setx CVVDP_VCPKG_ROOT C:\libs\vcpkg
setx HALIDE_ROOT C:\libs\halide-22\halide
```

(The usual name, `VCPKG_ROOT`, isn't used because the Visual Studio command prompt sets it to
Visual Studio's own vcpkg, replacing your value.)

### 5. Build

From the repository folder:

```bat
git clone https://github.com/gfxdisp/ColorVideoVDP-halide.git
cd ColorVideoVDP-halide
cmake --preset windows
cmake --build --preset release
```

The program is `build\Release\cvvdp_halide.exe`. vcpkg copies the DLLs it needs next to it.

**The first build is slow.** Halide compiles every pipeline ahead of time, for both 8-bit and
16-bit input. The CPU pipelines take a few minutes each, and the CUDA ones take much longer (40
minutes or more each). Later builds only rebuild the pipelines when
`src/generators/cvvdp_generator.cpp` changes.

### Build options

Pass these to the configure step, e.g. `cmake --preset windows -DCVVDP_CUDA=OFF`:

| Option               | Default | What it does |
|----------------------|---------|--------------|
| `CVVDP_CUDA`         | `ON`    | Also build the CUDA versions of the video pipelines. `OFF` gives a CPU-only program and a much shorter build. |
| `CVVDP_VULKAN`       | `OFF`   | Also build Vulkan versions of the video pipelines (experimental), for any GPU with a Vulkan 1.3 driver, e.g. AMD or Intel. Run them with `--device vulkan`; `auto` tries CUDA first. |
| `CVVDP_HEATMAP`      | `ON`    | Build the heatmap pipelines, for `--heatmap` (on the CPU and every GPU API that's on). `OFF` gives a shorter build, and `--heatmap` is then an error. |
| `CVVDP_PROFILE`      | `OFF`   | Build the video pipelines with Halide's profiler, which prints where the time goes when the program exits. |

### Troubleshooting

- **The build fails with `MSB8066` (“batch label VCEnd”).** This usually means the temporary
  folder's drive is full: the Halide generators write large temporary files. Free some space on it,
  or set `TEMP` and `TMP` to a folder on a drive with more room before building.

## Usage

```
cvvdp_halide -t <test file>... -r <reference file>... [options]
```

Each pair is two images (`.png`, `.jpg`) or two videos (anything FFmpeg can read).
`cvvdp_halide --help` lists every option.

Compare two images:

```bat
cvvdp_halide -t images/blurry_parrot.png -r images/parrot.jpg
```

Compare two videos with model version 0.6.0, on the GPU:

```bat
cvvdp_halide -t videos/road-test-1080p.mkv -r videos/road-ref-1080p.mkv --version 0.6.0 --device cuda
```

Choose the display model (`-d ?` lists them):

```bat
cvvdp_halide -t test.mp4 -r ref.mp4 -d standard_hdr_pq
```

Save a heatmap of where the differences are (`raw`, `threshold` or `supra-threshold`). It is a
`.png` for images and an `.mp4` for videos, saved in the `-o` folder:

```bat
cvvdp_halide -t test.mp4 -r ref.mp4 --heatmap threshold -o results
```

Compare several pairs at once, and write the JODs to a CSV file:

```bat
cvvdp_halide -t a.mp4 b.mp4 c.mp4 -r ref.mp4 --result jods.csv
```

Other useful options:

| Option | What it does |
|--------|--------------|
| `-q`, `--quiet` | Print only each pair's JOD. |
| `-g`, `--distogram` | Save each frame's quality per band and channel as JSON. |
| `--frames first:step:last` | Image sequences only: compare these frames, e.g. `0:2:20` for frames 0, 2, 4 … 20, or `5:` for frame 5 onwards. |
| `--fps FPS` | Use this frame rate instead of the videos' own. |
| `--temp-resample [MAX]` | Compare videos that have different frame rates. |
| `-f`, `--full-screen-resize F` | Scale both videos to the display's resolution (`bilinear`, `bicubic`, `nearest` or `area`). |
| `--pix-per-deg PPD` | Use this many pixels per degree instead of the display's. |
| `-i`, `--interactive` | Read one command line at a time from the input, so the program only starts up once. |
| `--verbose` | Print where the time goes. |

## License

MIT; see [LICENSE](LICENSE).
