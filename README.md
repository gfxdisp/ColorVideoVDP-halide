# ColorVideoVDP-halide

A port of [ColorVideoVDP](https://github.com/gfxdisp/ColorVideoVDP) to [Halide](https://halide-lang.org/).
ColorVideoVDP is a full-reference metric of image and video quality. It predicts how visible the
differences between a test and a reference video are, in JOD units (just-objectionable differences;
10 means no visible difference). This port is a single command-line program, `cvvdp_halide`, that
gives the same JOD scores as the official PyTorch code (model versions 0.5.6 and 0.6.0). It runs on
the CPU or on an NVIDIA GPU.

## Performance

![Processing time against frame resolution](timingH100.png)

*Time to compute ColorVideoVDP 0.6.0 on a 50-frame video pair (the road video, 25 fps) at 720p,
1080p, 1440p and 2160p, on an NVIDIA H100 PCIe (Linux, a Lambda cloud machine; cvvdp_halide built
for its compute capability, 9.0). Each point is the mean of 5 runs, after a warm-up run. Only the
metric is timed: both programs start from decoded YUV frames in memory. Measured with
`tests/run_benchmarks.py`.*

| Resolution | PyTorch | Halide | Speed-up |
|------------|--------:|-------:|---------:|
| 720p       | 0.60 s  | 0.35 s | 1.7×     |
| 1080p      | 1.08 s  | 0.45 s | 2.4×     |
| 1440p      | 1.65 s  | 0.55 s | 3.0×     |
| 2160p      | 3.94 s  | 0.87 s | 4.5×     |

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
cmake --build --preset release --parallel
```

The program is `build\Release\cvvdp_halide.exe`. vcpkg copies the DLLs it needs next to it.
`--parallel` lets MSBuild build several pipelines at once, up to the number of CPU cores (without
it, it builds them one at a time).

**The first build is slow.** Halide compiles every pipeline ahead of time, for both 8-bit and
16-bit input. The CPU pipelines take a few minutes each, and the CUDA ones take much longer (40
minutes or more each). Later builds only rebuild the pipelines when
`src/generators/cvvdp_generator.cpp` changes.

### Build options

Pass these to the configure step, e.g. `cmake --preset windows -DCVVDP_CUDA=OFF`:

| Option               | Default | What it does |
|----------------------|---------|--------------|
| `CVVDP_CUDA`         | `ON`    | Also build the CUDA versions of the video pipelines. `OFF` gives a CPU-only program and a much shorter build. |
| `CVVDP_CUDA_CAPABILITY` | `auto` | The NVIDIA compute capability the CUDA pipelines are built for, e.g. `61` (GTX 10-series), `86` (A10, RTX 30-series), `90` (H100). `auto` uses this machine's GPU, or `61` if it has none. The program runs on GPUs of that capability or newer only. |
| `CVVDP_VULKAN`       | `OFF`   | Also build Vulkan versions of the video pipelines (experimental), for any GPU with a Vulkan 1.3 driver, e.g. AMD or Intel. Run them with `--device vulkan`; `auto` tries CUDA first. |
| `CVVDP_HEATMAP`      | `ON`    | Build the heatmap pipelines, for `--heatmap` (on the CPU and every GPU API that's on). `OFF` gives a shorter build, and `--heatmap` is then an error. |
| `CVVDP_PROFILE`      | `OFF`   | Build the video pipelines with Halide's profiler, which prints where the time goes when the program exits. |

### Troubleshooting

- **The build fails with `MSB8066` (“batch label VCEnd”).** This usually means the temporary
  folder's drive is full: the Halide generators write large temporary files. Free some space on it,
  or set `TEMP` and `TMP` to a folder on a drive with more room before building.

## Building on Linux

Tested on **Ubuntu 24.04**. Other distributions need the same packages, under their own names.

### 1. Requirements

- **GCC**, **make** and **CMake 3.28 or newer** (Ubuntu 24.04's CMake is 3.28).
- **FFmpeg**, **libpng** and **libjpeg** development packages, found with **pkg-config**.
- **Halide 22.1.0** (or a newer 22.x), installed with pip, so also **Python 3** and **pip**.
- For the GPU version, an NVIDIA GPU and its driver, as on Windows. The CUDA toolkit is *not*
  needed.

### 2. Install the packages

```bash
sudo apt update
sudo apt install -y build-essential cmake pkg-config python3-pip \
    libavformat-dev libavcodec-dev libavutil-dev libswscale-dev libpng-dev libjpeg-dev
```

`build-essential` is the compiler and make; the `-dev` packages are the libraries the program is
built with: FFmpeg (to read and write videos), libpng and libjpeg (images). Packages that are
already installed are left as they are.

### 3. Install Halide 22

Install the Halide pip package into a folder of its own:

```bash
python3 -m pip install --target ~/libs/halide-22 halide==22.1.0
```

This puts Halide in `~/libs/halide-22/halide`. (Ubuntu 24.04 doesn't let pip install into the
system's Python, but installing into a folder with `--target` is allowed.)

### 4. Tell CMake where it is

The `linux` preset reads `HALIDE_ROOT`, as the Windows one does. Add it to `~/.bashrc`, which
every new terminal runs, so it's set from now on (the Linux equivalent of `setx`), and run it in
this terminal too:

```bash
echo 'export HALIDE_ROOT=$HOME/libs/halide-22/halide' >> ~/.bashrc
source ~/.bashrc
```

### 5. Build

```bash
git clone https://github.com/gfxdisp/ColorVideoVDP-halide.git
cd ColorVideoVDP-halide
cmake --preset linux
cmake --build --preset linux-release --parallel $(nproc)
```

The program is `build-linux/cvvdp_halide`. `$(nproc)` is the number of CPU cores, so that many
build steps run at once. The [build options](#build-options) are the same as on Windows, e.g.
`cmake --preset linux -DCVVDP_HEATMAP=OFF`.

**The first build is slow**, as on Windows: each pipeline is built on a single core, so more
cores only let more pipelines build side by side. On a 30-core cloud machine it took about 2
hours, most of it for the last CUDA pipeline (`cvvdp_frame_heatmap_cuda`, ~1 hour more than the
others); `-DCVVDP_HEATMAP=OFF` leaves it out.

Run it as on Windows, with `/` in paths:

```bash
build-linux/cvvdp_halide -t videos/ferris-nearest-bicubic.mp4 -r videos/ferris-ref.mp4
```

Heatmap videos are encoded with libx264 on Linux: Ubuntu's FFmpeg has no OpenH264, which the
Windows build uses.

### Troubleshooting

- **`Could not find a package configuration file provided by "Halide"`.** `HALIDE_ROOT` isn't set
  in this terminal: check with `echo $HALIDE_ROOT`, and run `source ~/.bashrc` if it's empty. Then
  delete `build-linux` (it remembers that Halide wasn't found) and run `cmake --preset linux` again.
- **`--device vulkan` is very slow (slower than the CPU).** Vulkan isn't using the NVIDIA GPU but
  lavapipe, Mesa's Vulkan on the CPU, because the NVIDIA driver is installed without its Vulkan
  part. That's common on servers and cloud machines, whose drivers are often set up for CUDA only.
  Check with `ls /usr/share/vulkan/icd.d/`: there should be an `nvidia_icd.json`. If there isn't,
  install the driver's graphics library, in the same version as the driver (`nvidia-smi` shows
  it), e.g. for 580: `sudo apt install libnvidia-gl-580-server` (or `libnvidia-gl-580` for the
  desktop driver).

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
