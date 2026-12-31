# ColorVideoVDP-halide

A port of [ColorVideoVDP](https://github.com/gfxdisp/ColorVideoVDP) to [Halide](https://halide-lang.org/).
ColorVideoVDP is a full-reference metric of image and video quality. It predicts how visible the
differences between a test and a reference video are, in JOD units (just-objectionable differences;
10 means no visible difference). This port is a single command-line program, `cvvdp-halide`, that
gives the same JOD scores as pycvvdp, the PyTorch version
([gfxdisp/ColorVideoVDP](https://github.com/gfxdisp/ColorVideoVDP), versions 0.5.8 and
0.6.0). It runs on the CPU or on an NVIDIA GPU.

The default version is **0.5.8**, the standardised one; 0.6.0 is used when asked for
(`--metric 0.6.0` for the program, `version="0.6.0"` in Python, `version=0.6.0` in the FFmpeg
filter).

## Performance

<table>
<tr>
<th>GPU: NVIDIA H100 PCIe</th>
<th>CPU only: Intel Xeon Platinum 8358 (30 vCPUs)</th>
</tr>
<tr>
<td><img src="timing/plots/timingH100.svg" alt="Processing time against frame resolution on an NVIDIA H100 GPU"></td>
<td><img src="timing/plots/timingIntelXeonPlatinum8358.svg" alt="Processing time against frame resolution on an Intel Xeon Platinum 8358 CPU"></td>
</tr>
<tr>
<td>

| Resolution | PyTorch | Halide | Speed-up |
|------------|--------:|-------:|---------:|
| 720p       | 0.58 s  | 0.10 s | 5.8×     |
| 1080p      | 1.04 s  | 0.16 s | 6.5×     |
| 1440p      | 1.53 s  | 0.25 s | 6.1×     |
| 2160p      | 3.88 s  | 0.49 s | 7.9×     |

</td>
<td>

| Resolution | PyTorch  | Halide  | Speed-up |
|------------|---------:|--------:|---------:|
| 720p       | 13.49 s  | 1.37 s  | 9.8×     |
| 1080p      | 35.01 s  | 2.70 s  | 13.0×    |
| 1440p      | 74.70 s  | 5.62 s  | 13.3×    |
| 2160p      | 177.57 s | 11.34 s | 15.7×    |

</td>
</tr>
</table>

*Time to compute ColorVideoVDP 0.6.0 on a 50-frame video pair (the road video, 25 fps) at 720p,
1080p, 1440p and 2160p, on Linux (Lambda cloud machines). **Left, GPU:** both programs on an NVIDIA
H100 PCIe (cvvdp-halide built for its compute capability, 9.0); mean of 5 runs. **Right, CPU only:**
both programs on the CPU (`--device cpu`), an Intel Xeon Platinum 8358 with 30 vCPUs; mean of 3
runs. Each after a warm-up run. Only the metric is timed: both programs start from decoded YUV
frames in memory. Measured with `timing/run_benchmarks.py` (its test videos aren't in this
repository); more machines' plots are in [`timing/plots/`](timing/plots/).*

## Installing without building

Ready-built versions, all with heatmaps, are available for:
- **Windows** (x64), with CUDA, Vulkan and OpenCL;
- **Linux** (x86-64 with AVX2, glibc 2.28 or newer, e.g. Ubuntu 20.04 on, RHEL 8 on), with CUDA,
  Vulkan and OpenCL;
- **macOS 13 or newer on Apple Silicon** (M1 on), with Metal.

For now they are test releases, on TestPyPI.

**With Python (pip).** The `cvvdp-halide` program, the library and its Python interface, and
distogram plots (`cvvdp-plot-distogram`); pip also installs matplotlib for the plots:

```bash
pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ cvvdp-halide==0.6.0
cvvdp-halide -t test.mp4 -r ref.mp4
```

To have only the commands, kept apart from your other Python packages, use
`pipx install` (or `uv tool install`) with the same arguments.

**Without Python (a download).** A zip (Windows) or .tar.gz (Linux, macOS), on the
[GitHub release](https://github.com/gfxdisp/ColorVideoVDP-halide/releases) page, with the
`cvvdp-halide` program, the library (`cvvdp.dll`, `libcvvdp.so` or `libcvvdp.dylib`), its header
`cvvdp.h` for C and C++ programs, and the parameter and display files. Unpack it anywhere and run `cvvdp-halide` from
that folder; nothing else needs installing. Everything but the Python interface and the
distogram plots (`--distogram` still saves the distogram data). On macOS, the program isn't
signed with an Apple developer certificate, so macOS blocks it until it's allowed once: run
`xattr -dr com.apple.quarantine cvvdp-halide-<version>-macos-arm64` on the unpacked folder.

Both include an LGPL build of FFmpeg, used by the program to read video files; its licence is
in the package as `LICENSE.ffmpeg`.

## Building on Linux

Tested on **Ubuntu 24.04**. Other distributions need the same packages, under their own names.

On Linux the build uses the distribution's own packages wherever they're recent enough: the
compiler, CMake, Python, FFmpeg, libpng and libjpeg all come from `apt`. Only Halide 22, which
Ubuntu doesn't have, comes from pip, into a venv in the repository folder.

### 1. Requirements

- **GCC**, **make** and **CMake 3.28 or newer** (Ubuntu 24.04's CMake is 3.28).
- **FFmpeg** 6 or newer, **libpng** and **libjpeg** development
  packages, found with **pkg-config**.
- **Python 3.12 or newer** with `venv` (Ubuntu 24.04's Python is 3.12), for Halide 22.1.0.
- For the GPU version, an **NVIDIA GPU** of compute capability 6.1 or newer (GTX 10-series or
  later) and its driver. The CUDA toolkit is *not* needed: Halide generates the GPU code itself.

### 2. Install the packages

```bash
sudo apt update
sudo apt install -y build-essential cmake pkg-config python3-venv \
    libavformat-dev libavcodec-dev libavutil-dev libswscale-dev libpng-dev libjpeg-dev \
    libopenexr-dev
```

`build-essential` is the compiler and make; `python3-venv` lets Python make venvs; the `-dev`
packages are the libraries the program is built with: FFmpeg (to read videos, and write video
heatmaps with its MPEG-4 encoder), libpng and libjpeg (images), OpenEXR (`.exr` images). Packages that are already
installed are left as they are.

### 3. Get the code and make the venv

```bash
git clone https://github.com/gfxdisp/ColorVideoVDP-halide.git
cd ColorVideoVDP-halide
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

This makes a venv in `.venv` in the repository folder, with Ubuntu's Python, and installs Halide
into it (on Linux, `requirements.txt` installs only Halide; CMake is the system's). The build
finds Halide there by itself, so the venv doesn't need to be activated.

### 4. Build

From the repository folder:

```bash
cmake --preset linux
cmake --build --preset linux-release --parallel $(nproc)
```

The program is `build-linux/cvvdp-halide`. `$(nproc)` is the number of CPU cores, so that many
build steps run at once. The [build options](#build-options) go on the configure step, e.g.
`cmake --preset linux -DCVVDP_HEATMAP=OFF`.

**The first build is slow.** Halide compiles every pipeline ahead of time, each on a single core,
so more cores only let more pipelines build side by side. On a 30-core cloud machine it took about 2
hours, most of it for the last CUDA pipeline (`cvvdp_frame_heatmap_cuda`, ~1 hour more than the
others); `-DCVVDP_HEATMAP=OFF` leaves it out.

Run it:

```bash
build-linux/cvvdp-halide -t images/blurry_parrot.png -r images/parrot.jpg
```

### 5. Install (optional)

To copy the program, library, header and data files into the usual folders, e.g. under `/usr/local`:

```bash
sudo cmake --install build-linux --prefix /usr/local
```

That gives `bin/cvvdp-halide`, `lib/libcvvdp.so`, `include/cvvdp.h` and, in
`share/cvvdp-halide/`, the parameter and display files (`cvvdp_parameters*.json`,
`display_models.json`, `color_spaces.json`), which the library finds there by itself.
It also gives `lib/pkgconfig/cvvdp.pc`, for building other programs against the library with
pkg-config, e.g. `cc my_tool.c $(pkg-config --cflags --libs cvvdp)`. pkg-config looks in
`/usr/local/lib/pkgconfig`; for another prefix, add its `lib/pkgconfig` to `PKG_CONFIG_PATH`.

### Troubleshooting

- **`No Python venv at …` or `The venv … has no halide package`.** Make the venv and install the
  requirements, as in step 3.
- **`--device vulkan` is very slow (slower than the CPU).** Vulkan isn't using the NVIDIA GPU but
  lavapipe, Mesa's Vulkan on the CPU, because the NVIDIA driver is installed without its Vulkan
  part. That's common on servers and cloud machines, whose drivers are often set up for CUDA only.
  Check with `ls /usr/share/vulkan/icd.d/`: there should be an `nvidia_icd.json`. If there isn't,
  install the driver's graphics library, in the same version as the driver (`nvidia-smi` shows
  it), e.g. for 580: `sudo apt install libnvidia-gl-580-server` (or `libnvidia-gl-580` for the
  desktop driver).

## Building on Windows

### 1. Requirements

- **Visual Studio 2026** with the *Desktop development with C++* workload.
- **Git**.
- **Python 3.12 or newer**, for the project's Python venv, with Halide 22.1.0 and CMake installed
  in it (see `requirements.txt`).

Everything else is set up inside the repository folder: the venv in `.venv`, and
[vcpkg](https://vcpkg.io/), which builds the C libraries the program uses (FFmpeg, libpng,
libjpeg-turbo; see `vcpkg.json`), in `.vcpkg`.
- For the GPU version, an **NVIDIA GPU** of compute capability 6.1 or newer (GTX 10-series or
  later) and its driver. The CUDA toolkit is *not* needed: Halide generates the GPU code itself.

Run all the commands below in the **x64 Native Tools Command Prompt for VS 2026**.

### 2. Install Python

If you don't have Python 3.12 or newer, install it, e.g. with winget (or the installer from
[python.org](https://www.python.org/downloads/windows/)):

```bat
winget install Python.Python.3.12
```

Open a new command prompt afterwards, so it finds `py` (the Python launcher, which comes with it).

### 3. Get the code, vcpkg and the venv

```bat
git clone https://github.com/gfxdisp/ColorVideoVDP-halide.git
cd ColorVideoVDP-halide
git clone https://github.com/microsoft/vcpkg .vcpkg
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

- **vcpkg** goes into `.vcpkg` in the repository folder. The build uses it to install the C
  libraries listed in `vcpkg.json`, at the versions fixed there (and downloads the vcpkg program
  itself the first time); you don't install them yourself.
- **The venv** goes into `.venv`, with Python 3.12 (`py -3.13` etc. for a newer one you have),
  and Halide and CMake installed into it. The build finds Halide there by itself.
- **Activating the venv** makes `cmake` mean the venv's CMake. Do it again (the last line) in each
  new command prompt you build in.

Both folders are ignored by git.

### 4. Build

From the repository folder, with the venv active:

```bat
cmake --preset windows
cmake --build --preset release --parallel
```

The program is `build-win\\Release\\cvvdp-halide.exe`. vcpkg copies the DLLs it needs next to it.
`--parallel` lets MSBuild build several pipelines at once, up to the number of CPU cores (without
it, it builds them one at a time).

**The first configure (`cmake --preset windows`) is slow**: vcpkg builds FFmpeg, libpng,
libjpeg-turbo and OpenEXR, which takes a while. It keeps a copy in its cache (in `%LOCALAPPDATA%\vcpkg`), so other build folders, and later
clones, reuse them instead of building them again.

> **Licence note:** vcpkg builds FFmpeg without any GPL parts (no libx264: video heatmaps are
> written with FFmpeg's own MPEG-4 encoder), so its DLLs are LGPL. This project's own code is
> MIT; the `cvvdp` library doesn't use FFmpeg at all.

**The first build is slow too.** Halide compiles every pipeline ahead of time, for 8-bit and
16-bit input (and for RGB, float16 and float32 input too). The CPU pipelines take a few minutes each, and the CUDA ones take much longer (40
minutes or more each). Later builds only rebuild the pipelines when the generators
(`src/generators/`) change.

### Troubleshooting

- **`'cmake' is not recognized`.** The venv isn't active in this command prompt: run
  `.venv\Scripts\activate` in the repository folder.
- **`No Python venv at …` or `The venv … has no halide package`.** Make the venv and install the
  requirements, as in step 3.
- **`No vcpkg at …`.** Clone vcpkg into `.vcpkg`, as in step 3.
- **The build fails with `MSB8066` (“batch label VCEnd”).** This usually means the temporary
  folder's drive is full: the Halide generators write large temporary files. Free some space on it,
  or set `TEMP` and `TMP` to a folder on a drive with more room before building.

## Building on macOS

The packages come from [Homebrew](https://brew.sh/), and Halide 22 from pip, into a venv in the
repository folder. A macOS build has the CPU and **Metal** (the Mac's GPU)
versions of the pipelines; CUDA is off by default.

### 1. Install the tools and packages

```bash
xcode-select --install
brew install cmake pkg-config ffmpeg libpng jpeg-turbo openexr python@3.12
```

`xcode-select --install` installs Apple's compiler (skip it if it says it's already installed).
Homebrew itself is installed as [brew.sh](https://brew.sh/) says.

### 2. Get the code and make the venv

```bash
git clone https://github.com/gfxdisp/ColorVideoVDP-halide.git
cd ColorVideoVDP-halide
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 3. Build

```bash
cmake --preset macos
cmake --build --preset macos-release --parallel $(sysctl -n hw.ncpu)
```

The program is `build-macos/cvvdp-halide`. The [build options](#build-options) go on the configure
step, e.g. `cmake --preset macos -DCVVDP_HEATMAP=OFF`. Videos run on the GPU
through Metal by default (`--device metal`); `--device cpu` runs them on the CPU.

To install: `cmake --install build-macos --prefix <folder>` gives `bin/`, `lib/`
(`libcvvdp.dylib`), `include/`, `share/cvvdp-halide/` (the JSON files) and `lib/pkgconfig/cvvdp.pc`.

### Known issue: `nearest` resizing on Metal

With `--full-screen-resize nearest` and videos of a different size from the display, Metal's
JOD can differ from pycvvdp's by more than the tests allow. In the full comparison
(`tests/compare_jod.py`) on a Mac, only the two `cli-resize-nearest-different_sizes-standard_fhd`
cases failed, for 0.5.8 and 0.6.0. The same cases pass with CUDA and on the CPU on Linux and
Windows, and the other resize filters pass on Metal.

The likely cause, not yet confirmed, is that Apple's Metal compiler uses fast, slightly
approximate division by default. Nearest resizing picks each source pixel as
`floor(output position × input size / output size)`. When that product should land exactly on a
whole number, a division a little too small drops it to the pixel before, so a few rows or
columns come from the neighbouring pixel. The other filters blend neighbouring pixels, so the
same tiny error makes no visible difference. If the cause is confirmed, the fix is to work out
the step size on the CPU and pass it to the GPU pipelines, which needs them regenerated.

Until then, use another filter on Metal, or `--device cpu`. The CPU pipelines don't use Metal's
division, so they should match, but that hasn't been checked on a Mac yet. To check, run:
`.venv/bin/python tests/compare_jod.py build-macos/cvvdp-halide --device cpu --only nearest-different_sizes`.

## Build options

Pass these to the configure step on any system, e.g. `cmake --preset linux -DCVVDP_CUDA=OFF`
(or `--preset windows`, `--preset macos`):

| Option               | Default | What it does |
|----------------------|---------|--------------|
| `CVVDP_CUDA`         | `ON` (`OFF` on macOS) | Also build the CUDA versions of the video pipelines, for NVIDIA GPUs of compute capability 6.1 (GTX 10-series) or newer. `OFF` gives a CPU-only program and a much shorter build. |
| `CVVDP_METAL`        | `ON` on macOS, else `OFF` | Also build the Metal versions of the video pipelines, for the Mac's GPU (macOS only). Run them with `--device metal`. |
| `CVVDP_VULKAN`       | `OFF`   | Also build Vulkan versions of the video pipelines (experimental), for any GPU with a Vulkan 1.3 driver, e.g. AMD or Intel. Run them with `--device vulkan`; `auto` tries CUDA first. |
| `CVVDP_OPENCL`       | `OFF`   | Also build OpenCL versions of the video pipelines (experimental), for GPUs whose OpenCL driver has float16 (`cl_khr_fp16`), e.g. most AMD and Intel GPUs, but not NVIDIA's. Run them with `--device opencl`; `auto` tries them last. |
| `CVVDP_HEATMAP`      | `ON`    | Build the heatmap pipelines, for `--heatmap` (on the CPU and every GPU API that's on). `OFF` gives a shorter build, and `--heatmap` is then an error. |
| `CVVDP_PROFILE`      | `OFF`   | Build the video pipelines with Halide's profiler, which prints where the time goes when the program exits. |

## Usage

```
cvvdp-halide -t <test file>... -r <reference file>... [options]
cvvdp-halide -i      (read command lines from the input, one per line)
```

Each pair is two images (`.png`, `.jpg`, `.exr`) or two videos: video files (anything FFmpeg can
read, Y'CbCr or RGB) or image sequences, in any mix. OpenEXR images hold linear values in cd/m^2,
as pycvvdp reads them: compare them on a display with a linear EOTF, e.g.
`-d standard_hdr_linear`. A one-frame video is scored as an image, as
pycvvdp does. `cvvdp-halide --help` lists every option; they're all described
[below](#all-options).

Y'CbCr videos are read with the range and matrix their file gives: limited range (the usual) or
full range (FFmpeg's `pc` range and `yuvj` formats), and the BT.709, BT.2020 or BT.601 matrix
(FFmpeg's `bt470bg` and `smpte170m`); a video that doesn't say is read as limited-range BT.709.
pycvvdp reads every video as limited range, and BT.601 as BT.709, so for full-range or BT.601
videos its JOD differs from ours.

For each pair it prints where it ran, the metric's set-up (in pycvvdp's format), the result
and the time taken; e.g. for the example images in `images/`:

```
Device: cpu
ColorVideoVDP v0.5.8, 75.4 [pix/deg], Lpeak=200, Lblack=0.5979 [cd/m^2], (standard_4k)
JOD: 9.799397
Time: 22.342 ms
```

`Lblack` is the display's black level plus the ambient light it reflects. `--verbose` also prints
the details (the inputs, the temporal filter, the spatial bands) and, for videos, where the time
goes; `-q` prints only the JOD.

Compare two images (the example images in `images/`):

```bat
cvvdp-halide -t images/blurry_parrot.png -r images/parrot.jpg
```

The other examples use placeholder names (`test.mp4`, `ref.mp4`, …) for your own files; the
repository has no example videos.

Compare two videos with ColorVideoVDP 0.6.0, on the GPU:

```bat
cvvdp-halide -t test.mp4 -r ref.mp4 --metric 0.6.0 --device cuda
```

Choose the display model (`-d ?` lists them):

```bat
cvvdp-halide -t test.mp4 -r ref.mp4 -d standard_hdr_pq
```

Save a heatmap of where the differences are (`raw`, `threshold` or `supra-threshold`). It is a
`.png` for images and an `.mp4` for videos, saved in the `-o` folder:

```bat
cvvdp-halide -t images/blurry_parrot.png -r images/parrot.jpg --heatmap threshold -o results
```

Compare several pairs at once, and write the JODs to a CSV file:

```bat
cvvdp-halide -t a.mp4 b.mp4 c.mp4 -r ref.mp4 --result jods.csv
```

Run on the second NVIDIA GPU (`--device ?` lists the devices this machine has):

```bat
cvvdp-halide -t test.mp4 -r ref.mp4 --device cuda:1
```

### Parameter files

The model's parameters are pycvvdp's own files, read when the program runs, from next to the
library (the build copies them from `data/`): `cvvdp_parameters-0_5_8.json` for 0.5.8 and
`cvvdp_parameters.json` for 0.6.0. As in pycvvdp, 0.6.0's file can be replaced by one found first
through `--config-paths` (Python: `config_paths`; C: `cvvdp_config.config_paths`) or the
`CVVDP_PATH` environment variable: a folder holding a `cvvdp_parameters.json`, or the file itself
(its name must start with `cvvdp_parameters` and end with `.json`). The display files are found
the same way, but every file found is used: a display comes from the first file that has it, so
your own `display_models.json` only needs your displays (pycvvdp reads only the first file).

All of a file's values are used, except `pu_dilate`, which sets the size of a blur built into
the Halide pipelines, and the settings that choose a method (`masking_model`, `local_adapt`,
`contrast`, `csf`, `xchannel_masking`, `dclamp_type`, `spatial_padding`, `filter_len`), of
which only the one both versions use is implemented. A file with a different `pu_dilate` or
method is refused with an error naming the setting.

### All options

**Inputs**

| Option | What it does |
|--------|--------------|
| `-t`, `--test FILE...` | The test images or videos. |
| `-r`, `--ref FILE...` | The references: as many as tests (pair *k* is test *k* with reference *k*), or one for all the tests, or several for one test. A name with a `*` is a wildcard pattern (`*`, `?`, `[...]`, e.g. `"clips/*.mp4"`), standing for its files in A–Z order; quote it so the shell doesn't expand it. |

**The model**

| Option | What it does |
|--------|--------------|
| `--metric M` | The ColorVideoVDP version to compute: `0.5.8` (default, as it's the standardised version; the 0.5.7 release's parameters) or `0.6.0`. Its parameters are read when the program runs from pycvvdp's files next to the library, `cvvdp_parameters-0_5_8.json` or `cvvdp_parameters.json` (see [Parameter files](#parameter-files)). |
| `-d`, `--display NAME` | The display model (default `standard_4k`); `-d ?` lists them. The displays are read when the program runs from `display_models.json` and `color_spaces.json` next to the library (copies of PyCvvdp's, from `data/`), in pycvvdp's format. |
| `--config-paths PATH...` | Files and folders with their own `display_models.json`, `color_spaces.json` and/or `cvvdp_parameters.json` (pycvvdp's formats), looked for before the library's, as pycvvdp's `--config-paths`: to add displays, replace ones of the same name, or use other 0.6.0 parameters (see [Parameter files](#parameter-files)). |
| `--pix-per-deg PPD` | Use this many pixels per degree instead of the display's. |

**Where it runs**

Videos run on the CPU or a GPU, chosen with `--device D`. Images always run on the CPU.

| `--device` | Runs on |
|------------|---------|
| `auto` (default) | The first CUDA GPU if there is one, else the Mac's GPU through Metal, else a Vulkan GPU, else an OpenCL GPU, else the CPU. A CUDA GPU older than compute capability 6.1 (GTX 10-series) is skipped. |
| `cpu` | The CPU. |
| `cuda` | The first NVIDIA GPU (the same as `cuda:0`). |
| `cuda:N` | NVIDIA GPU number `N`, counted from 0 as `nvidia-smi` numbers them, e.g. `cuda:1` for the second. |
| `metal` | The Mac's GPU, through Metal (macOS builds). |
| `vulkan` | The first GPU with a Vulkan 1.3 driver (needs a build with `-DCVVDP_VULKAN=ON`). Vulkan can't choose between several GPUs: Halide always uses the first one. |
| `opencl` | The first OpenCL GPU (the same as `opencl:0`; needs a build with `-DCVVDP_OPENCL=ON`, and a GPU whose OpenCL has float16, so not NVIDIA's). |
| `opencl:N` | OpenCL GPU number `N`, counted from 0, among the GPUs of the first OpenCL platform. |
| `?` | Lists the devices this build can use on this machine, e.g. `Devices: cpu cuda:0 cuda:1 vulkan`. |

**Output**

| Option | What it does |
|--------|--------------|
| `-q`, `--quiet` | Print only each pair's JOD (to 4 decimals, as pycvvdp). Warnings and errors still print. |
| `-v`, `--verbose` | Also print the details (the inputs, the temporal filter, the spatial bands) and, for videos, where the time goes: set-up, padding, and each frame's decoding, pipeline call and GPU wait. |
| `--result FILE` | Also write the JODs to a CSV file, as pycvvdp: a row per pair (`test, reference, cvvdp`). |
| `--heatmap TYPE` | Also save a per-pixel heatmap of the differences: `raw`, `threshold` (0–1 JOD) or `supra-threshold` (0–3 JOD); `none` (default) saves none. A `.png` for images, an `.mp4` for videos, named `<test name>_heatmap`. Needs a build with `CVVDP_HEATMAP` on (the default). |
| `-g`, `--distogram` | Also save each frame's quality per band and channel (the data pycvvdp draws its distogram from) as `<test name>_distogram.json`. Draw it with `cvvdp-plot-distogram <test name>_distogram.json` (installed with the pip package; or `cvvdp_halide.plot_distogram(...)` in Python; needs matplotlib). `--jod-max` sets the colour scale's top (default: the largest difference; pycvvdp uses 10). |
| `-o`, `--output-dir DIR` | Where heatmaps and distograms are saved (default: the current folder; created if missing). |
| `--frame-q FILE` | Also save each frame's quality (before pooling over frames) to FILE, one value per line. |

**Videos only**

| Option | What it does |
|--------|--------------|
| `--fps FPS` | Use this frame rate instead of the videos' own. Image sequences need it. |
| `--temp-padding P` | How the frames before the first are filled for the temporal filters: `replicate` or `symmetric` (default: the version's parameter file's: 0.5.8 replicate, 0.6.0 symmetric). |
| `--temp-resample [MAX]` | Compare videos with different frame rates, at a common rate of at most MAX fps (default 166), by repeating frames. |
| `-f`, `--full-screen-resize F` | Scale both videos or images to the display's resolution with filter F: `bilinear`, `bicubic`, `nearest` or `area`. The two can then have different sizes. (pycvvdp only supports it for video files.) |
| `--frames RANGE` | Image sequences only: the frames to compare, as `first:step:last`, `first:last` or `first:`, e.g. `0:2:20` for frames 0, 2, 4 … 20, or `5:` for frame 5 onwards. Each part can be left out (first 0, step 1, last 10000). |

**Other**

| Option | What it does |
|--------|--------------|
| `-i`, `--interactive` | Read command lines (with these options) from the input, one per line, until it ends, so the program only starts up once. After each line it prints `#done <exit code>` on stdout (0, 1 if a pair failed, 2 for bad arguments), so a program driving it knows the line is finished. |
| `-h`, `--help` | Print the list of options. |
| `--version` | Print the program's version (e.g. `cvvdp-halide 0.6.0`) and the ColorVideoVDP versions it computes, the default first. |

An image sequence is a file name with a frame number in it, e.g. `frames/test_%04d.png`: frames 0,
1, 2, … until one is missing (or the ones `--frames` picks). It needs `--fps`.

## Python

`python/cvvdp_halide` is a Python interface to the library. It needs no other package: numpy
arrays, torch tensors and Pillow images are read through their own descriptions of their memory, and the library is called through `ctypes`.
It loads the library from its own folder, or from the file the `CVVDP_LIBRARY` environment variable names,
or the folder with it. To use a build or an installed library (Linux and macOS):

```bash
export CVVDP_LIBRARY=build-linux               # or build-linux/libcvvdp.so, or /usr/local/lib
export PYTHONPATH=python
```

On Windows:

```bat
set CVVDP_LIBRARY=build-win\\Release
set PYTHONPATH=python
```

It isn't a copy of PyTorch cvvdp's interface: it follows the C API.

**Formats.** Each side's frames are described by a `Format`, with every field given:

```python
import cvvdp_halide as cvh

# dims: what each array dimension is (H height, W width, C channel, F frame)
test_format = cvh.Format("HWC", 1920, 1080, cvh.UINT, 8)      # numpy / Pillow images
ref_format = cvh.Format("CHW", 1920, 1080, cvh.FLOAT, 32)     # torch, float32 0..1
```

The sample types are `cvh.UINT` (8 or 16 bits, display-encoded, full range) and `cvh.FLOAT` (16 or
32 bits: display-encoded 0 to 1, or linear cd/m^2 for a display with a linear EOTF, as
pycvvdp takes floats). Test and reference may differ in dims and sample type, and in size with `full_screen_resize`. Frames that
aren't interleaved RGB (e.g. C x H x W) are copied into interleaved order by the library; GPU
tensors are copied to the CPU first.

**Whole images or videos in memory:** `predict()` compares a test against a reference and
returns the score:

```python
jod, stats = cvh.predict(test, ref, test_format, ref_format)
```

`jod` is the score, a float: 10 means no visible difference, and lower means more visible.
`stats` holds the details behind it ([below](#the-details-stats)).

For a video, the arrays have a frame dimension: put F in the formats' dims (e.g. `"FHWC"`), and
give the frame rate, e.g. `cvh.predict(test, ref, test_format, ref_format, fps=30)`.

**Streaming, one frame pair at a time:** for videos that don't fit in memory, a `Session`
is one comparison, fed a frame pair at a time (each array one frame, as `test_format` and
`ref_format` describe):

```python
with cvh.Session(test_format, ref_format, fps=30) as session:
    for test_frame, ref_frame in pairs:      # e.g. from a video decoder
        session.push(test_frame, ref_frame)
    jod, stats = session.finish()
```

The arrays can be reused as soon as `push()` returns.

**Options.** `predict()` and `Session()` take the same keyword arguments:

| Argument | Values | Default |
|----------|--------|---------|
| `fps` | frames per second; `0` for an image | `0` |
| `display` | a display name (`cvh.displays()` lists them), or a `DisplayModel` (see [Display models](#display-models)) | `"standard_4k"` |
| `version` | the ColorVideoVDP version to compute: `"0.5.8"` or `"0.6.0"` | `"0.5.8"` |
| `device` | `"auto"` (a GPU if there is one, else the CPU), `"cpu"`, `"cuda"`, `"cuda:N"` (NVIDIA GPU number N), `"metal"`, `"vulkan"`, `"opencl"`, `"opencl:N"`; `cvh.devices()` lists this machine's. Images always run on the CPU. | `"auto"` |
| `heatmap` | `None`, `"raw"`, `"threshold"` (0-1 JOD) or `"supra-threshold"` (0-3 JOD) | `None` |
| `temp_padding` | how the frames before the first are filled: `None` (the version's), `"replicate"` or `"symmetric"` | `None` |
| `full_screen_resize` | scale the frames to the display's resolution with this filter: `None`, `"nearest"`, `"bilinear"`, `"bicubic"` or `"area"` | `None` |
| `config_paths` | files and folders where `display_models.json`, `color_spaces.json` (when `display` is a name) and `cvvdp_parameters.json` are looked for before the library's, as the program's `--config-paths` | `None` |

For example, a 60 fps video on an HDR display, with pycvvdp 0.6.0, on the second NVIDIA GPU:

```python
jod, stats = cvh.predict(test, ref, test_format, ref_format, fps=60,
                        display="standard_hdr_pq", version="0.6.0", device="cuda:1")
```

#### The details: stats

`stats` is a dict of plain lists and numbers (`np.asarray()` works on the lists). The names are
pycvvdp's, except `frame_q`, which it doesn't have; `Q_per_ch` has no batch dimension:

| key | what it is |
|-----|------------|
| `Q_per_ch` | each frame's quality per channel and spatial band, `[channel][frame][band]` (channels: A-sustained, RG, YV, and for videos A-transient) |
| `rho_band` | each band's peak frequency, in cycles per degree |
| `frame_q` | each frame's quality Q, before pooling over frames |
| `frames_per_second`, `width`, `height`, `N_frames` | what was compared (with `full_screen_resize`, the size after resizing: the display's resolution) |
| `heatmap` | with a heatmap only: heatmap frames, a list of `HeatmapFrame` (from `predict()`, all of them; from `finish()`, the last few, see below) |

**Streaming the heatmap back:** with `heatmap=...`, each `push()` returns the heatmap frames that
have become ready, so they can be saved as they come and the whole video's heatmap is never in
memory. Each is a `HeatmapFrame`: `frame` (its number, from 0), `width`, `height`, and `rgb`, the
8-bit RGB pixels (height x width x 3 bytes). Here each one is saved as a PNG with Pillow:

```python
from PIL import Image

def save(h):
    Image.frombytes("RGB", (h.width, h.height), h.rgb).save(f"heatmap_{h.frame:04d}.png")

with cvh.Session(test_format, ref_format, fps=30, heatmap="threshold") as session:
    for test_frame, ref_frame in pairs:
        for h in session.push(test_frame, ref_frame):  # the frames that became ready (maybe none)
            save(h)
    jod, stats = session.finish()
    for h in stats["heatmap"]:                   # the last ones, ready only at the end
        save(h)
```

They come back in frame order. The first few pushes return none: the temporal filter needs
`2 * ceil(fps / 8) + 1` frames (9 at 30 fps) before the first can be scored. Then those come back
together, and after that one per push. Heatmaps need a build with `CVVDP_HEATMAP` on (the
default); otherwise opening the session raises `CvvdpError`.

#### Display models

Display models mirror the C API's struct, with pycvvdp's field names:

```python
d = cvh.DisplayModel("standard_hdr_pq")              # or DisplayModel(name, config_paths=[...])
d.max_luminance = 4000
d.E_ambient = 50
jod, stats = cvh.predict(test, ref, test_format, ref_format, display=d)
cvh.displays()      # the display names; cvh.versions(), cvh.devices()
```

A display's colour space comes from `color_spaces.json`: its EOTF, and its primaries as
`d.rgb2xyz` (linear RGB to XYZ), so any of the file's colour spaces with RGB primaries works
(sRGB, BT.2020, Display P3, Adobe RGB, ...). `d.colorspace = cvh.BT709` or `cvh.BT2020` sets those
primaries. `d.exposure` multiplies the linear colour before the display's limits, as pycvvdp's
`exposure` (a display in `display_models.json` can set it; default 1). As in pycvvdp, an `EOTF`
key in a display's entry isn't used: the EOTF comes from its colour space.

#### Files, through the program

`CLISession` scores files instead of arrays: it starts `cvvdp-halide --interactive` (which must be
on the PATH) once, and sends it a command line per `predict()`. The keyword arguments are the
program's options, without dashes and with `_` for `-`:

```python
with cvh.CLISession() as session:
    jod = session.predict("test.mp4", "ref.mp4", display="standard_fhd", metric="0.6.0")
```

It returns the JOD as a float, and raises `cvh.CvvdpError` with the program's error message if the
program fails, or if it isn't found.

For a quick score, `predict_files()` does the same on one session shared by every call, started by
the first (so later calls don't start the program again) and ended when Python exits:

```python
jod = cvh.predict_files("test.mp4", "ref.mp4", display="standard_fhd")
```

Errors from the library raise `cvh.CvvdpError`, with the library's message and its `status`
(e.g. `"ERROR_ARGUMENT"`).

`tests/compare_python.py build-win/Release/cvvdp.dll` checks the interface against pycvvdp, for
every sample type and layout, linear HDR (and `.exr` files through the program), videos streamed
and all at once, and displays from `config_paths`.

## FFmpeg

[`ffmpeg_integration/`](ffmpeg_integration/) has `cvvdp`, an FFmpeg filter that scores a
test video against a reference inside an `ffmpeg` command, as FFmpeg's `libvmaf` filter does:

```bash
ffmpeg -i test.mp4 -i ref.mp4 -lavfi "[0:v][1:v]cvvdp=version=0.5.8" -f null -
```

It isn't part of FFmpeg yet; its [README](ffmpeg_integration/README.md) explains how to build
FFmpeg with it (Linux and macOS) and its options.

## License

MIT; see [LICENSE](LICENSE). `third_party/nlohmann/json.hpp` (the library's JSON reader) is
nlohmann/json 3.12.0, also MIT ([its licence](third_party/nlohmann/LICENSE.MIT)).
