# ColorVideoVDP-halide

A port of [ColorVideoVDP](https://github.com/gfxdisp/ColorVideoVDP) to [Halide](https://halide-lang.org/).
ColorVideoVDP is a full-reference metric of image and video quality. It predicts how visible the
differences between a test and a reference video are, in JOD units (just-objectionable differences;
10 means no visible difference). This port is a single command-line program, `cvvdp-halide`, that
gives the same JOD scores as the official PyTorch code (model versions 0.5.6 and 0.6.0). It runs on
the CPU or on an NVIDIA GPU.

## Performance

![Processing time against frame resolution](timingH100.png)

*Time to compute ColorVideoVDP 0.6.0 on a 50-frame video pair (the road video, 25 fps) at 720p,
1080p, 1440p and 2160p, on an NVIDIA H100 PCIe (Linux, a Lambda cloud machine; cvvdp-halide built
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
- **Git**.
- **uv**, which sets up the project's Python venv: Python 3.13, with Halide 22.1.0 and CMake
  installed in it (see `requirements.txt`).

Everything else is set up inside the repository folder: the venv in `.venv`, and
[vcpkg](https://vcpkg.io/), which builds the C libraries the program uses (FFmpeg, libpng,
libjpeg-turbo; see `vcpkg.json`), in `.vcpkg`.
- For the GPU version, an **NVIDIA GPU** of compute capability 6.1 or newer (GTX 10-series or
  later) and its driver. The CUDA toolkit is *not* needed: Halide generates the GPU code itself.

Run all the commands below in the **x64 Native Tools Command Prompt for VS 2026**.

### 2. Install uv

[uv](https://docs.astral.sh/uv/) makes Python venvs, and downloads the Python version a venv
needs if it isn't installed, so you don't need to install Python 3.13 yourself:

```bat
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Open a new command prompt afterwards, so it finds `uv`.

### 3. Get the code, vcpkg and the venv

```bat
git clone https://github.com/gfxdisp/ColorVideoVDP-halide.git
cd ColorVideoVDP-halide
git clone https://github.com/microsoft/vcpkg .vcpkg
uv venv --seed --python 3.13 .venv
uv pip install -r requirements.txt
.venv\Scripts\activate
```

- **vcpkg** goes into `.vcpkg` in the repository folder. The build uses it to install the C
  libraries listed in `vcpkg.json`, at the versions fixed there (and downloads the vcpkg program
  itself the first time); you don't install them yourself.
- **The venv** goes into `.venv` (with Python 3.13, which uv downloads if needed), with Halide and
  CMake installed into it. The build finds Halide there by itself.
- **Activating the venv** makes `cmake` mean the venv's CMake. Do it again (the last line) in each
  new command prompt you build in.

Both folders are ignored by git.

### 4. Build

From the repository folder, with the venv active:

```bat
cmake --preset windows
cmake --build --preset release --parallel
```

The program is `build\Release\cvvdp-halide.exe`. vcpkg copies the DLLs it needs next to it.
`--parallel` lets MSBuild build several pipelines at once, up to the number of CPU cores (without
it, it builds them one at a time).

**The first configure (`cmake --preset windows`) is slow**: vcpkg builds FFmpeg (with its libx264
encoder, to write video heatmaps, as the official does), libpng and libjpeg-turbo, which takes a
while. It keeps a copy in its cache (in `%LOCALAPPDATA%\vcpkg`), so other build folders, and later
clones, reuse them instead of building them again.

> **Licence note:** libx264 is GPL-licensed, so vcpkg builds FFmpeg with its GPL parts. The FFmpeg
> DLLs, and a program distributed with them, then fall under the GPL; this project's own code is
> MIT.

**The first build is slow too.** Halide compiles every pipeline ahead of time, for both 8-bit and
16-bit input. The CPU pipelines take a few minutes each, and the CUDA ones take much longer (40
minutes or more each). Later builds only rebuild the pipelines when the generators
(`src/generators/`) change.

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

- **`'cmake' is not recognized`.** The venv isn't active in this command prompt: run
  `.venv\Scripts\activate` in the repository folder.
- **`No Python venv at …` or `The venv … has no halide package`.** Make the venv and install the
  requirements, as in step 3.
- **`No vcpkg at …`.** Clone vcpkg into `.vcpkg`, as in step 3.
- **The build fails with `MSB8066` (“batch label VCEnd”).** This usually means the temporary
  folder's drive is full: the Halide generators write large temporary files. Free some space on it,
  or set `TEMP` and `TMP` to a folder on a drive with more room before building.

## Building on Linux

Tested on **Ubuntu 24.04**. Other distributions need the same packages, under their own names.

### 1. Requirements

- **GCC**, **make**, and the tools vcpkg builds the C libraries with.
- **uv**, which sets up the project's Python venv: Python 3.13, with Halide 22.1.0 and CMake
  installed in it (see `requirements.txt`). Ubuntu 24.04's own Python is 3.12; uv downloads 3.13
  for the venv, without changing the system's.
- For the GPU version, an NVIDIA GPU and its driver, as on Windows. The CUDA toolkit is *not*
  needed.

As on Windows, everything else is set up inside the repository folder: the venv in `.venv`, and
vcpkg, which builds the C libraries the program uses (FFmpeg, libpng, libjpeg-turbo; see
`vcpkg.json`), in `.vcpkg`. Both systems get the same library versions.

### 2. Install the build tools

```bash
sudo apt update
sudo apt install -y build-essential pkg-config nasm git curl zip unzip tar
```

`build-essential` is the compiler and make; `nasm` assembles FFmpeg's and x264's fast code; the
rest are what vcpkg needs to download and unpack things. Packages that are already installed are
left as they are. (If vcpkg needs another tool on your system, it stops and names it.)

### 3. Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
```

The second line lets this terminal find `uv` (new terminals find it by themselves).

### 4. Get the code, vcpkg and the venv

```bash
git clone https://github.com/gfxdisp/ColorVideoVDP-halide.git
cd ColorVideoVDP-halide
git clone https://github.com/microsoft/vcpkg .vcpkg
uv venv --seed --python 3.13 .venv
uv pip install -r requirements.txt
source .venv/bin/activate
```

As on Windows: vcpkg goes into `.vcpkg`, and the build uses it to install the C libraries; the
venv goes into `.venv` (with Python 3.13, which uv downloads if needed), with Halide and CMake.
Activating the venv makes `cmake` mean the venv's CMake; do it again (the last line) in each new
terminal you build in.

### 5. Build

From the repository folder, with the venv active:

```bash
cmake --preset linux
cmake --build --preset linux-release --parallel $(nproc)
```

The program is `build-linux/cvvdp-halide`. `$(nproc)` is the number of CPU cores, so that many
build steps run at once. The [build options](#build-options) are the same as on Windows, e.g.
`cmake --preset linux -DCVVDP_HEATMAP=OFF`.

**The first configure (`cmake --preset linux`) is slow**, as on Windows: vcpkg builds FFmpeg
(with libx264), libpng and libjpeg-turbo, once; its cache (in `~/.cache/vcpkg`) saves later build
folders from building them again. The licence note in the Windows section applies here too.

**The first build is slow**, as on Windows: each pipeline is built on a single core, so more
cores only let more pipelines build side by side. On a 30-core cloud machine it took about 2
hours, most of it for the last CUDA pipeline (`cvvdp_frame_heatmap_cuda`, ~1 hour more than the
others); `-DCVVDP_HEATMAP=OFF` leaves it out.

Run it as on Windows, with `/` in paths:

```bash
build-linux/cvvdp-halide -t videos/ferris-nearest-bicubic.mp4 -r videos/ferris-ref.mp4
```

### Troubleshooting

- **`cmake: command not found`.** The venv isn't active in this terminal: run
  `source .venv/bin/activate` in the repository folder.
- **`No Python venv at …` or `The venv … has no halide package`.** Make the venv and install the
  requirements, as in step 4.
- **`No vcpkg at …`.** Clone vcpkg into `.vcpkg`, as in step 4.
- **`--device vulkan` is very slow (slower than the CPU).** Vulkan isn't using the NVIDIA GPU but
  lavapipe, Mesa's Vulkan on the CPU, because the NVIDIA driver is installed without its Vulkan
  part. That's common on servers and cloud machines, whose drivers are often set up for CUDA only.
  Check with `ls /usr/share/vulkan/icd.d/`: there should be an `nvidia_icd.json`. If there isn't,
  install the driver's graphics library, in the same version as the driver (`nvidia-smi` shows
  it), e.g. for 580: `sudo apt install libnvidia-gl-580-server` (or `libnvidia-gl-580` for the
  desktop driver).

## Usage

```
cvvdp-halide -t <test file>... -r <reference file>... [options]
cvvdp-halide -i      (read command lines from the input, one per line)
```

Each pair is two images (`.png`, `.jpg`) or two videos: video files (anything FFmpeg can read,
Y'CbCr or RGB) or image sequences, in any mix. A one-frame video is scored as an image, as the
official does. `cvvdp-halide --help` lists every option; they're all described
[below](#all-options).

For each pair it prints where it ran, the metric's set-up (in the official's format), the result
and the time taken; e.g. for the 1080p road videos with `--metric 0.6.0 --device vulkan`:

```
Device: vulkan
ColorVideoVDP v0.6.0, 75.4 [pix/deg], Lpeak=200, Lblack=0.5979 [cd/m^2], (standard_4k)
JOD: 8.336294
Time: 1493.513 ms
```

`Lblack` is the display's black level plus the ambient light it reflects. `--verbose` also prints
the details (the inputs, the temporal filter, the spatial bands) and, for videos, where the time
goes; `-q` prints only the JOD.

Compare two images:

```bat
cvvdp-halide -t images/blurry_parrot.png -r images/parrot.jpg
```

Compare two videos with model version 0.6.0, on the GPU:

```bat
cvvdp-halide -t videos/road-test-1080p.mkv -r videos/road-ref-1080p.mkv --metric 0.6.0 --device cuda
```

Choose the display model (`-d ?` lists them):

```bat
cvvdp-halide -t test.mp4 -r ref.mp4 -d standard_hdr_pq
```

Save a heatmap of where the differences are (`raw`, `threshold` or `supra-threshold`). It is a
`.png` for images and an `.mp4` for videos, saved in the `-o` folder:

```bat
cvvdp-halide -t test.mp4 -r ref.mp4 --heatmap threshold -o results
```

Compare several pairs at once, and write the JODs to a CSV file:

```bat
cvvdp-halide -t a.mp4 b.mp4 c.mp4 -r ref.mp4 --result jods.csv
```

Run on the second NVIDIA GPU (`--device ?` lists the devices this machine has):

```bat
cvvdp-halide -t test.mp4 -r ref.mp4 --device cuda:1
```

### Choosing the device

Videos run on the CPU or a GPU, chosen with `--device`. Images always run on the CPU.

| `--device` | Runs on |
|------------|---------|
| `auto` (default) | The first CUDA GPU if there is one, else a Vulkan GPU, else the CPU. |
| `cpu` | The CPU. |
| `cuda` | The first NVIDIA GPU (the same as `cuda:0`). |
| `cuda:N` | NVIDIA GPU number `N`, counted from 0 as `nvidia-smi` numbers them, e.g. `cuda:1` for the second. |
| `vulkan` | The first GPU with a Vulkan 1.3 driver (needs a build with `-DCVVDP_VULKAN=ON`). Vulkan can't choose between several GPUs: Halide always uses the first one. |
| `?` | Lists the devices this build can use on this machine, e.g. `Devices: cpu cuda:0 cuda:1 vulkan`. |

### All options

**Inputs**

| Option | What it does |
|--------|--------------|
| `-t`, `--test FILE...` | The test images or videos. |
| `-r`, `--ref FILE...` | The references: as many as tests (pair *k* is test *k* with reference *k*), or one for all the tests, or several for one test. A name with a `*` is a wildcard pattern (`*`, `?`, `[...]`, e.g. `"videos/*.mp4"`), standing for its files in A–Z order; quote it so the shell doesn't expand it. |

**The model**

| Option | What it does |
|--------|--------------|
| `--metric M` | The official ColorVideoVDP release to compute: `0.5.7` (default; the release on PyPI, which implements model version 0.5.6) or `0.6.0`. The output's `ColorVideoVDP v…` line shows the model version. |
| `-d`, `--display NAME` | The display model, from `data/display_models.json` (default `standard_4k`); `-d ?` lists them. |
| `--pix-per-deg PPD` | Use this many pixels per degree instead of the display's. |

**Where it runs**

| Option | What it does |
|--------|--------------|
| `--device D` | `auto`, `cpu`, `cuda`, `cuda:N`, `vulkan` or `?`: see [Choosing the device](#choosing-the-device). |

**Output**

| Option | What it does |
|--------|--------------|
| `-q`, `--quiet` | Print only each pair's JOD (to 4 decimals, as the official). Warnings and errors still print. |
| `-v`, `--verbose` | Also print the details (the inputs, the temporal filter, the spatial bands) and, for videos, where the time goes: set-up, padding, and each frame's decoding, pipeline call and GPU wait. |
| `--result FILE` | Also write the JODs to a CSV file, as the official: a row per pair (`test, reference, cvvdp`). |
| `--heatmap TYPE` | Also save a per-pixel heatmap of the differences: `raw`, `threshold` (0–1 JOD) or `supra-threshold` (0–3 JOD); `none` (default) saves none. A `.png` for images, an `.mp4` for videos, named `<test name>_heatmap`. Needs a build with `CVVDP_HEATMAP` on (the default). |
| `-g`, `--distogram` | Also save each frame's quality per band and channel (the data the official draws its distogram from) as `<test name>_distogram.json`. |
| `-o`, `--output-dir DIR` | Where heatmaps and distograms are saved (default: the current folder; created if missing). |
| `--frame-q FILE` | Also save each frame's quality (before pooling over frames) to FILE, one value per line. |

**Videos only**

| Option | What it does |
|--------|--------------|
| `--fps FPS` | Use this frame rate instead of the videos' own. Image sequences need it. |
| `--temp-padding P` | How the frames before the first are filled for the temporal filters: `replicate` or `symmetric` (default: the model version's). |
| `--temp-resample [MAX]` | Compare videos with different frame rates, at a common rate of at most MAX fps (default 166), by repeating frames. |
| `-f`, `--full-screen-resize F` | Scale both videos to the display's resolution with filter F: `bilinear`, `bicubic`, `nearest` or `area`. |
| `--frames RANGE` | Image sequences only: the frames to compare, as `first:step:last`, `first:last` or `first:`, e.g. `0:2:20` for frames 0, 2, 4 … 20, or `5:` for frame 5 onwards. Each part can be left out (first 0, step 1, last 10000). |

**Other**

| Option | What it does |
|--------|--------------|
| `-i`, `--interactive` | Read command lines (with these options) from the input, one per line, until it ends, so the program only starts up once. |
| `-h`, `--help` | Print the list of options. |

An image sequence is a file name with a frame number in it, e.g. `frames/test_%04d.png`: frames 0,
1, 2, … until one is missing (or the ones `--frames` picks). It needs `--fps`.

## License

MIT; see [LICENSE](LICENSE).
