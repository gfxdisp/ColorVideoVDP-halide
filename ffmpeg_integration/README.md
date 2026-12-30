# FFmpeg integration: the `cvvdp` filter

`cvvdp` is an FFmpeg filter that scores a test video against a reference with
ColorVideoVDP, inside an `ffmpeg` command, as FFmpeg's `libvmaf` filter does for VMAF:

```bash
ffmpeg -i test.mp4 -i ref.mp4 -lavfi "[0:v][1:v]cvvdp=version=0.5.8:display=standard_4k" -f null -
...
[Parsed_cvvdp_0 @ ...] ColorVideoVDP v0.5.8, 75.4 [pix/deg], Lpeak=200, Lblack=0.5979 [cd/m^2], (standard_4k)
...
[Parsed_cvvdp_0 @ ...] ColorVideoVDP JOD: 7.918689 (50 frames)
```

The filter isn't part of FFmpeg yet. Until it is, FFmpeg has to be built from source with it,
as below.

## How it fits together

The filter, `vf_cvvdp.c`, only connects FFmpeg to this project's library. It turns FFmpeg's
frames into the library's frames and calls the C API in [`include/cvvdp.h`](../include/cvvdp.h).
The metric itself, with its Halide pipelines and parameter files, stays in the library. So:

1. You install this project's library. That also installs `cvvdp.pc`, which tells other
   builds where the library and its header are.
2. FFmpeg's `configure --enable-libcvvdp` finds the library through `pkg-config` and builds the
   filter against it.
3. When `ffmpeg` runs, it loads the installed library, which does the work on the CPU or a GPU.

The filter is called `cvvdp`, and the library it uses, and so the `configure` option, `libcvvdp`.
That's how most of FFmpeg's filters that use an outside library are named: `zscale` is turned on
with `--enable-libzimg`, `rubberband` with `--enable-librubberband`.

| File | What it is |
|---|---|
| `vf_cvvdp.c` | the filter. It goes into FFmpeg's `libavfilter/` folder. |
| `cvvdp.texi` | the filter's documentation, a section of FFmpeg's `doc/filters.texi` |
| `apply.py` | adds the filter and its documentation to an FFmpeg source folder, for building it before it is part of FFmpeg, and for making the patch to submit |

## Building FFmpeg with the filter (Linux and macOS)

**1. Build and install the library**, as in the main [README](../README.md):

```bash
cmake --preset linux        # macOS: cmake --preset macos
cmake --build --preset linux-release    # macOS: macos-release
sudo cmake --install build-linux --prefix /usr/local    # macOS: build-macos
```

This installs `cvvdp.h`, the library, its parameter and display files, and
`/usr/local/lib/pkgconfig/cvvdp.pc`. Check that `pkg-config` finds it:

```bash
PKG_CONFIG_PATH=/usr/local/lib/pkgconfig pkg-config --modversion cvvdp    # 0.1.0
```

**2. Get FFmpeg's source and add the filter.** FFmpeg's build needs `nasm` and `pkg-config`:

```bash
sudo apt install nasm pkg-config        # macOS: brew install nasm pkg-config
git clone --depth 1 --branch n8.1.4 https://github.com/FFmpeg/FFmpeg.git
python3 ffmpeg_integration/apply.py FFmpeg
```

`apply.py` copies `vf_cvvdp.c` into `FFmpeg/libavfilter/`. It also adds the filter, in
alphabetical order, to FFmpeg's:

- `configure`: the `--enable-libcvvdp` option, and a check that `pkg-config` finds
  `cvvdp >= 0.1.0`;
- `libavfilter/allfilters.c`: the filter's registration;
- `libavfilter/Makefile`: building `vf_cvvdp.o`;
- `doc/filters.texi`: the documentation from `cvvdp.texi`, in alphabetical order among the video filters;
- `Changelog`: a line for the next version.

Running it again changes nothing, except that it copies `vf_cvvdp.c` again, so after you change
the filter, run it again to copy the new version. (To update the documentation, start from a clean
FFmpeg folder: `git checkout -- .` there.)

**3. Build FFmpeg:**

```bash
cd FFmpeg
PKG_CONFIG_PATH=/usr/local/lib/pkgconfig ./configure --enable-libcvvdp --disable-doc
make -j$(nproc)         # macOS: make -j$(sysctl -n hw.ncpu)
./ffmpeg -hide_banner -h filter=cvvdp
```

The last line lists the filter's options; if it says the filter is unknown, `configure` didn't
enable it. `configure`'s other options work as usual. For example, add `--enable-gpl
--enable-libx264` to also encode H.264; this filter doesn't need them.

If the library is installed elsewhere, e.g. with `--prefix $HOME/cvvdp`, point
`PKG_CONFIG_PATH` at `$HOME/cvvdp/lib/pkgconfig`. Also add
`--extra-ldflags="-Wl,-rpath,$HOME/cvvdp/lib"` to `configure`, so `ffmpeg` finds the library when
it runs.

Windows isn't supported yet. Most Windows FFmpeg builds use MinGW, and this project only builds
with Visual Studio and installs no `cvvdp.pc` on Windows.

## Using the filter

The filter has two inputs: the first is the test video, the second the reference. It passes the
test video through unchanged, so it is usually followed by `-f null -`. At the end it prints the
JOD:

```bash
ffmpeg -i test.mp4 -i ref.mp4 -lavfi "[0:v][1:v]cvvdp" -f null -
```

| Option | Default | What it does |
|---|---|---|
| `display` | `standard_4k` | the display model, from `display_models.json` or `config_paths` |
| `version` | the library's default (0.5.8) | the ColorVideoVDP version: `0.5.8` or `0.6.0` |
| `device` | `auto` | where it runs: `auto`, `cpu`, `cuda`, `cuda:N`, `metal`, `vulkan`, `opencl` or `opencl:N` |
| `config_paths` | none | files and folders to look for display and parameter files in, separated by `\|` |
| `log_path` | none | a CSV file for each frame's quality (`frame,q` lines) and the JOD (a last `jod,…` line) |

Options go after `cvvdp=`, separated by `:`:

```bash
ffmpeg -i test.mp4 -i ref.mp4 \
    -lavfi "[0:v][1:v]cvvdp=version=0.6.0:display=standard_hdr_pq:device=cuda:log_path=frames.csv" -f null -
```

**What the inputs can be.** Both inputs must have the same size and frame rate:

- **Different sizes** are refused. Scale one input first, e.g.
  `"[0:v]scale=1920:1080[t];[t][1:v]cvvdp"`.
- **Different frame rates** are refused. Use FFmpeg's `fps` filter on both, e.g.
  `"[0:v]fps=30[t];[1:v]fps=30[r];[t][r]cvvdp"`.

The formats it reads directly are:

- Y'CbCr with 4:2:0, 4:2:2 or 4:4:4 chroma, at 8, 10, 12 or 16 bits;
- RGB at 8 or 16 bits.

FFmpeg converts other formats, such as `nv12` from hardware decoders, to one of these by itself.
Each input is converted on its own, so one input is never changed to match the other.

**Colour.** Y'CbCr frames are read with their own range and matrix, as `cvvdp-halide` reads
files:

- range: limited or full (`yuvj` formats count as full);
- matrix: BT.709, BT.2020 (non-constant luminance) or BT.601. Frames with no matrix given are
  read as BT.709.

Other matrices are refused. How the colour values are turned into light, e.g. SDR or HDR PQ,
comes from the display model, as for `cvvdp-halide --display`.

**Results** are the same as `cvvdp-halide`'s on the same files. On Linux they matched for 8-bit
SDR, 10-bit HDR and converted inputs. The JOD is printed when FFmpeg finishes. Per-frame scores
are only known at the end too, so they go to `log_path`, not to each frame's metadata.

## Status and plans

- **Tested:** on Linux (Ubuntu 24.04, FFmpeg 8.1.4) with CUDA and the CPU.
- **Not yet tested:** building it on macOS, and the version of the filter that reads full-range
  and BT.601 inputs. The earlier version, which refused them, was tested.
- **Next:** submitting the filter to FFmpeg, as `libvmaf` was. The patch is what `apply.py` does
  to a clean FFmpeg `master`: `vf_cvvdp.c`, the lines in `configure`, `allfilters.c` and the
  `Makefile`, the documentation and the Changelog line. Once FFmpeg has it, `apply.py` is no
  longer needed; `--enable-libcvvdp` works in any FFmpeg source.

## Licence

`vf_cvvdp.c` is under FFmpeg's licence, the LGPL 2.1 or later (see its header), because it is
written to become part of FFmpeg. The rest of this project, including the library it calls, is
under the MIT licence in [`LICENSE`](../LICENSE). An FFmpeg built with `--enable-libcvvdp` stays
LGPL, unless other `configure` options such as `--enable-gpl` change that.
