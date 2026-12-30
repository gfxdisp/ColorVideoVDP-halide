# Steps for pip

Full instructions on Python packaging [here](https://packaging.python.org/en/latest/tutorials/packaging-projects/).

The package, `cvvdp-halide`, has the built library and program in it, so it isn't built from the
source like a pure Python package. There's one wheel per system, each made from a full build on
that system:

| Wheel | Made on | With |
|---|---|---|
| `cvvdp_halide-<version>-py3-none-win_amd64.whl` | Windows | [`packaging/build_windows_wheel.py`](packaging/build_windows_wheel.py) |
| `cvvdp_halide-<version>-py3-none-manylinux_2_28_x86_64.whl` | Linux with Docker | [`packaging/build_linux_wheel.sh`](packaging/build_linux_wheel.sh) |

There is no macOS wheel yet; Mac users build from source (README.md).

### Prerequisites
- Install: `python -m pip install --upgrade build wheel twine`
- Register at https://pypi.org/account/register/, and at https://test.pypi.org (a separate
  account) for testing. Create an API token on each.
- For the Linux wheel: a Linux machine with Docker (e.g. a Lambda instance); no GPU needed to
  build, one is needed to test CUDA.

### Publish release
- Summarize the changes in the [changelog](ChangeLog.md).
- Increment the version number in [`include/cvvdp.h`](include/cvvdp.h) (`CVVDP_VERSION_MAJOR`,
  `_MINOR`, `_PATCH`), [`python/cvvdp_halide/_version.py`](python/cvvdp_halide/_version.py) and the
  changelog. CMake and the pip package read it from there; CMake stops if the two files differ. If the C API changed in
  a way the FFmpeg filter depends on, also the minimum in
  [`ffmpeg_integration/apply.py`](ffmpeg_integration/apply.py) (`cvvdp >= x.y.z`).
- Commit and push, then build both wheels from that commit. `git status` must show no changes
  or untracked files in `python/`, `src/`, `include/`, `data/` and `packaging/`, or they end up
  in the package.
- **Windows wheel**: a full build (CUDA, Vulkan, OpenCL and heatmaps), as in README.md, then:
  ```
  python packaging/build_windows_wheel.py
  ```
  The wheel is in `dist/`.
- **Linux wheel**: always build it in the manylinux_2_28 container, never directly on a new
  Linux (e.g. Ubuntu 24.04). A wheel built on Ubuntu 24.04 needs glibc 2.38 or newer and
  won't install on older systems, such as university clusters (one has glibc 2.34); the
  container builds against glibc 2.28, so the wheel installs on any Linux from about 2019 on.
  On the Linux machine:
  ```
  git clone https://github.com/gfxdisp/ColorVideoVDP-halide.git && cd ColorVideoVDP-halide
  bash packaging/build_linux_wheel.sh
  ```
  The wheel is in `dist/`. The script stops if the wheel would need a glibc
  newer than 2.28. Copy the wheel to the computer you upload from (`scp`): a cloud machine's
  files are gone when it stops, and the PyPI token should stay off it.
- Check the content of the packages: `python -m zipfile -l dist/<wheel>`. Each has the
  program, the library, the four JSON files, the Python files and the `LICENSE.*` files.
- Check the package metadata (e.g., whether the description will render on the PyPI page):
  `twine check dist/*`
- Test the packages (see [Testing the package](#testing-the-package) below).
- Upload the packages: `twine upload dist/*`.
  - Enter `__token__` as the username and paste the token as the password.

### Testing the package

#### 1. Install the wheel locally (no upload needed)

Install the wheel into a fresh venv and run it from a folder *outside* the repository, so Python
can't import `cvvdp_halide` from the source tree. Make sure that `PYTHONPATH`, `CVVDP_LIBRARY`
and, on Linux, `LD_LIBRARY_PATH` don't point at another build (`unset` them).
```
python -m venv cvvdp_test
cvvdp_test/bin/pip install <repo>/dist/<wheel>        # Windows: cvvdp_test\Scripts\pip
```
Then, with the venv activated:
```
python -c "import cvvdp_halide; print(cvvdp_halide.__file__, cvvdp_halide.devices())"
cvvdp-halide --version                                                          # cvvdp-halide <version>
cvvdp-halide -t <repo>/images/blurry_parrot.png -r <repo>/images/parrot.jpg              # JOD 9.799390
cvvdp-halide -t <repo>/images/blurry_parrot.png -r <repo>/images/parrot.jpg --metric 0.6.0  # JOD 9.619341
cvvdp-halide -t <test video> -r <reference video> --device cuda --heatmap raw --distogram
cvvdp-plot-distogram <test video name>_distogram.json
```
- The first command must print a path inside the venv (`site-packages`), not the repository,
  and list the GPUs (e.g. `cpu cuda:0 vulkan opencl:0`).
- `cvvdp-halide --version` must print the version being released.
- The program must exit cleanly after the last JOD (check `echo $?` is 0 on Linux).
- On Linux, test on a new system (e.g. Ubuntu 24.04) and on an old one. The build container is
  an old one (glibc 2.28), and can use the GPU:
  ```
  docker run --rm --gpus all -v $PWD:/w quay.io/pypa/manylinux_2_28_x86_64 bash -c \
    "/opt/python/cp312-cp312/bin/python -m venv /v && /v/bin/pip install -q /w/dist/<wheel> &&
     cd /tmp && /v/bin/cvvdp-halide -t /w/images/blurry_parrot.png -r /w/images/parrot.jpg --device '?'"
  ```
- Remove the venv afterwards.

#### 2. [Optional] Test the installation from TestPyPI

This tests what users will run (`pip install cvvdp-halide`), including the dependency
resolution.
- Upload: `twine upload --repository testpypi dist/*`
- Install into a fresh venv (matplotlib and numpy are fetched from the real PyPI):
  ```
  pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ cvvdp-halide==<version>
  ```
  Always give the version (`==<version>`): without it, pip falls back to any older version
  whose wheel fits the system, without saying so.
- Run the same checks as in step 1, on Windows and Linux.
- A version number can be uploaded only once (to TestPyPI and to PyPI), but more wheels can be
  added to an uploaded version (e.g. the Linux one after the Windows one). If you need to fix
  something after uploading to TestPyPI, use pre-release numbers for testing (e.g. `0.6.0rc1`,
  `0.6.0rc2`) and switch back to the final number for the PyPI release.
