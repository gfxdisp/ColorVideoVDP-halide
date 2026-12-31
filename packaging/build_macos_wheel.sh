#!/bin/bash
# Builds the macOS wheel (Apple Silicon, macOS 13 or newer), on a Mac with
# Apple Silicon, the Xcode command-line tools, CMake, pkg-config, git and
# Python 3.12. See publish_release.md.
#
# Usage, from the repository folder:
#     bash packaging/build_macos_wheel.sh [output folder]   (default: dist/)
# Everything is built in build-macos-wheel/ (the code is copied there, so the
# repository's own build folders aren't touched); nothing is installed
# outside it. The image libraries are built from source as static libraries,
# and FFmpeg (LGPL, no GPL parts) as shared ones, all for macOS 13, so the
# wheel doesn't depend on Homebrew or on the build Mac's macOS version.
set -e
step() { echo "==== $1 $(date +%T)"; }
repo=$(cd "$(dirname "$0")/.." && pwd)
out=$(mkdir -p "${1:-$repo/dist}" && cd "${1:-$repo/dist}" && pwd)
W=$repo/build-macos-wheel
D=$W/deps
J=${JOBS:-4}   # the big pipelines need a lot of memory each
PY=${PYTHON:-python3.12}
export MACOSX_DEPLOYMENT_TARGET=13.0
# Only our own libraries: never Homebrew's.
export CMAKE_PREFIX_PATH=$D
export CMAKE_IGNORE_PREFIX_PATH="/opt/homebrew;/usr/local"
export PKG_CONFIG_LIBDIR=$D/lib/pkgconfig
dep_cmake="-DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$D -DCMAKE_INSTALL_LIBDIR=lib -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF"
mkdir -p $W/dl $D

fetch() {  # fetch <folder> <tag> <url>
  [ -d $W/dl/$1 ] || git clone -q --depth 1 -b $2 $3 $W/dl/$1
}

step "libpng, libjpeg-turbo, Imath, OpenEXR (static)"
fetch libpng v1.6.47 https://github.com/pnggroup/libpng.git
cmake -S $W/dl/libpng -B $W/dl/libpng/b $dep_cmake -DPNG_SHARED=OFF -DPNG_TESTS=OFF -DPNG_TOOLS=OFF \
      -DPNG_FRAMEWORK=OFF >/dev/null
cmake --build $W/dl/libpng/b -j$J >/dev/null && cmake --install $W/dl/libpng/b >/dev/null
fetch libjpeg-turbo 3.1.0 https://github.com/libjpeg-turbo/libjpeg-turbo.git
cmake -S $W/dl/libjpeg-turbo -B $W/dl/libjpeg-turbo/b $dep_cmake -DENABLE_SHARED=OFF -DWITH_TURBOJPEG=OFF >/dev/null
cmake --build $W/dl/libjpeg-turbo/b -j$J >/dev/null && cmake --install $W/dl/libjpeg-turbo/b >/dev/null
fetch Imath v3.1.12 https://github.com/AcademySoftwareFoundation/Imath.git
cmake -S $W/dl/Imath -B $W/dl/Imath/b $dep_cmake >/dev/null
cmake --build $W/dl/Imath/b -j$J >/dev/null && cmake --install $W/dl/Imath/b >/dev/null
fetch openexr v3.1.13 https://github.com/AcademySoftwareFoundation/openexr.git
cmake -S $W/dl/openexr -B $W/dl/openexr/b $dep_cmake -DOPENEXR_BUILD_TOOLS=OFF \
      -DOPENEXR_INSTALL_EXAMPLES=OFF >/dev/null
cmake --build $W/dl/openexr/b -j$J >/dev/null && cmake --install $W/dl/openexr/b >/dev/null

step "FFmpeg 8.1.4, LGPL (no GPL parts), shared, for the program to read videos"
fetch ffmpeg n8.1.4 https://github.com/FFmpeg/FFmpeg.git
cd $W/dl/ffmpeg
[ -f config.h ] || ./configure --prefix=$D --enable-shared --disable-static --disable-programs \
    --disable-doc --disable-autodetect --disable-avdevice --disable-avfilter --disable-debug \
    --install-name-dir='@rpath' --extra-cflags=-mmacosx-version-min=13.0 \
    --extra-ldflags=-mmacosx-version-min=13.0 > $W/ffmpeg_configure.log
grep -A1 "^License" $W/ffmpeg_configure.log
make -j$J >/dev/null && make install >/dev/null

step "our build (Metal, heatmaps)"
rm -rf $W/src && mkdir -p $W/src
tar -C $repo --exclude=./.venv --exclude='./build*' --exclude=./test_data --exclude=./test_media \
    --exclude=./videos --exclude=./dist -cf - . | tar -C $W/src -xf -
cd $W/src
$PY -m venv .venv && .venv/bin/pip install -q -r requirements.txt
# A fixed CPU level that every Apple Silicon Mac (M1 on) has, not the build
# Mac's.
cmake --preset macos -DCVVDP_METAL=ON -DCVVDP_HEATMAP=ON \
      -DHalide_TARGET=arm-64-osx-arm_dot_prod-arm_fp16 > $W/configure.log
cmake --build --preset macos-release --parallel $J > $W/build.log 2>&1 || { tail -30 $W/build.log; exit 1; }
echo "compiler warnings: $(grep -c 'warning:' $W/build.log || true)"
rm -rf $W/inst && cmake --install build-macos --prefix $W/inst > /dev/null
build-macos/cvvdp-halide -t images/blurry_parrot.png -r images/parrot.jpg | grep JOD   # 9.799390

step "package"
P=$W/pkg; S=$P/src/cvvdp_halide
rm -rf $P && mkdir -p $S
cp python/cvvdp_halide/*.py packaging/_cli.py $S/
cp -L $W/inst/lib/libcvvdp*.dylib $W/inst/bin/cvvdp-halide $S/
cp $W/inst/share/cvvdp-halide/*.json $S/
# FFmpeg's libraries, under the names the program asks for (@rpath/...).
for lib in $(otool -L $S/cvvdp-halide | awk '/@rpath\/lib(av|sw)/{print $1}'); do
  name=${lib#@rpath/}
  cp -L $D/lib/$name $S/$name
done
for lib in $S/lib*.dylib; do
  for dep in $(otool -L $lib | awk '/@rpath\/lib(av|sw)/{print $1}'); do
    [ -f $S/${dep#@rpath/} ] || cp -L $D/lib/${dep#@rpath/} $S/
  done
done
# Everything finds the others in its own folder (@loader_path).
for f in $S/cvvdp-halide $S/*.dylib; do
  for r in $(otool -l $f | awk '/LC_RPATH/{getline; getline; print $2}'); do
    install_name_tool -delete_rpath "$r" $f
  done
  install_name_tool -add_rpath @loader_path $f 2>/dev/null
  codesign --force -s - $f 2>/dev/null
done
chmod 755 $S/cvvdp-halide $S/*.dylib
# Every library they use must be in the package or part of macOS.
bad=$(for f in $S/cvvdp-halide $S/*.dylib; do otool -L $f | tail -n +2 | awk '{print $1}'; done |
      sort -u | grep -vE '^(/usr/lib/|/System/Library/|@rpath/)' || true)
[ -z "$bad" ] || { echo "not bundled: $bad"; exit 1; }
for dep in $(for f in $S/cvvdp-halide $S/*.dylib; do otool -L $f | awk '/@rpath\//{print $1}'; done | sort -u); do
  [ -f $S/${dep#@rpath/} ] || { echo "missing from the package: $dep"; exit 1; }
done
# The oldest macOS each file runs on must be 13 or older.
for f in $S/cvvdp-halide $S/*.dylib; do
  m=$(otool -l $f | awk '/LC_BUILD_VERSION/{getline; getline; getline; print $2}' | head -1)
  [ "$(printf '%s\n13.0\n' "$m" | sort -V | tail -1)" = "13.0" ] || { echo "$f needs macOS $m"; exit 1; }
done
echo "bundled: $(cd $S && ls *.dylib | tr '\n' ' ')"
# Licences
cp LICENSE $P/LICENSE
cp $W/dl/ffmpeg/COPYING.LGPLv2.1 $S/LICENSE.ffmpeg
cp $W/dl/openexr/LICENSE.md $S/LICENSE.openexr
cp $W/dl/Imath/LICENSE.md $S/LICENSE.imath
cp $W/dl/libpng/LICENSE $S/LICENSE.libpng
cp $W/dl/libjpeg-turbo/LICENSE.md $S/LICENSE.libjpeg-turbo
cp packaging/pyproject.toml packaging/pypi_description.md $P/
# The package's own program, run from a clean environment.
env -i $S/cvvdp-halide --version
env -i $S/cvvdp-halide -t images/blurry_parrot.png -r images/parrot.jpg | grep JOD

step "wheel"
$PY -m venv $W/pkgvenv && $W/pkgvenv/bin/pip install -q build wheel
cd $P && rm -rf dist && $W/pkgvenv/bin/python -m build --wheel >/dev/null
$W/pkgvenv/bin/wheel tags --remove --platform-tag macosx_13_0_arm64 dist/*-py3-none-any.whl
cp dist/*macosx_13_0_arm64*.whl $out/
ls -l $out/*macosx_13_0_arm64*.whl
step DONE
