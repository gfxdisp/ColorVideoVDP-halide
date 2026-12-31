#!/bin/bash
# Runs inside quay.io/pypa/manylinux_2_28_x86_64, started by
# build_linux_wheel.sh, with the repository at /src (read-only) and the
# output folder at /out. Builds the image libraries and an LGPL FFmpeg from
# source (AlmaLinux 8's are too old or missing), then our library and
# program, and makes the wheel.
set -e
step() { echo "==== $1 $(date +%T)"; }
export PATH=/opt/python/cp312-cp312/bin:$PATH
J=$(nproc)
D=/opt/deps

step "system packages"
dnf install -y -q zlib-devel libpng-devel libjpeg-turbo-devel >/dev/null
dnf install -y -q nasm >/dev/null 2>&1 || true
if ! command -v nasm >/dev/null; then
  cd /tmp && curl -sL https://www.nasm.us/pub/nasm/releasebuilds/2.16.03/nasm-2.16.03.tar.gz | tar xz
  cd nasm-2.16.03 && ./configure -q --prefix=/usr/local && make -j$J >/dev/null && make install >/dev/null
fi

step "Imath and OpenEXR 3.1"
cd /tmp
git clone -q --depth 1 -b v3.1.12 https://github.com/AcademySoftwareFoundation/Imath.git
cmake -S Imath -B Imath/b -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$D -DBUILD_TESTING=OFF >/dev/null
cmake --build Imath/b -j$J >/dev/null && cmake --install Imath/b >/dev/null
git clone -q --depth 1 -b v3.1.13 https://github.com/AcademySoftwareFoundation/openexr.git
cmake -S openexr -B openexr/b -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$D -DCMAKE_PREFIX_PATH=$D \
      -DBUILD_TESTING=OFF -DOPENEXR_BUILD_TOOLS=OFF -DOPENEXR_INSTALL_EXAMPLES=OFF >/dev/null
cmake --build openexr/b -j$J >/dev/null && cmake --install openexr/b >/dev/null

step "FFmpeg 8.1.4, LGPL (no GPL parts), for the program to read videos"
git clone -q --depth 1 -b n8.1.4 https://github.com/FFmpeg/FFmpeg.git /tmp/ffmpeg-src
cd /tmp/ffmpeg-src
./configure --prefix=/opt/ffmpeg --enable-shared --disable-static --disable-programs --disable-doc \
    --disable-autodetect --disable-avdevice --disable-avfilter --disable-debug > /tmp/ffmpeg_configure.log
grep -A1 "^License" /tmp/ffmpeg_configure.log
make -j$J >/dev/null && make install >/dev/null

step "our build (CUDA, Vulkan, OpenCL, heatmaps)"
mkdir -p /tmp/src
tar -C /src --exclude=./.venv --exclude='./build-*' --exclude=./test_data --exclude=./test_media \
    --exclude=./videos --exclude=./.vcpkg --exclude=./dist -cf - . | tar -C /tmp/src -xf -
cd /tmp/src
python -m venv .venv && .venv/bin/pip install -q -r requirements.txt
export PKG_CONFIG_PATH=/opt/ffmpeg/lib/pkgconfig:$D/lib64/pkgconfig:$D/lib/pkgconfig
export CMAKE_PREFIX_PATH=$D
export LD_LIBRARY_PATH=/opt/ffmpeg/lib:$D/lib64:$D/lib
# A fixed CPU level, AVX2 (every x86-64 CPU from about 2013 on), not the
# build machine's: otherwise a build on a server with AVX-512 crashes on most
# desktops and laptops. AVX-512 was measured to give no speed-up here.
cmake --preset linux -DCVVDP_CUDA=ON -DCVVDP_VULKAN=ON -DCVVDP_OPENCL=ON -DCVVDP_HEATMAP=ON \
      -DHalide_TARGET=x86-64-linux-avx-avx2-f16c-fma-sse41 > /tmp/configure.log
cmake --build --preset linux-release --parallel $J > /tmp/build.log 2>&1 || { tail -30 /tmp/build.log; exit 1; }
echo "compiler warnings: $(grep -c 'warning:' /tmp/build.log || true)"
# No AVX-512 instructions (they use the %zmm registers) anywhere in the library.
zmm=$(objdump -d build-linux/libcvvdp.so | grep -c '%zmm' || true)
echo "AVX-512 instructions: $zmm"
[ "$zmm" = 0 ] || { echo "the library needs AVX-512: check Halide_TARGET"; exit 1; }
cmake --install build-linux --prefix /tmp/inst > /dev/null
build-linux/cvvdp-halide -t images/blurry_parrot.png -r images/parrot.jpg | grep JOD   # 9.799390

step "package"
P=/tmp/pkg; S=$P/src/cvvdp_halide
mkdir -p $S
cp python/cvvdp_halide/*.py packaging/_cli.py $S/
cp build-linux/libcvvdp.so build-linux/cvvdp-halide $S/
cp /tmp/inst/share/cvvdp-halide/*.json $S/
# Every shared library the program and library need, except the ones every
# Linux system has (glibc, libstdc++, libgcc).
keep='^(linux-vdso|ld-linux|libc\.so|libm\.so|libdl\.so|libpthread\.so|librt\.so|libstdc\+\+\.so|libgcc_s\.so)'
for bin in $S/cvvdp-halide $S/libcvvdp.so; do ldd $bin | awk '/=> \//{print $1, $3}'; done | sort -u |
while read name path; do
  echo "$name" | grep -qE "$keep" && continue
  cp -L "$path" "$S/$name"; echo "bundled $name"
done
chmod 755 $S/cvvdp-halide $S/*.so*
# --force-rpath: DT_RPATH, which LD_LIBRARY_PATH can't override (RUNPATH can
# be), so the wheel always uses its own libraries, never an older libcvvdp.so
# found through LD_LIBRARY_PATH.
for f in $S/*.so* $S/cvvdp-halide; do patchelf --force-rpath --set-rpath '$ORIGIN' "$f"; done
# Licences
cp LICENSE $P/LICENSE
cp /tmp/ffmpeg-src/COPYING.LGPLv2.1 $S/LICENSE.ffmpeg
cp /tmp/openexr/LICENSE.md $S/LICENSE.openexr
cp /tmp/Imath/LICENSE.md $S/LICENSE.imath
for f in /usr/share/licenses/libpng*/LICENSE /usr/share/doc/libpng*/LICENSE; do [ -f "$f" ] && { cp "$f" $S/LICENSE.libpng; break; }; done
for f in /usr/share/licenses/libjpeg-turbo*/LICENSE.md /usr/share/doc/libjpeg-turbo*/LICENSE.md; do [ -f "$f" ] && { cp "$f" $S/LICENSE.libjpeg-turbo; break; }; done
for f in /usr/share/licenses/zlib*/* /usr/share/doc/zlib*/README; do [ -f "$f" ] && { cp "$f" $S/LICENSE.zlib; break; }; done
cp packaging/pyproject.toml packaging/pypi_description.md $P/
# The newest glibc symbol must be 2.28 or older, or the wheel won't install
# where it's meant to.
newest=$(for f in $S/*.so* $S/cvvdp-halide; do objdump -T "$f" | grep -o 'GLIBC_[0-9.]*'; done | sort -uV | tail -1)
echo "newest glibc needed: $newest"
[ "$(printf '%s\nGLIBC_2.28\n' "$newest" | sort -V | tail -1)" = "GLIBC_2.28" ] || { echo "too new for manylinux_2_28"; exit 1; }

step "wheel"
pip install -q build wheel
cd $P && python -m build --wheel >/dev/null
wheel tags --remove --platform-tag manylinux_2_28_x86_64 dist/*-py3-none-any.whl
cp dist/*manylinux_2_28*.whl /out/
chown "$OWNER" /out/*manylinux_2_28*.whl
auditwheel show /out/*manylinux_2_28*.whl 2>&1 | head -4
step DONE
