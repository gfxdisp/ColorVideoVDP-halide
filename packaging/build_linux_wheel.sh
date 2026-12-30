#!/bin/bash
# Builds the Linux wheel inside PyPA's manylinux_2_28 Docker image (AlmaLinux
# 8, glibc 2.28), so it installs on any Linux with glibc 2.28 or newer (e.g.
# university clusters with older systems), not only on the machine it was
# built on. See publish_release.md.
#
# Usage, on a Linux machine with Docker, from the repository folder:
#     bash packaging/build_linux_wheel.sh [output folder]   (default: dist/)
# The code is copied into the container, so the repository's own build
# folders aren't touched. No GPU is needed to build.
set -e
repo=$(cd "$(dirname "$0")/.." && pwd)
out=$(mkdir -p "${1:-$repo/dist}" && cd "${1:-$repo/dist}" && pwd)
docker=docker
$docker info >/dev/null 2>&1 || docker="sudo docker"
$docker run --rm -v "$repo":/src:ro -v "$out":/out \
    -e OWNER="$(id -u):$(id -g)" \
    quay.io/pypa/manylinux_2_28_x86_64 bash /src/packaging/manylinux_build.sh
ls -l "$out"/*manylinux_2_28*.whl
