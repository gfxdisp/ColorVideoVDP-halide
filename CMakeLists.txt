cmake_minimum_required(VERSION 3.28)
# vcpkg's FindFFMPEG passes NAMES "": the same either way, but CMake 3.31+
# warns unless it's told which behaviour to use.
if (POLICY CMP0174)
  cmake_policy(SET CMP0174 NEW)
endif ()
# The Windows preset uses vcpkg from .vcpkg in this folder (see README.md);
# say how to get it if it's missing (before project(), which loads it).
if (CMAKE_TOOLCHAIN_FILE AND NOT EXISTS "${CMAKE_TOOLCHAIN_FILE}")
  message(FATAL_ERROR "No vcpkg at ${CMAKE_TOOLCHAIN_FILE}: in this folder, run\n"
                      "  git clone https://github.com/microsoft/vcpkg .vcpkg")
endif ()
# The release's version is set in include/cvvdp.h (CVVDP_VERSION_MAJOR, _MINOR,
# _PATCH), the one place it's written; read from there. It's given to other
# builds by cvvdp.pc (below).
file(STRINGS include/cvvdp.h version_lines REGEX "^#define CVVDP_VERSION_(MAJOR|MINOR|PATCH) ")
foreach (part IN ITEMS MAJOR MINOR PATCH)
  string(REGEX MATCH "CVVDP_VERSION_${part} ([0-9]+)" match "${version_lines}")
  if (NOT match)
    message(FATAL_ERROR "CVVDP_VERSION_${part} not found in include/cvvdp.h")
  endif ()
  set(version_${part} ${CMAKE_MATCH_1})
endforeach ()
project(cvvdp-halide VERSION ${version_MAJOR}.${version_MINOR}.${version_PATCH}
        LANGUAGES C CXX)  # C: tests/api_check.c
# The Python package says its release in python/cvvdp_halide/_version.py (it
# warns if the library it loads is another): the same, or a release would mix
# them.
file(STRINGS python/cvvdp_halide/_version.py python_version REGEX "^__version__ = ")
if (NOT python_version STREQUAL "__version__ = \"${PROJECT_VERSION}\"")
  message(FATAL_ERROR "python/cvvdp_halide/_version.py says ${python_version}, but "
                      "include/cvvdp.h says ${PROJECT_VERSION}: make them the same")
endif ()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Halide, from the halide pip package in .venv in this folder (see
# requirements.txt): the venv's Python says where the package is
# (halide.install_dir()), and its CMake files are in lib/cmake there (lib64
# on Linux). -DHalide_DIR=<folder with HalideConfig.cmake> uses another Halide.
if (NOT Halide_DIR)
  if (WIN32)
    set(venv_python "${CMAKE_SOURCE_DIR}/.venv/Scripts/python.exe")
    set(make_venv "py -3.12 -m venv .venv")
    set(install_requirements ".venv\\Scripts\\pip install -r requirements.txt")
  else ()
    set(venv_python "${CMAKE_SOURCE_DIR}/.venv/bin/python")
    set(make_venv "python3 -m venv .venv")
    set(install_requirements ".venv/bin/pip install -r requirements.txt")
  endif ()
  if (NOT EXISTS "${venv_python}")
    message(FATAL_ERROR "No Python venv at ${CMAKE_SOURCE_DIR}/.venv: make it and install the "
                        "requirements (see README.md):\n"
                        "  ${make_venv}\n"
                        "  ${install_requirements}")
  endif ()
  execute_process(COMMAND "${venv_python}" -c "import halide; print(halide.install_dir())"
                  OUTPUT_VARIABLE halide_package OUTPUT_STRIP_TRAILING_WHITESPACE
                  RESULT_VARIABLE halide_found ERROR_QUIET)
  if (NOT halide_found EQUAL 0)
    message(FATAL_ERROR "The venv (${CMAKE_SOURCE_DIR}/.venv) has no halide package: run\n"
                        "  ${install_requirements}")
  endif ()
  file(TO_CMAKE_PATH "${halide_package}" halide_package)
  foreach (libdir IN ITEMS lib lib64)
    if (EXISTS "${halide_package}/${libdir}/cmake/Halide/HalideConfig.cmake")
      # (FORCE: replaces a "not found" left by an earlier failed configure.)
      set(Halide_DIR "${halide_package}/${libdir}/cmake/Halide" CACHE PATH "Halide's CMake files"
          FORCE)
      set(HalideAutoschedulers_DIR "${halide_package}/${libdir}/cmake/HalideAutoschedulers"
          CACHE PATH "Halide's autoscheduler CMake files" FORCE)
    endif ()
  endforeach ()
  message(STATUS "Halide: ${Halide_DIR}")
endif ()
# Halide 22 or newer: Halide 21's Vulkan backend passes bool kernel arguments
# (including comparisons it hoists out of kernels) in an invalid layout, so
# Vulkan pipelines read wrong values and give wrong JODs (Halide issue #9471,
# fixed by PR #9547 in Halide 22). tests/vulkan_check part F checks for it.
find_package(Halide 22 REQUIRED)
# PNG/JPEG must be found before Halide::ImageIO is used: that target only
# enables formats whose CMake targets exist.
find_package(PNG REQUIRED)
find_package(JPEG REQUIRED)
# FFmpeg (libavformat, libavcodec, libavutil, libswscale), for reading videos
# and writing heatmap videos (with FFmpeg's own mpeg4 encoder, so no GPL parts
# are needed). Like PNG and JPEG:
#   Windows: from vcpkg (vcpkg.json; the preset uses it from .vcpkg), with
#     its FindFFMPEG.
#   Linux: the distribution's packages (Ubuntu: apt install libavformat-dev
#     libavcodec-dev libavutil-dev libswscale-dev), found with pkg-config.
# Both set FFMPEG_INCLUDE_DIRS, FFMPEG_LIBRARY_DIRS and FFMPEG_LIBRARIES.
if (WIN32)
  find_package(FFMPEG REQUIRED)
else ()
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(FFMPEG REQUIRED libavformat libavcodec libavutil libswscale)
endif ()
# OpenEXR, for the program to read .exr images (HDR, linear float values, as
# the official reads them with pyexr). Found through its CMake package on
# every platform: vcpkg on Windows; Linux: apt install libopenexr-dev;
# macOS: brew install openexr. Only the program uses it, not the library.
find_package(OpenEXR CONFIG REQUIRED)

# ---- Parameters and display models: data/*.json -----------------------------
# Read by the library at run time, from next to the library (copied there
# after each build of cvvdp, below) or from config_paths:
# cvvdp_parameters.json (0.6.0) and cvvdp_parameters-0_5_8.json (0.5.8),
# pycvvdp's files unchanged (src/lib/parameters.cpp); display_models.json and
# color_spaces.json (src/lib/display_model.cpp).

# ---- CSF table: data/csf_lut_weber_fixed_size.json -> csf_lut.h ---------------
include(cmake/generate_csf_lut.cmake)
cvvdp_generate_csf_lut("${CMAKE_SOURCE_DIR}/data/csf_lut_weber_fixed_size.json"
                       "${CMAKE_BINARY_DIR}/generated/csf_lut.h")

# ---- Build-time: generators -> static libraries + headers ------------------
# Each generator links libHalide and runs during the build, emitting one
# library + header per pipeline, compiled for Halide_TARGET (default: this
# machine's CPU). Two generators, so a change to one file only rebuilds its
# own pipelines:
#   cvvdp_colour.generator  stages 1-3 (input -> A, RG, YV): small pipelines
#   cvvdp_metric.generator  stages 4-10 (A, RG, YV -> Q, heatmap): the big ones
# (src/generators/cvvdp_generator_old.cpp is the old single generator, kept
# for reference only; it isn't built.)
add_halide_generator(cvvdp_colour.generator SOURCES src/generators/cvvdp_colour_generator.cpp)
add_halide_generator(cvvdp_metric.generator SOURCES src/generators/cvvdp_metric_generator.cpp)
foreach (generator IN ITEMS cvvdp_colour.generator cvvdp_metric.generator)
  # The Halide install is Release-only, so the generators always use the
  # Release C++ runtime; otherwise Debug builds fail to link them.
  set_target_properties(${generator} PROPERTIES MSVC_RUNTIME_LIBRARY MultiThreadedDLL)
  target_include_directories(${generator} PRIVATE src/lib  # cvvdp_params.h, eotf.h
                             "${CMAKE_BINARY_DIR}/generated")  # csf_lut.h
endforeach ()

# Profiling: with -DCVVDP_PROFILE=ON, the frame pipelines are built with
# Halide's profiler, which prints the time spent in each Func when the
# program exits. Off by default: it slows the pipeline down a little.
option(CVVDP_PROFILE "Build the frame pipelines with Halide's profiler" OFF)

# GPUs: the video pipelines (the colour pipelines and cvvdp_frame, and with
# CVVDP_HEATMAP cvvdp_frame_heatmap; on the CPU as cvvdp_colour_*_cpu_* and
# cvvdp_frame_cpu) are also built for each GPU API that's on, as
# cvvdp_colour_*_<api>_* and cvvdp_frame_<api>, and the library picks CPU or
# GPU when it runs (the device).
# Every pipeline's name says its device (_cpu, _cuda, ...): the plain names
# would clash with cvvdp.h (cvvdp_frame is its frame type). Halide generates the GPU code itself, so
# building needs no CUDA toolkit, Vulkan SDK or OpenCL SDK; running needs only the GPU
# driver.
#   CVVDP_CUDA (on by default, except on macOS, which has no NVIDIA driver):
#     NVIDIA GPUs of compute capability 6.1 (GTX 10xx) or newer (below).
#   CVVDP_METAL (on by default on macOS; macOS only): Apple's GPU API, for
#     the Mac's own GPU.
#   CVVDP_VULKAN (off by default; experimental): any GPU with a Vulkan 1.3
#     driver (NVIDIA, AMD, Intel), with 8- and 16-bit storage (for the
#     input samples).
#   CVVDP_OPENCL (off by default; experimental): any GPU with an OpenCL
#     driver that has float16 (the cl_khr_fp16 extension, for the float16
#     ring buffers): most AMD and Intel GPUs, but not NVIDIA's OpenCL.
if (APPLE)
  set(cuda_default OFF)
  set(metal_default ON)
else ()
  set(cuda_default ON)
  set(metal_default OFF)
endif ()
option(CVVDP_CUDA "Also build CUDA versions of the video pipelines" ${cuda_default})
option(CVVDP_METAL "Also build Metal versions of the video pipelines (macOS only)" ${metal_default})
option(CVVDP_VULKAN "Also build Vulkan versions of the video pipelines (experimental)" OFF)
option(CVVDP_OPENCL "Also build OpenCL versions of the video pipelines (experimental)" OFF)
if (CVVDP_METAL AND NOT APPLE)
  message(FATAL_ERROR "CVVDP_METAL is only for macOS: configure with -DCVVDP_METAL=OFF")
endif ()

# The CUDA pipelines are always built for compute capability 6.1 (Pascal,
# GTX 10xx). Halide embeds PTX, which the NVIDIA driver compiles for the GPU
# it runs on, so they run on 6.1 and every newer GPU, at the same speed:
# building for 8.6 gave the same PTX apart from its .version/.target lines.
# A GPU older than 6.1 is skipped (cvvdp.cpp's cuda_too_old).
set(cuda_capability 61)
set(cuda_features cuda cuda_capability_${cuda_capability})
# (Metal has float16 and 8/16-bit types built in: no extra features.)
set(metal_features metal)
# vk_float16: the ring buffers are float16 (see the colour pipelines below).
set(vulkan_features vulkan vk_int8 vk_int16 vk_float16 vk_v13)
# cl_half: the ring buffers are float16; Halide won't build OpenCL code that
# stores float16 without it, and it then needs a GPU with cl_khr_fp16.
set(opencl_features opencl cl_half)
set(gpu_apis "")
if (CVVDP_CUDA)
  list(APPEND gpu_apis cuda)
endif ()
if (CVVDP_METAL)
  list(APPEND gpu_apis metal)
endif ()
if (CVVDP_VULKAN)
  list(APPEND gpu_apis vulkan)
endif ()
if (CVVDP_OPENCL)
  list(APPEND gpu_apis opencl)
endif ()
# Heatmaps (--heatmap): with CVVDP_HEATMAP off, none of the heatmap pipelines
# are built (cvvdp_frame_heatmap_cpu, cvvdp_image_heatmap_cpu, and each GPU's
# cvvdp_frame_heatmap_<api>), for quicker builds, and --heatmap gives an
# error.
option(CVVDP_HEATMAP "Build the heatmap pipelines (--heatmap)" ON)

# Autoscheduling (off by default; the windows-auto preset turns it on, in
# build-auto/): the pipelines are scheduled by Halide's autoschedulers instead
# of the hand-written schedules, to compare their speed. Each generator's
# schedule() then only gives the typical input sizes (1920x1080).
#   CPU pipelines: Adams2019, for 16 CPU threads, with beam size 1 (a greedy
#     search: at each step it keeps only the best-looking choice). The
#     default (32) took over an hour on cvvdp_frame alone without finishing.
#   CUDA pipelines: Mullapudi2016, with its (experimental) GPU schedules
#     on, for a GPU with 15 SMs (GTX 1070). Neither GPU autoscheduler works
#     here in Halide 22.1.0: this one fails on every CUDA pipeline (an
#     internal error, "iter != m.end()"), and Anderson2021 crashes on
#     cvvdp_frame_cuda. So for now build-auto is built with CVVDP_CUDA=OFF.
# Only the pipelines the benchmark uses are set up for it, so heatmaps,
# Metal, Vulkan and OpenCL must be off.
option(CVVDP_AUTOSCHEDULE "Schedule the pipelines with Halide's autoschedulers" OFF)
# Each is the AUTOSCHEDULER argument and its parameters (added to the
# libraries' PARAMS below); empty without CVVDP_AUTOSCHEDULE.
set(cpu_autoscheduler "")
set(cpu_autoschedule_params "")
set(cuda_autoscheduler "")
set(cuda_autoschedule_params "")
if (CVVDP_AUTOSCHEDULE)
  if (CVVDP_HEATMAP OR CVVDP_METAL OR CVVDP_VULKAN OR CVVDP_OPENCL)
    message(FATAL_ERROR "CVVDP_AUTOSCHEDULE needs CVVDP_HEATMAP=OFF, CVVDP_METAL=OFF, "
                        "CVVDP_VULKAN=OFF and CVVDP_OPENCL=OFF")
  endif ()
  set(cpu_autoscheduler AUTOSCHEDULER Halide::Adams2019)
  set(cpu_autoschedule_params autoscheduler.parallelism=16 autoscheduler.beam_size=1)
  set(cuda_autoscheduler AUTOSCHEDULER Halide::Mullapudi2016)
  set(cuda_autoschedule_params autoscheduler.parallelism=15
      autoscheduler.experimental_gpu_schedule=1)
endif ()

# One Halide runtime shared by all the pipelines, with whatever the
# pipelines need: the profiler, each GPU API's device interface. For the same
# CPU as the pipelines: Halide_TARGET (default: this machine's CPU), e.g. a
# fixed x86-64-linux-avx-avx2-f16c-fma-sse41 for wheels that run anywhere.
set(runtime_target ${Halide_TARGET})
set(frame_features "")
if (CVVDP_PROFILE)
  string(APPEND runtime_target "-profile")
  list(APPEND frame_features profile)
endif ()
foreach (api IN LISTS gpu_apis)
  foreach (feature IN LISTS ${api}_features)
    string(APPEND runtime_target "-${feature}")
  endforeach ()
endforeach ()
add_halide_runtime(cvvdp_runtime TARGETS ${runtime_target})

# The colour pipelines (stages 1-3, one video or image per call):
# cvvdp_colour_yuv_cpu_* (Y'CbCr video frames) and cvvdp_colour_rgb_cpu_*
# (images, R'G'B' video frames), each for 8-bit (_u8) and 16-bit (_u16)
# samples, and RGB also for float16 (_f16) and float32 (_f32) samples; and
# for each GPU API, cvvdp_colour_yuv_<api>_* and cvvdp_colour_rgb_<api>_*
# (images use the CPU ones). Each generator's schedule() picks the GPU
# schedule when the target has a GPU.
# Output type (dkl.type): float16. The temporal filter's stored frames (the
# ring buffers, fl frames each of test and reference) and images' A, RG, YV
# are float16, which halves their memory (e.g. 1080p at 60 fps: ~850 MB ->
# ~425 MB) and changes the per-frame Q by under 0.04%. The metric pipelines
# read float16 and do all their maths in float32.
set(cvvdp_pipelines "")
set(yuv_sample_types u8 u16)
set(rgb_sample_types u8 u16 f16 f32)
foreach (format IN ITEMS yuv rgb)
  foreach (bits IN LISTS ${format}_sample_types)
    add_halide_library(cvvdp_colour_${format}_cpu_${bits} FROM cvvdp_colour.generator
                       GENERATOR cvvdp_colour_${format}_${bits}
                       ${cpu_autoscheduler}
                       PARAMS dkl.type=float16 ${cpu_autoschedule_params}
                       USE_RUNTIME cvvdp_runtime)
    list(APPEND cvvdp_pipelines cvvdp_colour_${format}_cpu_${bits})
    foreach (api IN LISTS gpu_apis)
      add_halide_library(cvvdp_colour_${format}_${api}_${bits} FROM cvvdp_colour.generator
                         GENERATOR cvvdp_colour_${format}_${bits}
                         FEATURES ${${api}_features}
                         ${${api}_autoscheduler}
                         PARAMS dkl.type=float16 ${${api}_autoschedule_params}
                         USE_RUNTIME cvvdp_runtime)
      list(APPEND cvvdp_pipelines cvvdp_colour_${format}_${api}_${bits})
    endforeach ()
  endforeach ()
endforeach ()

# The metric pipelines (stages 4-10, from A, RG, YV; all float, so one version
# each): cvvdp_frame_cpu (video frames), cvvdp_frame_heatmap_cpu (video frames,
# with a heatmap), cvvdp_image_cpu and cvvdp_image_heatmap_cpu (images); and
# for each GPU
# API, cvvdp_frame_<api> and cvvdp_frame_heatmap_<api> (the image pipelines
# are CPU only).
set(metric_pipelines frame image)
if (CVVDP_HEATMAP)
  list(APPEND metric_pipelines frame_heatmap image_heatmap)
endif ()
foreach (pipeline IN LISTS metric_pipelines)
  set(features "")
  # The frame pipelines read the float16 ring buffers (test_ring.type,
  # ref_ring.type).
  set(ring_params "")
  if (pipeline MATCHES "^frame")
    set(features ${frame_features})
    set(ring_params test_ring.type=float16 ref_ring.type=float16)
  endif ()
  if (features)
    set(features FEATURES ${features})
  endif ()
  add_halide_library(cvvdp_${pipeline}_cpu FROM cvvdp_metric.generator
                     GENERATOR cvvdp_${pipeline}
                     ${features}
                     ${cpu_autoscheduler}
                     PARAMS ${ring_params} ${cpu_autoschedule_params}
                     USE_RUNTIME cvvdp_runtime)
  list(APPEND cvvdp_pipelines cvvdp_${pipeline}_cpu)
  if (pipeline MATCHES "^frame")
    foreach (api IN LISTS gpu_apis)
      add_halide_library(cvvdp_${pipeline}_${api} FROM cvvdp_metric.generator
                         GENERATOR cvvdp_${pipeline}
                         FEATURES ${${api}_features} ${frame_features}
                         ${${api}_autoscheduler}
                         PARAMS ${ring_params} ${${api}_autoschedule_params}
                         USE_RUNTIME cvvdp_runtime)
      list(APPEND cvvdp_pipelines cvvdp_${pipeline}_${api})
    endforeach ()
  endif ()
endforeach ()

# ---- Run-time: the library and the program ----------------------------------
# No Halide::Halide here: they only need the generated pipelines and their
# runtime, not the large LLVM-based Halide.dll.
#
# cvvdp_core (static, internal): the model's C++ code (src/lib) with every
# pipeline and the Halide runtime. The cvvdp library (the C API,
# include/cvvdp.h) is built from it, and the test tools link it to reach the
# C++ functions directly. Position-independent, so it can go into a shared
# library on Linux and macOS.
add_library(cvvdp_core STATIC src/lib/display_model.cpp src/lib/config_files.cpp
            src/lib/parameters.cpp src/lib/temporal.cpp src/lib/bands.cpp src/lib/csf.cpp
            src/lib/masking.cpp src/lib/cuda_memory_pool.cpp)
set_target_properties(cvvdp_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(cvvdp_core PUBLIC ${cvvdp_pipelines} cvvdp_runtime)
# dladdr (display_model.cpp finds the library's own folder with it): libdl on
# older Linux; empty on Windows and where it's part of libc.
target_link_libraries(cvvdp_core PUBLIC ${CMAKE_DL_LIBS})
# src/lib: the library's headers, for the test tools that use cvvdp_core's
# C++ functions directly.
# include: the display models are the C API's cvvdp_display_model (cvvdp.h).
target_include_directories(cvvdp_core PUBLIC src/lib include "${CMAKE_BINARY_DIR}/generated")
# third_party: nlohmann/json (one header, MIT licence, copied into the repo),
# which display_model.cpp and parameters.cpp read the JSON files with.
target_include_directories(cvvdp_core PRIVATE third_party)
# What this build has, for the code that picks the pipelines (PUBLIC: for
# src/lib/cvvdp.cpp, in the cvvdp library).
if (CVVDP_PROFILE)
  target_compile_definitions(cvvdp_core PUBLIC CVVDP_PROFILE)  # prints the profiler's report
endif ()
if (CVVDP_HEATMAP)
  target_compile_definitions(cvvdp_core PUBLIC CVVDP_HEATMAP)  # the heatmap pipelines
endif ()
if (CVVDP_CUDA)
  # The CUDA pipelines, and the compute capability they're built for (the
  # library refuses older GPUs with a clear message).
  target_compile_definitions(cvvdp_core PUBLIC CVVDP_CUDA
                             CVVDP_CUDA_CAPABILITY=${cuda_capability})
endif ()
if (CVVDP_METAL)
  target_compile_definitions(cvvdp_core PUBLIC CVVDP_METAL)  # the Metal pipelines
endif ()
if (CVVDP_VULKAN)
  target_compile_definitions(cvvdp_core PUBLIC CVVDP_VULKAN)  # the Vulkan pipelines
endif ()
if (CVVDP_OPENCL)
  target_compile_definitions(cvvdp_core PUBLIC CVVDP_OPENCL)  # the OpenCL pipelines
endif ()

# cvvdp, the library (shared: cvvdp.dll, libcvvdp.so, libcvvdp.dylib): the C
# interface in include/cvvdp.h (src/lib/cvvdp.cpp) over cvvdp_core. Only the
# functions marked CVVDP_API are exported: on Windows the DLL exports only
# those; on Linux and macOS everything else is hidden, and on Linux the
# static libraries' symbols too (--exclude-libs), so the Halide runtime inside
# can't clash with another one (e.g. Python's halide package).
add_library(cvvdp SHARED src/lib/cvvdp.cpp)
target_include_directories(cvvdp PUBLIC include)
target_link_libraries(cvvdp PRIVATE cvvdp_core)
# CVVDP_BUILDING_SHARED: cvvdp.h's CVVDP_API exports; programs that use the
# DLL get CVVDP_USING_SHARED, which imports.
target_compile_definitions(cvvdp PRIVATE CVVDP_BUILDING_SHARED INTERFACE CVVDP_USING_SHARED)
set_target_properties(cvvdp PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_link_options(cvvdp PRIVATE "LINKER:--exclude-libs,ALL")
endif ()
# The parameters and display models, read at run time from the library's
# own folder (also the folder of the programs built here, which link
# cvvdp_core directly).
add_custom_command(TARGET cvvdp POST_BUILD
                   COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                           "${CMAKE_SOURCE_DIR}/data/cvvdp_parameters.json"
                           "${CMAKE_SOURCE_DIR}/data/cvvdp_parameters-0_5_8.json"
                           "${CMAKE_SOURCE_DIR}/data/display_models.json"
                           "${CMAKE_SOURCE_DIR}/data/color_spaces.json"
                           "$<TARGET_FILE_DIR:cvvdp>"
                   COMMENT "Copying the parameter and display JSON files next to the library")

# cvvdp-halide, the command-line program (src/cli): reads the arguments and
# the files (FFmpeg for videos, PNG/JPEG for images, OpenEXR for .exr), scores
# them with the cvvdp library (only through cvvdp.h) and writes the results.
# Halide::Runtime only for HalideBuffer.h (the frame buffers; header-only),
# Halide::ImageIO and Halide::Tools for reading and writing PNG/JPEG files.
add_executable(cvvdp-halide src/cli/main.cpp src/cli/video_reader.cpp src/cli/image_sequence.cpp
               src/cli/wildcards.cpp src/cli/video_writer.cpp)
target_link_libraries(cvvdp-halide PRIVATE cvvdp Halide::Runtime Halide::ImageIO Halide::Tools
                      OpenEXR::OpenEXR)
target_include_directories(cvvdp-halide PRIVATE src/cli ${FFMPEG_INCLUDE_DIRS})
target_link_directories(cvvdp-halide PRIVATE ${FFMPEG_LIBRARY_DIRS})
target_link_libraries(cvvdp-halide PRIVATE ${FFMPEG_LIBRARIES})

foreach (target IN ITEMS cvvdp_core cvvdp cvvdp-halide)
  if (MSVC)
    target_compile_options(${target} PRIVATE /W4 /permissive-)
  else ()
    target_compile_options(${target} PRIVATE -Wall -Wextra)
  endif ()
endforeach ()

# ---- Installing (Linux and macOS): cmake --install <build folder> ------------
# The usual layout under the install prefix (CMAKE_INSTALL_PREFIX or --prefix):
#   bin/cvvdp-halide, lib/libcvvdp.so (.dylib), include/cvvdp.h, the JSON
#   files in share/cvvdp-halide/, where the library looks for them
#   (../share/cvvdp-halide from its own folder; src/lib/config_files.h), and
#   lib/pkgconfig/cvvdp.pc, which tells other builds (e.g. FFmpeg's configure,
#   through pkg-config) where the header and library are.
# The installed program finds the library through its rpath (../lib). Windows
# has no install rules: there the JSON files stay next to the DLL.
if (NOT WIN32)
  include(GNUInstallDirs)
  if (APPLE)
    set_target_properties(cvvdp-halide PROPERTIES INSTALL_RPATH "@loader_path/../${CMAKE_INSTALL_LIBDIR}")
  else ()
    set_target_properties(cvvdp-halide PROPERTIES INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
  endif ()
  install(TARGETS cvvdp cvvdp-halide
          RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
          LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}")
  install(FILES include/cvvdp.h DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
  install(FILES data/cvvdp_parameters.json data/cvvdp_parameters-0_5_8.json
                data/display_models.json data/color_spaces.json
          DESTINATION "${CMAKE_INSTALL_DATADIR}/cvvdp-halide")
  # cvvdp.pc is written when installing, not configuring, so that its paths
  # are the install's prefix, including one given by cmake --install --prefix.
  # The first part passes it this configure's values; the second fills in
  # cmake/cvvdp.pc.in, and adds the file to install_manifest.txt.
  install(CODE "set(cvvdp_pc_libdir \"${CMAKE_INSTALL_LIBDIR}\")
                set(cvvdp_pc_includedir \"${CMAKE_INSTALL_INCLUDEDIR}\")
                set(cvvdp_pc_version \"${PROJECT_VERSION}\")
                set(cvvdp_pc_template \"${CMAKE_CURRENT_SOURCE_DIR}/cmake/cvvdp.pc.in\")")
  install(CODE [[
    file(READ "${cvvdp_pc_template}" template)
    string(CONFIGURE "${template}" content @ONLY)
    set(pc_file "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/${cvvdp_pc_libdir}/pkgconfig/cvvdp.pc")
    message(STATUS "Installing: ${pc_file}")
    file(WRITE "${pc_file}" "${content}")
    list(APPEND CMAKE_INSTALL_MANIFEST_FILES "${pc_file}")
  ]])
endif ()

# ---- Tests (run with: ctest --preset release) --------------------------------
enable_testing()

# Developer tool: runs stages 1-3 on a video's first frame and saves the
# result, for tests/compare_colour.py.
add_executable(dump_colour tests/dump_colour.cpp src/cli/video_reader.cpp)
target_include_directories(dump_colour PRIVATE src/cli ${FFMPEG_INCLUDE_DIRS})
target_link_directories(dump_colour PRIVATE ${FFMPEG_LIBRARY_DIRS})
target_link_libraries(dump_colour PRIVATE cvvdp_core ${FFMPEG_LIBRARIES})

# The debug pipelines (cvvdp_temporal_debug, cvvdp_pyramid_debug,
# cvvdp_csf_debug, cvvdp_masking_debug), their dump tools and the tests that
# use them are commented out for now, to keep builds quick. Uncomment this
# block and the matching tests below to bring them back.
# # Stages 1-4 for tests/compare_temporal.py: a test-only pipeline that outputs
# # stage 4's result, and a tool that runs videos through it like main does.
# foreach (bits IN ITEMS u8 u16)
#   add_halide_library(cvvdp_temporal_debug_${bits} FROM cvvdp.generator
#                      GENERATOR cvvdp_temporal_debug_${bits}
#                      USE_RUNTIME cvvdp_runtime)
# endforeach ()
# add_executable(dump_temporal tests/dump_temporal.cpp src/cli/video_reader.cpp
#                src/lib/display_model.cpp src/lib/temporal.cpp)
# target_include_directories(dump_temporal PRIVATE src/lib src/cli "${CMAKE_BINARY_DIR}/generated"
#                            ${FFMPEG_INCLUDE_DIRS})
# target_link_directories(dump_temporal PRIVATE ${FFMPEG_LIBRARY_DIRS})
# target_link_libraries(dump_temporal PRIVATE cvvdp_pad_u8 cvvdp_pad_u16 cvvdp_temporal_debug_u8
#                       cvvdp_temporal_debug_u16 cvvdp_runtime ${FFMPEG_LIBRARIES})

# # Stages 1-5, 1-6 and 1-7 for tests/compare_pyramid.py, compare_csf.py and
# # compare_masking.py: the cvvdp_levels_debug generator built once per stage
# # (cvvdp_pyramid_debug, cvvdp_csf_debug, cvvdp_masking_debug), and a tool
# # that runs videos through any of them like main does.
# set(levels_debug_pipelines "")
# foreach (bits IN ITEMS u8 u16)
#   foreach (stage_name IN ITEMS pyramid:5 csf:6 masking:7)
#     string(REPLACE ":" ";" stage_name "${stage_name}")
#     list(GET stage_name 0 name)
#     list(GET stage_name 1 stage)
#     add_halide_library(cvvdp_${name}_debug_${bits} FROM cvvdp.generator
#                        GENERATOR cvvdp_levels_debug_${bits}
#                        PARAMS stage=${stage}
#                        USE_RUNTIME cvvdp_runtime)
#     list(APPEND levels_debug_pipelines cvvdp_${name}_debug_${bits})
#   endforeach ()
# endforeach ()
# add_executable(dump_pyramid tests/dump_pyramid.cpp src/cli/video_reader.cpp
#                src/lib/display_model.cpp src/lib/temporal.cpp src/lib/bands.cpp src/lib/csf.cpp src/lib/masking.cpp)
# target_include_directories(dump_pyramid PRIVATE src/lib src/cli "${CMAKE_BINARY_DIR}/generated"
#                            ${FFMPEG_INCLUDE_DIRS})
# target_link_directories(dump_pyramid PRIVATE ${FFMPEG_LIBRARY_DIRS})
# target_link_libraries(dump_pyramid PRIVATE cvvdp_pad_u8 cvvdp_pad_u16 ${levels_debug_pipelines}
#                       cvvdp_runtime ${FFMPEG_LIBRARIES})

# Display ppd and the spatial frequency bands, for tests/compare_bands.py.
add_executable(dump_bands tests/dump_bands.cpp)
target_link_libraries(dump_bands PRIVATE cvvdp_core)

# Developer tool for debugging the Vulkan pipelines: compares each piece
# (colour pipeline, ring slots, frame pipeline) on Vulkan with the CPU.
if (CVVDP_VULKAN)
  # The metric pipeline's GPU reductions alone (tests/vulkan_debug_generator.cpp),
  # for the CPU and Vulkan.
  add_halide_generator(vulkan_debug.generator SOURCES tests/vulkan_debug_generator.cpp)
  set_target_properties(vulkan_debug.generator PROPERTIES MSVC_RUNTIME_LIBRARY MultiThreadedDLL)
  # halide_schedule.h and cvvdp_metric_generator.cpp (included), and what it includes
  target_include_directories(vulkan_debug.generator PRIVATE src/generators src/lib
                             "${CMAKE_BINARY_DIR}/generated")
  set(vulkan_debug_pipelines "")
  foreach (check IN ITEMS vk_band_sum_check vk_level_sum_check vk_frame_stages
                          vk_scalar_check)
    add_halide_library(${check} FROM vulkan_debug.generator GENERATOR ${check}
                       USE_RUNTIME cvvdp_runtime)
    add_halide_library(${check}_vulkan FROM vulkan_debug.generator GENERATOR ${check}
                       FEATURES ${vulkan_features} USE_RUNTIME cvvdp_runtime)
    list(APPEND vulkan_debug_pipelines ${check} ${check}_vulkan)
  endforeach ()
  add_executable(vulkan_check tests/vulkan_check.cpp src/cli/video_reader.cpp)
  target_include_directories(vulkan_check PRIVATE src/cli ${FFMPEG_INCLUDE_DIRS})
  target_link_directories(vulkan_check PRIVATE ${FFMPEG_LIBRARY_DIRS})
  target_link_libraries(vulkan_check PRIVATE cvvdp_core ${vulkan_debug_pipelines}
                        ${FFMPEG_LIBRARIES})
endif ()

# The library's C interface, from plain C (C11): the same JODs as
# cvvdp-halide, streaming and all at once, heatmaps, one-frame sessions and
# errors (see tests/api_check.c).
add_executable(api_check tests/api_check.c)
set_target_properties(api_check PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
target_link_libraries(api_check PRIVATE cvvdp)
if (MSVC)
  target_compile_options(api_check PRIVATE /W4)
else ()
  target_compile_options(api_check PRIVATE -Wall -Wextra)
  target_link_libraries(api_check PRIVATE m)  # fabs, isnan
endif ()
# Its files go in api_check_work: not api_check, which on Linux and macOS is
# the program itself.
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/api_check_work")
add_test(NAME library_api_matches_program
         COMMAND api_check $<TARGET_FILE:cvvdp-halide> "${CMAKE_BINARY_DIR}/api_check_work")

add_test(NAME missing_ref_is_an_error COMMAND cvvdp-halide --test images/parrot.jpg
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(missing_ref_is_an_error PROPERTIES WILL_FAIL TRUE)

# Compares JOD scores against the official PyTorch ColorVideoVDP. Needs a
# Python with the packages in tests/requirements.txt; defaults to ./.venv.
# (A venv keeps its Python in Scripts\ on Windows and bin/ on Linux.)
if (WIN32)
  set(default_test_python "${CMAKE_SOURCE_DIR}/.venv/Scripts/python.exe")
else ()
  set(default_test_python "${CMAKE_SOURCE_DIR}/.venv/bin/python")
endif ()
set(CVVDP_TEST_PYTHON "${default_test_python}"
    CACHE FILEPATH "Python interpreter used for the PyTorch reference comparison")
# PyTorch uses a CUDA GPU when one is found, unless this is ON.
option(CVVDP_TEST_FORCE_CPU "Run the PyTorch reference on the CPU even if a GPU is available" OFF)
set(force_cpu_arg "")
if (CVVDP_TEST_FORCE_CPU)
  set(force_cpu_arg --force-cpu)
endif ()
if (EXISTS "${CVVDP_TEST_PYTHON}")
  add_test(NAME matches_pytorch_reference
           COMMAND "${CVVDP_TEST_PYTHON}" tests/compare_reference.py
                   $<TARGET_FILE:cvvdp-halide>
                   --work-dir "${CMAKE_BINARY_DIR}/test_cases"
                   ${force_cpu_arg}
           WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  # Stages 1-3 (input -> display model -> A, RG, YV) against the official code.
  add_test(NAME colour_transform_matches_pytorch
           COMMAND "${CVVDP_TEST_PYTHON}" tests/compare_colour.py $<TARGET_FILE:dump_colour>
                   --work-dir "${CMAKE_BINARY_DIR}/colour_cases"
           WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  # Display ppd and the number and frequencies of the spatial bands.
  add_test(NAME bands_match_pytorch
           COMMAND "${CVVDP_TEST_PYTHON}" tests/compare_bands.py $<TARGET_FILE:dump_bands>
           WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  # (Commented out with the debug pipelines above: the temporal, pyramid,
  # CSF and masking tests.)
#   # Stage 4 (temporal filtering, with both padding methods) against the
#   # official code.
#   add_test(NAME temporal_filtering_matches_pytorch
#            COMMAND "${CVVDP_TEST_PYTHON}" tests/compare_temporal.py $<TARGET_FILE:dump_temporal>
#                    --work-dir "${CMAKE_BINARY_DIR}/temporal_cases"
#            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
#   # Stage 5 (Laplacian pyramid, weber_g1 contrast) against the official
#   # code, with its right-edge bug patched out (see the script).
#   add_test(NAME pyramid_matches_pytorch
#            COMMAND "${CVVDP_TEST_PYTHON}" tests/compare_pyramid.py $<TARGET_FILE:dump_pyramid>
#                    --work-dir "${CMAKE_BINARY_DIR}/pyramid_cases"
#            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
#   # Stage 6 (contrast sensitivity) against the official castleCSF, in both
#   # versions' adaptation modes.
#   add_test(NAME csf_matches_pytorch
#            COMMAND "${CVVDP_TEST_PYTHON}" tests/compare_csf.py $<TARGET_FILE:dump_pyramid>
#                    --work-dir "${CMAKE_BINARY_DIR}/csf_cases"
#            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
#   # Stage 7 (masking and the baseband difference) against the official code.
#   add_test(NAME masking_matches_pytorch
#            COMMAND "${CVVDP_TEST_PYTHON}" tests/compare_masking.py $<TARGET_FILE:dump_pyramid>
#                    --work-dir "${CMAKE_BINARY_DIR}/masking_cases"
#            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  # Whole videos (stages 1-9, frame pooling, JOD) against the official metric.
  # Runs the official metric on CPU, so it takes a couple of minutes.
  add_test(NAME video_jod_matches_pytorch
           COMMAND "${CVVDP_TEST_PYTHON}" tests/compare_jod.py $<TARGET_FILE:cvvdp-halide>
                   --work-dir "${CMAKE_BINARY_DIR}/jod_cases"
           WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  set_tests_properties(video_jod_matches_pytorch PROPERTIES TIMEOUT 1800)
  # The Python bindings (python/cvvdp_halide, on the cvvdp library) against
  # the official metric: every sample type and layout, linear HDR, videos
  # streamed and all at once, displays from config_paths; and OpenEXR images
  # read by the program. Needs test_data/official (tests/install_official.py).
  add_test(NAME python_bindings_match_pytorch
           COMMAND "${CVVDP_TEST_PYTHON}" tests/compare_python.py $<TARGET_FILE:cvvdp>
                   --exe $<TARGET_FILE:cvvdp-halide>
                   --work-dir "${CMAKE_BINARY_DIR}/python_cases"
           WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  set_tests_properties(python_bindings_match_pytorch PROPERTIES TIMEOUT 900)
else ()
  message(STATUS "No Python at CVVDP_TEST_PYTHON; skipping the PyTorch reference test")
endif ()
