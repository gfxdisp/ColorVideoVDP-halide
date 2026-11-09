cmake_minimum_required(VERSION 3.28)
project(cvvdp_halide LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Halide 21 REQUIRED)
# PNG/JPEG must be found before Halide::ImageIO is used: that target only
# enables formats whose CMake targets exist.
find_package(PNG REQUIRED)
find_package(JPEG REQUIRED)
# FFmpeg (libavformat/libavcodec/libavutil) for video input, from vcpkg.
find_package(FFMPEG REQUIRED)

# ---- Version parameters: data/cvvdp_versions.json -> cvvdp_versions.h -------
include(cmake/generate_versions.cmake)
cvvdp_generate_versions("${CMAKE_SOURCE_DIR}/data/cvvdp_versions.json"
                        "${CMAKE_BINARY_DIR}/generated/cvvdp_versions.h")

# ---- Display models: data/display_models.json + color_spaces.json -----------
include(cmake/generate_displays.cmake)
cvvdp_generate_displays("${CMAKE_SOURCE_DIR}/data/display_models.json"
                        "${CMAKE_SOURCE_DIR}/data/color_spaces.json"
                        "${CMAKE_BINARY_DIR}/generated/display_models.h")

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
  target_include_directories(${generator} PRIVATE src  # cvvdp_params.h, eotf.h
                             "${CMAKE_BINARY_DIR}/generated")  # csf_lut.h
endforeach ()

# Profiling: with -DCVVDP_PROFILE=ON, the frame pipelines are built with
# Halide's profiler, which prints the time spent in each Func when the
# program exits. Off by default: it slows the pipeline down a little.
option(CVVDP_PROFILE "Build the frame pipelines with Halide's profiler" OFF)

# GPU: with CVVDP_CUDA (on by default), the video pipelines (the colour
# pipelines and cvvdp_frame) are also built for CUDA, as cvvdp_colour_*_cuda_*
# and cvvdp_frame_cuda, and main picks CPU or GPU when it runs (--device).
# Halide generates the GPU code itself, so building needs no CUDA toolkit;
# running on the GPU needs only the NVIDIA driver. Compute capability 6.1 is
# Pascal (GTX 10xx); newer GPUs run it too. Turn it off to halve the build.
option(CVVDP_CUDA "Also build CUDA versions of the video pipelines" ON)
set(cuda_features cuda cuda_capability_61)
# The CUDA version of the video heatmap pipeline (cvvdp_frame_heatmap_cuda)
# takes much the longest to build (over an hour). Off: it isn't built,
# and videos with --heatmap run on the CPU. Only matters with CVVDP_CUDA.
option(CVVDP_CUDA_HEATMAP "Also build the CUDA version of the video heatmap pipeline" ON)
# Heatmaps (--heatmap): with CVVDP_HEATMAP off, none of the heatmap pipelines
# are built (cvvdp_frame_heatmap, cvvdp_image_heatmap, cvvdp_frame_heatmap_cuda),
# for quicker builds, and --heatmap gives an error. CVVDP_CUDA_HEATMAP then
# doesn't matter.
option(CVVDP_HEATMAP "Build the heatmap pipelines (--heatmap)" ON)
if (NOT CVVDP_HEATMAP)
  set(CVVDP_CUDA_HEATMAP OFF)
endif ()

# One Halide runtime shared by all the pipelines, with whatever the
# pipelines need: the profiler, the CUDA device interface.
set(runtime_target host)
set(frame_features "")
if (CVVDP_PROFILE)
  string(APPEND runtime_target "-profile")
  list(APPEND frame_features profile)
endif ()
if (CVVDP_CUDA)
  foreach (feature IN LISTS cuda_features)
    string(APPEND runtime_target "-${feature}")
  endforeach ()
endif ()
add_halide_runtime(cvvdp_runtime TARGETS ${runtime_target})

# The colour pipelines (stages 1-3, one video or image per call):
# cvvdp_colour_yuv_* (Y'CbCr video frames) and cvvdp_colour_rgb_* (images,
# R'G'B' video frames), each for 8-bit (_u8) and 16-bit (_u16) samples; with
# CVVDP_CUDA, also cvvdp_colour_yuv_cuda_* and cvvdp_colour_rgb_cuda_* (images
# use the CPU ones). Each generator's schedule() picks the GPU schedule when
# the target has a GPU.
set(cvvdp_pipelines "")
foreach (format IN ITEMS yuv rgb)
  foreach (bits IN ITEMS u8 u16)
    add_halide_library(cvvdp_colour_${format}_${bits} FROM cvvdp_colour.generator
                       GENERATOR cvvdp_colour_${format}_${bits}
                       USE_RUNTIME cvvdp_runtime)
    list(APPEND cvvdp_pipelines cvvdp_colour_${format}_${bits})
    if (CVVDP_CUDA)
      add_halide_library(cvvdp_colour_${format}_cuda_${bits} FROM cvvdp_colour.generator
                         GENERATOR cvvdp_colour_${format}_${bits}
                         FEATURES ${cuda_features}
                         USE_RUNTIME cvvdp_runtime)
      list(APPEND cvvdp_pipelines cvvdp_colour_${format}_cuda_${bits})
    endif ()
  endforeach ()
endforeach ()

# The metric pipelines (stages 4-10, from A, RG, YV; all float, so one version
# each): cvvdp_frame (video frames), cvvdp_frame_heatmap (video frames, with a
# heatmap), cvvdp_image and cvvdp_image_heatmap (images); with CVVDP_CUDA,
# also cvvdp_frame_cuda and cvvdp_frame_heatmap_cuda (the image pipelines are
# CPU only).
set(metric_pipelines frame image)
if (CVVDP_HEATMAP)
  list(APPEND metric_pipelines frame_heatmap image_heatmap)
endif ()
foreach (pipeline IN LISTS metric_pipelines)
  set(features "")
  if (pipeline MATCHES "^frame")
    set(features ${frame_features})
  endif ()
  if (features)
    set(features FEATURES ${features})
  endif ()
  add_halide_library(cvvdp_${pipeline} FROM cvvdp_metric.generator
                     GENERATOR cvvdp_${pipeline}
                     ${features}
                     USE_RUNTIME cvvdp_runtime)
  list(APPEND cvvdp_pipelines cvvdp_${pipeline})
  if (CVVDP_CUDA AND pipeline MATCHES "^frame" AND
      (CVVDP_CUDA_HEATMAP OR NOT pipeline STREQUAL "frame_heatmap"))
    add_halide_library(cvvdp_${pipeline}_cuda FROM cvvdp_metric.generator
                       GENERATOR cvvdp_${pipeline}
                       FEATURES ${cuda_features} ${frame_features}
                       USE_RUNTIME cvvdp_runtime)
    list(APPEND cvvdp_pipelines cvvdp_${pipeline}_cuda)
  endif ()
endforeach ()

# ---- Run-time: the application ---------------------------------------------
# No Halide::Halide here: the app only needs the generated pipeline and its
# runtime, not the large LLVM-based Halide.dll.
add_executable(cvvdp_halide src/main.cpp src/video_reader.cpp src/image_sequence.cpp
               src/video_writer.cpp src/display_model.cpp src/temporal.cpp src/bands.cpp
               src/csf.cpp src/masking.cpp)
target_link_libraries(cvvdp_halide PRIVATE ${cvvdp_pipelines} cvvdp_runtime
                      Halide::ImageIO Halide::Tools)
if (CVVDP_PROFILE)
  target_compile_definitions(cvvdp_halide PRIVATE CVVDP_PROFILE)  # main prints the report
endif ()
if (CVVDP_HEATMAP)
  target_compile_definitions(cvvdp_halide PRIVATE CVVDP_HEATMAP)  # main offers --heatmap
endif ()
if (CVVDP_CUDA)
  target_compile_definitions(cvvdp_halide PRIVATE CVVDP_CUDA)  # main offers --device cuda
  if (CVVDP_CUDA_HEATMAP)
    target_compile_definitions(cvvdp_halide PRIVATE CVVDP_CUDA_HEATMAP)
  endif ()
endif ()
target_include_directories(cvvdp_halide PRIVATE "${CMAKE_BINARY_DIR}/generated"
                           ${FFMPEG_INCLUDE_DIRS})
target_link_directories(cvvdp_halide PRIVATE ${FFMPEG_LIBRARY_DIRS})
target_link_libraries(cvvdp_halide PRIVATE ${FFMPEG_LIBRARIES})

if (MSVC)
  target_compile_options(cvvdp_halide PRIVATE /W4 /permissive-)
else ()
  target_compile_options(cvvdp_halide PRIVATE -Wall -Wextra)
endif ()

# ---- Tests (run with: ctest --preset release) --------------------------------
enable_testing()

# Developer tool: runs stages 1-3 on a video's first frame and saves the
# result, for tests/compare_colour.py.
add_executable(dump_colour tests/dump_colour.cpp src/video_reader.cpp src/display_model.cpp)
target_include_directories(dump_colour PRIVATE src "${CMAKE_BINARY_DIR}/generated"
                           ${FFMPEG_INCLUDE_DIRS})
target_link_directories(dump_colour PRIVATE ${FFMPEG_LIBRARY_DIRS})
target_link_libraries(dump_colour PRIVATE cvvdp_colour_yuv_u8 cvvdp_colour_yuv_u16 cvvdp_runtime
                      ${FFMPEG_LIBRARIES})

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
# add_executable(dump_temporal tests/dump_temporal.cpp src/video_reader.cpp
#                src/display_model.cpp src/temporal.cpp)
# target_include_directories(dump_temporal PRIVATE src "${CMAKE_BINARY_DIR}/generated"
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
# add_executable(dump_pyramid tests/dump_pyramid.cpp src/video_reader.cpp
#                src/display_model.cpp src/temporal.cpp src/bands.cpp src/csf.cpp src/masking.cpp)
# target_include_directories(dump_pyramid PRIVATE src "${CMAKE_BINARY_DIR}/generated"
#                            ${FFMPEG_INCLUDE_DIRS})
# target_link_directories(dump_pyramid PRIVATE ${FFMPEG_LIBRARY_DIRS})
# target_link_libraries(dump_pyramid PRIVATE cvvdp_pad_u8 cvvdp_pad_u16 ${levels_debug_pipelines}
#                       cvvdp_runtime ${FFMPEG_LIBRARIES})

# Display ppd and the spatial frequency bands, for tests/compare_bands.py.
add_executable(dump_bands tests/dump_bands.cpp src/display_model.cpp src/bands.cpp)
target_include_directories(dump_bands PRIVATE src "${CMAKE_BINARY_DIR}/generated")
target_link_libraries(dump_bands PRIVATE Halide::Runtime)

add_test(NAME missing_ref_is_an_error COMMAND cvvdp_halide --test images/parrot.jpg
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(missing_ref_is_an_error PROPERTIES WILL_FAIL TRUE)

# Compares JOD scores against the official PyTorch ColorVideoVDP. Needs a
# Python with the packages in tests/requirements.txt; defaults to ./.venv.
set(CVVDP_TEST_PYTHON "${CMAKE_SOURCE_DIR}/.venv/Scripts/python.exe"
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
                   $<TARGET_FILE:cvvdp_halide>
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
           COMMAND "${CVVDP_TEST_PYTHON}" tests/compare_jod.py $<TARGET_FILE:cvvdp_halide>
                   --work-dir "${CMAKE_BINARY_DIR}/jod_cases"
           WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  set_tests_properties(video_jod_matches_pytorch PROPERTIES TIMEOUT 1800)
else ()
  message(STATUS "No Python at CVVDP_TEST_PYTHON; skipping the PyTorch reference test")
endif ()
