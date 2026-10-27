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

# ---- Build-time: generator -> static libraries + headers -------------------
# The generator links libHalide and runs during the build, emitting one
# library + header per pipeline, compiled for Halide_TARGET (default: this
# machine's CPU).
add_halide_generator(cvvdp.generator SOURCES src/generators/cvvdp_generator.cpp)
# The Halide install is Release-only, so the generator always uses the Release
# C++ runtime; otherwise Debug builds fail to link it.
set_target_properties(cvvdp.generator PROPERTIES MSVC_RUNTIME_LIBRARY MultiThreadedDLL)
target_include_directories(cvvdp.generator PRIVATE src)  # display_model.h

# One Halide runtime shared by all the pipelines.
add_halide_runtime(cvvdp_runtime TARGETS host)

# cvvdp_pad (padding frames), cvvdp_frame (video frames) and cvvdp_image,
# each for 8-bit (_u8) and 16-bit (_u16) input samples.
set(cvvdp_pipelines "")
foreach (pipeline IN ITEMS pad frame image)
  foreach (bits IN ITEMS u8 u16)
    add_halide_library(cvvdp_${pipeline}_${bits} FROM cvvdp.generator
                       GENERATOR cvvdp_${pipeline}_${bits}
                       USE_RUNTIME cvvdp_runtime)
    list(APPEND cvvdp_pipelines cvvdp_${pipeline}_${bits})
  endforeach ()
endforeach ()

# ---- Run-time: the application ---------------------------------------------
# No Halide::Halide here: the app only needs the generated pipeline and its
# runtime, not the large LLVM-based Halide.dll.
add_executable(cvvdp_halide src/main.cpp src/video_reader.cpp src/display_model.cpp)
target_link_libraries(cvvdp_halide PRIVATE ${cvvdp_pipelines} cvvdp_runtime
                      Halide::ImageIO Halide::Tools)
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
target_link_libraries(dump_colour PRIVATE cvvdp_pad_u8 cvvdp_pad_u16 cvvdp_runtime
                      ${FFMPEG_LIBRARIES})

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
else ()
  message(STATUS "No Python at CVVDP_TEST_PYTHON; skipping the PyTorch reference test")
endif ()
