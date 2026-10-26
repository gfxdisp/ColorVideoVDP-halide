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

# ---- Build-time: generator -> static library + header ----------------------
# The generator links libHalide and runs during the build, emitting
# cvvdp_pipeline.lib/.h for Halide_TARGET (default: this machine's CPU).
add_halide_generator(cvvdp.generator SOURCES src/generators/cvvdp_generator.cpp)
# The Halide install is Release-only, so the generator always uses the Release
# C++ runtime; otherwise Debug builds fail to link it.
set_target_properties(cvvdp.generator PROPERTIES MSVC_RUNTIME_LIBRARY MultiThreadedDLL)
add_halide_library(cvvdp_pipeline FROM cvvdp.generator GENERATOR cvvdp)

# ---- Run-time: the application ---------------------------------------------
# No Halide::Halide here: the app only needs the generated pipeline and its
# runtime, not the large LLVM-based Halide.dll.
add_executable(cvvdp_halide src/main.cpp)
target_link_libraries(cvvdp_halide PRIVATE cvvdp_pipeline Halide::ImageIO Halide::Tools)

if (MSVC)
  target_compile_options(cvvdp_halide PRIVATE /W4 /permissive-)
else ()
  target_compile_options(cvvdp_halide PRIVATE -Wall -Wextra)
endif ()

# ---- Tests (run with: ctest --preset release) --------------------------------
enable_testing()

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
else ()
  message(STATUS "No Python at CVVDP_TEST_PYTHON; skipping the PyTorch reference test")
endif ()
