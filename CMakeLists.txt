cmake_minimum_required(VERSION 3.28)
project(cvvdp_halide LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Halide 21 REQUIRED)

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
target_link_libraries(cvvdp_halide PRIVATE cvvdp_pipeline)

if (MSVC)
  target_compile_options(cvvdp_halide PRIVATE /W4 /permissive-)
else ()
  target_compile_options(cvvdp_halide PRIVATE -Wall -Wextra)
endif ()
