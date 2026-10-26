// Usage: cvvdp_halide --test <image> --ref <image>
// Prints "JOD: <score>" and "Time: <ms> ms" (the pipeline call only, not image
// loading). tests/compare_reference.py reads these lines to compare against
// the official PyTorch ColorVideoVDP.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>

#include "HalideBuffer.h"
#include "cvvdp_pipeline.h"
#include "halide_image_io.h"

namespace {

int usage() {
    std::fprintf(stderr, "Usage: cvvdp_halide --test <image> --ref <image>\n");
    return 2;
}

// Loads an 8-bit RGB image as planar floats in [0, 1] (value / 255), the
// same normalisation PyTorch ColorVideoVDP applies to uint8 input.
Halide::Runtime::Buffer<float, 3> load_rgb(const std::string &path) {
    Halide::Runtime::Buffer<float> image = Halide::Tools::load_and_convert_image(path);
    if (image.dimensions() != 3 || image.channels() != 3) {
        throw std::runtime_error(path + ": expected an RGB image");
    }
    return image;
}

}  // namespace

int main(int argc, char **argv) {
    std::string test_path, ref_path;
    for (int i = 1; i < argc; i++) {
        if (i + 1 < argc && std::strcmp(argv[i], "--test") == 0) {
            test_path = argv[++i];
        } else if (i + 1 < argc && std::strcmp(argv[i], "--ref") == 0) {
            ref_path = argv[++i];
        } else {
            return usage();
        }
    }
    if (test_path.empty() || ref_path.empty()) {
        return usage();
    }

    try {
        Halide::Runtime::Buffer<float, 3> test = load_rgb(test_path);
        Halide::Runtime::Buffer<float, 3> ref = load_rgb(ref_path);
        if (test.width() != ref.width() || test.height() != ref.height()) {
            std::fprintf(stderr, "Test and reference images must be the same size\n");
            return 1;
        }

        Halide::Runtime::Buffer<float, 3> output(test.width(), test.height(), 3);
        auto start = std::chrono::steady_clock::now();
        if (int err = cvvdp_pipeline(test, ref, output); err != 0) {
            std::fprintf(stderr, "cvvdp_pipeline failed: %d\n", err);
            return 1;
        }
        std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;

        // TODO: the pipeline is still a placeholder and doesn't produce a JOD
        // score yet, so report NaN until it does.
        float jod = std::numeric_limits<float>::quiet_NaN();
        std::printf("JOD: %.6f\n", jod);
        std::printf("Time: %.3f ms\n", elapsed.count());
    } catch (const std::exception &e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
    return 0;
}
