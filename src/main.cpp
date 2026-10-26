#include <cstdio>

#include "HalideBuffer.h"
#include "cvvdp_pipeline.h"

int main() {
    const int width = 64, height = 64, channels = 3;
    Halide::Runtime::Buffer<float, 3> test(width, height, channels);
    Halide::Runtime::Buffer<float, 3> reference(width, height, channels);
    Halide::Runtime::Buffer<float, 3> output(width, height, channels);
    test.fill(0.75f);
    reference.fill(0.25f);

    if (int err = cvvdp_pipeline(test, reference, output); err != 0) {
        std::fprintf(stderr, "cvvdp_pipeline failed: %d\n", err);
        return 1;
    }

    std::printf("output(0, 0, 0) = %f (expected 0.5)\n", output(0, 0, 0));
    return 0;
}
