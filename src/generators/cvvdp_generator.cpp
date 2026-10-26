#include "Halide.h"

namespace {

// Placeholder pipeline: per-pixel absolute difference between the test and
// reference images. To be replaced by the ColorVideoVDP port.
class CvvdpGenerator : public Halide::Generator<CvvdpGenerator> {
public:
    Input<Buffer<float, 3>> test{"test"};
    Input<Buffer<float, 3>> reference{"reference"};
    Output<Buffer<float, 3>> output{"output"};

    void generate() {
        Var x("x"), y("y"), c("c");
        output(x, y, c) = abs(test(x, y, c) - reference(x, y, c));
    }

    void schedule() {
        if (!using_autoscheduler()) {
            Var x = output.args()[0], y = output.args()[1];
            output.vectorize(x, natural_vector_size<float>()).parallel(y);
        }
    }
};

}  // namespace

HALIDE_REGISTER_GENERATOR(CvvdpGenerator, cvvdp)
