#include "masking.h"

#include <cmath>

namespace cvvdp {

MaskingParams masking_params(const VersionParams &version) {
    MaskingParams params;
    params.mask_p = version.mask_p;
    params.mask_q = Halide::Runtime::Buffer<float, 1>(4);
    params.xcm_pow = Halide::Runtime::Buffer<float, 2>(4, 4);
    for (int c = 0; c < 4; c++) {
        params.mask_q(c) = version.mask_q[c];
    }
    for (int k = 0; k < 4; k++) {
        for (int c = 0; c < 4; c++) {
            params.xcm_pow(k, c) = std::pow(2.0f, version.xcm_weights[4 * k + c]);
        }
    }
    params.d_max_pow = std::pow(10.0f, version.d_max);
    params.mask_c_pow = std::pow(10.0f, version.mask_c);
    return params;
}

}  // namespace cvvdp
