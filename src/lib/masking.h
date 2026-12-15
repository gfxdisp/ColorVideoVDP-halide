// Masking (stage 7): the per-version values the pipelines need, prepared once
// in C++.

#pragma once

#include "HalideBuffer.h"
#include "cvvdp_params.h"

namespace cvvdp {

// The masking model's per-version values in the form the pipelines use, in
// float32 like the official (which keeps them as float32 tensors).
struct MaskingParams {
    float mask_p;                                // exponent of the difference
    Halide::Runtime::Buffer<float, 1> mask_q;    // (4) exponent of the masker, per channel
    // (4, 4): xcm_pow(k, c) = 2^xcm_weights[4k + c], how much channel k masks
    // channel c (the official reshapes xcm_weights to 4x4, rows k).
    Halide::Runtime::Buffer<float, 2> xcm_pow;
    float d_max_pow;                             // 10^d_max, the soft clamp's limit
    float mask_c_pow;                            // 10^mask_c, the masker's scale
};

MaskingParams masking_params(const VersionParams &version);

}  // namespace cvvdp
