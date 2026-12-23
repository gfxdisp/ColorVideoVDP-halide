#pragma once

// How a Y'CbCr frame's samples become R'G'B' in the colour pipelines
// (cvvdp_colour_generator.cpp's yuv_to_rgb), which take these numbers as
// inputs, so that every range and matrix runs through the same pipeline:
//   Y'     = clamp(Y / y_div - y_sub, 0, 1)
//   Cb, Cr = clamp(U / c_div - c_sub, -0.5, 0.5)    (V the same)
//   R' = Y' + cr_r * Cr
//   G' = Y' - cb_g * Cb - cr_g * Cr
//   B' = Y' + cb_b * Cb
// then clamped to 0..1.

#include "cvvdp.h"  // cvvdp_colour_space, cvvdp_range

namespace cvvdp {

struct YcbcrCoefficients {
    float y_div, y_sub;
    float c_div, c_sub;
    float cr_r, cb_g, cr_g, cb_b;
};

// The numbers for `bit_depth`-bit samples (8 to 16) in `range`, with the
// `matrix` colour space's matrix.
//
// Limited range (black 16, white 235, chroma 16 to 240 at 8 bits, times
// 2^(bits-8) above), as the official ColorVideoVDP reads every video:
//   Y' = Y / (2^(bits-8) * 219) - 16/219,  Cb = U / (2^(bits-8) * 224) - 128/224
// Full range (black 0, white 2^bits - 1; BT.2100's full range, as FFmpeg's
// "pc" range):
//   Y' = Y / (2^bits - 1),                 Cb = (U - 2^(bits-1)) / (2^bits - 1)
// The matrices: BT.709 and BT.2020 with the official's numbers (rounded to 4
// or 5 digits, as pycvvdp/video_source_file.py has them), and BT.601 (Kr
// 0.299, Kb 0.114: FFmpeg's bt470bg and smpte170m).
inline YcbcrCoefficients ycbcr_coefficients(int bit_depth, cvvdp_range range,
                                            cvvdp_colour_space matrix) {
    YcbcrCoefficients k{};
    if (range == CVVDP_RANGE_FULL) {
        const float max_value = static_cast<float>((1 << bit_depth) - 1);
        k.y_div = max_value;
        k.y_sub = 0.0f;
        k.c_div = max_value;
        k.c_sub = static_cast<float>(1 << (bit_depth - 1)) / max_value;
    } else {
        // The same float operations as the pipeline did before it took these
        // as inputs, so that limited-range results are unchanged.
        const float scale = static_cast<float>(1 << (bit_depth - 8));
        k.y_div = scale * 219.0f;
        k.y_sub = 16.0f / 219.0f;
        k.c_div = scale * 224.0f;
        k.c_sub = 128.0f / 224.0f;
    }
    switch (matrix) {
    case CVVDP_BT2020:
        k.cr_r = 1.47460f;
        k.cb_g = 0.16455f;
        k.cr_g = 0.57135f;
        k.cb_b = 1.88140f;
        break;
    case CVVDP_BT601:
        k.cr_r = 1.402f;
        k.cb_g = 0.344136f;
        k.cr_g = 0.714136f;
        k.cb_b = 1.772f;
        break;
    case CVVDP_BT709:
    default:
        k.cr_r = 1.5748f;
        k.cb_g = 0.1873f;
        k.cr_g = 0.4681f;
        k.cb_b = 1.8556f;
        break;
    }
    return k;
}

}  // namespace cvvdp
