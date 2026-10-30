// Contrast sensitivity (stage 6): the part done once per video in C++.

#pragma once

#include <vector>

#include "HalideBuffer.h"

namespace cvvdp {

// The CSF table (castleCSF "weber_fixed_size", see csf_lut.h) interpolated
// at each band's frequency: a (32, 4, kMaxBands) buffer where
//   curves(i, ch, b) = log10 S of channel ch (sustained A, RG, YV,
//                      transient A) at band b, at the table's i-th
//                      luminance, plus sensitivity_correction / 20
// (so 10^curves is S already multiplied by 10^(sensitivity_correction/20),
// as the official does). The pipelines interpolate these curves at each
// pixel's background luminance.
//
// frequencies: from band_frequencies(); the last one is the baseband, which
// the official looks up at 0.1 cycles/degree instead of its peak. Bands from
// frequencies.size() on are left 0 (unused).
//
// Like the official (batch_interp1d, in float32), frequencies outside the
// table's 0.1-64 cycles/degree continue its first or last segment.
Halide::Runtime::Buffer<float, 3> csf_curves(const std::vector<double> &frequencies,
                                             float sensitivity_correction);

}  // namespace cvvdp
