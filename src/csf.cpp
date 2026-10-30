#include "csf.h"

#include <algorithm>
#include <cmath>

#include "csf_lut.h"
#include "cvvdp_params.h"

namespace cvvdp {

Halide::Runtime::Buffer<float, 3> csf_curves(const std::vector<double> &frequencies,
                                             float sensitivity_correction) {
    Halide::Runtime::Buffer<float, 3> curves(kCsfLutSize, 4, kMaxBands);
    curves.fill(0.0f);

    // The table's frequency axis in log10, in float32 like the official
    // (torch.log10 of a float32 tensor).
    float log_rho[kCsfLutSize];
    for (int j = 0; j < kCsfLutSize; j++) {
        log_rho[j] = std::log10(static_cast<float>(kCsfLutFrequency[j]));
    }
    const float correction = sensitivity_correction / 20.0f;

    const int band_count = static_cast<int>(frequencies.size());
    for (int b = 0; b < band_count && b < kMaxBands; b++) {
        const bool is_baseband = b == band_count - 1;
        const float rho = static_cast<float>(is_baseband ? 0.1 : frequencies[b]);
        const float x = std::log10(rho);

        // batch_interp1d: the segment [j, j+1] with j = (number of table
        // frequencies below x) - 1 (torch.searchsorted), clamped to the
        // table's 31 segments.
        int below = 0;
        while (below < kCsfLutSize && log_rho[below] < x) {
            below++;
        }
        const int j = std::clamp(below - 1, 0, kCsfLutSize - 2);
        const float x0 = log_rho[j];
        const float x1 = log_rho[j + 1];

        for (int ch = 0; ch < 4; ch++) {
            for (int i = 0; i < kCsfLutSize; i++) {
                const float y0 = static_cast<float>(kCsfLutLogS[ch][i][j]);
                const float y1 = static_cast<float>(kCsfLutLogS[ch][i][j + 1]);
                const float slope = (y1 - y0) / (x1 - x0);
                curves(i, ch, b) = y0 + slope * (x - x0) + correction;
            }
        }
    }
    return curves;
}

}  // namespace cvvdp
