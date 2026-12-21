#include "bands.h"

#include <algorithm>
#include <cmath>

#include "cvvdp_params.h"

namespace cvvdp {

namespace {

// 0.6.0's peak frequency of each band, in cycles per pixel (times ppd:
// cycles/degree), finest first, the last the baseband; from the official
// lpyr_dec (freq_peaks, dev_0_6_0 of 13 Dec 2026).
constexpr double kBandPeaks[] = {0.5,        0.122559,   0.0585938,  0.0290527,  0.0144043,
                                 0.00732422, 0.00366211, 0.00170898, 0.000976562};
constexpr int kBandPeakCount = static_cast<int>(sizeof(kBandPeaks) / sizeof(kBandPeaks[0]));

// The peak frequency of band b, in cycles/degree.
//   old_band_peaks (0.5.8): band 0 at ppd/2 (the highest frequency the
//     pixels can show), band b >= 1 at 0.3228 * ppd/2 / 2^(b-1), halving
//     each level (the original paper's formula).
//   otherwise (0.6.0): kBandPeaks[b] * ppd (b < kBandPeakCount).
double band_frequency(int b, double ppd, bool old_band_peaks) {
    if (!old_band_peaks) {
        return kBandPeaks[b] * ppd;
    }
    if (b == 0) {
        return 0.5 * ppd;
    }
    return 0.3228 * 0.5 * ppd / static_cast<double>(1 << (b - 1));
}

}  // namespace

std::vector<double> band_frequencies(int width, int height, double ppd,
                                     int bands_below_min_freq, bool old_band_peaks) {
    // The most bands there can be: the table's length (0.6.0), or kMaxBands.
    const int max_bands = old_band_peaks ? kMaxBands : kBandPeakCount;
    // The first band at or below kMinFrequency (the official "invalid_bands"
    // search). Any band from max_bands on would be cut off by the cap anyway.
    int first_low_band = 0;
    while (first_low_band < max_bands &&
           band_frequency(first_low_band, ppd, old_band_peaks) > kMinFrequency) {
        first_low_band++;
    }
    // The bands above kMinFrequency, plus bands_below_min_freq more:
    //   pycvvdp 0.5.7: 2 (it kept the first low band and the baseband below it)
    //   dev_0_6_0, both versions: 0 (it stops just before the first low band)
    const int bands_for_ppd = first_low_band + bands_below_min_freq;
    // The image can be halved floor(log2(min(width, height))) - 1 times
    // (official max_levels), giving that many bands plus the baseband.
    const int bands_for_resolution =
        static_cast<int>(std::floor(std::log2(std::min(width, height))));
    const int band_count = std::max(0, std::min({bands_for_ppd, bands_for_resolution, max_bands}));

    // The 0.6.0 code also refuses a pyramid that is only a baseband.
    if (bands_below_min_freq == 0 && band_count < 2) {
        return {};
    }

    std::vector<double> frequencies(band_count);
    for (int b = 0; b < band_count; b++) {
        frequencies[b] = band_frequency(b, ppd, old_band_peaks);
    }
    return frequencies;
}

}  // namespace cvvdp
