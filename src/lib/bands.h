// The spatial frequency bands of the Laplacian pyramid (stage 5).

#pragma once

#include <vector>

namespace cvvdp {

// The peak frequency of each band, in cycles per degree, finest first, for a
// width x height video on a display with the given pixels per degree. The
// vector's size is the number of bands; the last is the baseband.
//
// Same band count and frequencies as pycvvdp's lpyr_dec (dev_0_6_0): the
// bands stop when the image can't be halved again, and at kMinFrequency (0.2
// cycles/degree): bands_below_min_freq is how many bands at or below it are
// kept, 0 (0.6.0: stop just before the first) or 2 (0.5.8: keep the first
// and one more, the baseband; VersionParams sets it from old_band_peaks).
//
// The peaks (VersionParams::old_band_peaks):
//   true (0.5.8):  the original paper's formula: ppd/2, then 0.3228 * ppd/2,
//                  halving each band. At most kMaxBands bands, which only
//                  matters for videos at least 32768 pixels on their
//                  shorter side.
//   false (0.6.0): pycvvdp's table of the pyramid's measured peaks (each
//                  level's blur stacks on the ones before, so they're up to
//                  ~25% lower than the formula's), times ppd. At most 9
//                  bands, the table's length.
//
// Returns an empty vector if the input is too small: no bands at all
// (shorter side under 2 pixels), or only a baseband, which pycvvdp rejects.
// Callers must reject an empty result.
std::vector<double> band_frequencies(int width, int height, double ppd, int bands_below_min_freq,
                                     bool old_band_peaks);

}  // namespace cvvdp
