// The spatial frequency bands of the Laplacian pyramid (stage 5).

#pragma once

#include <vector>

namespace cvvdp {

// The peak frequency of each band, in cycles per degree, finest first, for a
// width x height video on a display with the given pixels per degree. The
// vector's size is the number of bands; the last is the baseband.
//
// Same band count and frequencies as the official lpyr_dec: the bands stop
// at the first one at or below kMinFrequency (0.2 cycles/degree), then
// bands_below_min_freq more are kept (VersionParams: 0.5.6 keeps 2, 0.6.0
// keeps 0, so 0.6.0 has 2 fewer bands when the display is the limit). They
// also stop when the image can't be halved again.
//
// The peaks (VersionParams::old_band_peaks):
//   true (0.5.6):  the original paper's formula: ppd/2, then 0.3228 * ppd/2,
//                  halving each band. At most kMaxBands bands, which only
//                  matters for videos at least 32768 pixels on their
//                  shorter side.
//   false (0.6.0): the official's table of the pyramid's measured peaks
//                  (each level's blur stacks on the ones before, so they're
//                  up to ~20% lower than the formula's), times ppd. At most
//                  9 bands, the table's length.
// (The official 0.6.0 code doesn't apply the image-size limit when a band
// at or below 0.2 cycles/degree exists; this always does. That only differs
// for tiny images at a high ppd, e.g. 64x64 at 75 ppd.)
//
// Returns an empty vector if the input is too small: no bands at all
// (shorter side under 2 pixels), or, for 0.6.0 (bands_below_min_freq 0),
// only a baseband, which the official 0.6.0 code rejects. Callers must
// reject an empty result.
std::vector<double> band_frequencies(int width, int height, double ppd, int bands_below_min_freq,
                                     bool old_band_peaks);

}  // namespace cvvdp
