// Temporal (over-time) parts of ColorVideoVDP shared by main and the tests:
// the filter length, the temporal filters, the order of the padding frames,
// and the ring buffers holding the last fl frames.

#pragma once

#include <vector>

#include "HalideBuffer.h"
#include "cvvdp_params.h"

namespace cvvdp {

// fl = 2*ceil(0.125*fps) + 1, i.e. about 0.25 s of video, always odd.
// Same as the official: int(ceil(0.250 * fps / 2) * 2) + 1.
int temporal_filter_length(double fps);

// The four temporal filters, as the official get_temporal_filters builds
// them, as a (fl, 4) buffer: filters(j, channel) is the weight of the frame j
// frames before the current one (j = 0 is the current frame).
// Channels: 0 sustained A, 1 sustained RG, 2 sustained YV, 3 transient A.
// sigma_tf, beta_tf: the version's (VersionParams), per channel.
Halide::Runtime::Buffer<float, 2> temporal_filters(double fps, const float sigma_tf[4],
                                                   const float beta_tf[4]);

// Which real frame stands in for padding frame `frame_index` (negative:
// -1 is the frame just before frame 0) with symmetric padding. A port of the
// official _get_symmetric_frame_index: frame -k is frame k, and if the video
// has fewer frames than needed it bounces back and forth (0,1,2,1,0,1,...).
int symmetric_frame_index(int frame_index, int frame_count);

// The frames to feed as the fl-1 padding frames, oldest (frame -(fl-1))
// first, as indices into the frames decoded ahead. `frames_decoded` is how
// many were decoded ahead: fl, or the whole video if it's shorter than fl.
// (With fl frames, symmetric padding gives frame k for padding frame -k
// whatever the true length, so the rest of the video isn't needed.)
std::vector<int> padding_frame_sources(int filter_length, int frames_decoded,
                                       TemporalPadding padding);

// The ring buffers' sample type (and images' A, RG, YV): 16-bit float (half
// the memory of 32-bit; the metric pipelines convert each sample back to
// 32-bit before using it).
inline const halide_type_t kRingType(halide_type_float, 16);

// The last fl colour-transformed frames of test and reference, as
// (x, y, channel, slot) with 3 channels (A, RG, YV), of kRingType. Slots are
// used round-robin: each new frame overwrites the oldest.
struct RingBuffers {
    Halide::Runtime::Buffer<void, 4> test;
    Halide::Runtime::Buffer<void, 4> ref;
    int length = 0;     // fl
    int next_slot = 0;  // where the next frame goes

    RingBuffers(int width, int height, int filter_length)
        : test(kRingType, width, height, 3, filter_length),
          ref(kRingType, width, height, 3, filter_length),
          length(filter_length) {}

    // Returns the slot for the next frame and moves on to the one after.
    int take_slot() {
        const int slot = next_slot;
        next_slot = (next_slot + 1) % length;
        return slot;
    }

    double megabytes() const {
        return 2.0 * static_cast<double>(test.size_in_bytes()) / (1024.0 * 1024.0);
    }
};

}  // namespace cvvdp
