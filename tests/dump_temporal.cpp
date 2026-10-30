// Developer tool for tests/compare_temporal.py: runs a pair of videos through
// stages 1-4 frame by frame, exactly as main does (look-ahead, padding order,
// cvvdp_pad for padding frames, ring buffers, temporal filters), but with the
// cvvdp_temporal_debug pipeline for real frames so stage 4's result can be
// saved and compared with the official code.
//
// Usage: dump_temporal <test video> <ref video> <version> <display> <max frames> <output.raw>
// Only the first <max frames> frames are used (as if the videos ended there).
// For each frame, writes width*height*4*2 float32 values: (x, y, channel,
// which) with x fastest, channels sustained A, RG, YV, transient A, and
// which = 0 test, 1 reference. Prints "<width> <height> <fl> <frames>".

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "HalideBuffer.h"
#include "cvvdp_pad_u16.h"
#include "cvvdp_pad_u8.h"
#include "cvvdp_temporal_debug_u16.h"
#include "cvvdp_temporal_debug_u8.h"
#include "cvvdp_versions.h"
#include "display_model.h"
#include "temporal.h"
#include "video_reader.h"

namespace {

struct FramePair {
    YuvFrame test;
    YuvFrame ref;
};

}  // namespace

int main(int argc, char **argv) {
    if (argc != 7) {
        std::fprintf(stderr, "Usage: dump_temporal <test video> <ref video> <version> <display> "
                     "<max frames> <output.raw>\n");
        return 2;
    }
    const cvvdp::VersionParams *version = nullptr;
    for (const cvvdp::VersionParams &v : cvvdp::kVersions) {
        if (std::string(argv[3]) == v.version) {
            version = &v;
        }
    }
    const std::optional<cvvdp::DisplayParams> display = cvvdp::display_params(argv[4]);
    const int max_frames = std::atoi(argv[5]);
    if (version == nullptr || !display || max_frames < 1) {
        std::fprintf(stderr, "error: bad version, display or frame count\n");
        return 2;
    }

    std::optional<VideoReader> test = VideoReader::open(argv[1]);
    std::optional<VideoReader> ref = VideoReader::open(argv[2]);
    if (!test || !ref) {
        return 1;
    }
    const int width = test->width();
    const int height = test->height();
    const int fl = cvvdp::temporal_filter_length(test->frames_per_second());

    // Decode up to max_frames frames up front (the test clips are short).
    std::vector<FramePair> frames;
    while (static_cast<int>(frames.size()) < max_frames) {
        FramePair pair;
        if (test->next_frame(pair.test) != VideoReader::Status::Frame ||
            ref->next_frame(pair.ref) != VideoReader::Status::Frame) {
            break;
        }
        frames.push_back(std::move(pair));
    }
    if (frames.size() < 2) {
        std::fprintf(stderr, "error: need at least 2 frames\n");
        return 1;
    }

    const bool is_16_bit = test->bit_depth() > 8;
    decltype(&cvvdp_pad_u8) pad = is_16_bit ? cvvdp_pad_u16 : cvvdp_pad_u8;
    decltype(&cvvdp_temporal_debug_u8) debug =
        is_16_bit ? cvvdp_temporal_debug_u16 : cvvdp_temporal_debug_u8;
    const bool sub_x = test->chroma_subsampling() != ChromaSubsampling::Yuv444;
    const bool sub_y = test->chroma_subsampling() == ChromaSubsampling::Yuv420;
    const bool bt2020 = test->color_matrix() == ColorMatrix::Bt2020;
    const int bits = test->bit_depth();
    const int eotf = static_cast<int>(display->eotf);
    Halide::Runtime::Buffer<float, 2> rgb2dkl = cvvdp::rgb2dkl_buffer(*display);
    Halide::Runtime::Buffer<float, 2> filters = cvvdp::temporal_filters(test->frames_per_second());
    cvvdp::RingBuffers rings(width, height, fl);

    // Padding, as main does it: main decodes min(fl, N) frames ahead.
    const int decoded_ahead = std::min(fl, static_cast<int>(frames.size()));
    for (int source : cvvdp::padding_frame_sources(fl, decoded_ahead, version->temporal_padding)) {
        FramePair &pair = frames[source];
        const int slot = rings.take_slot();
        Halide::Runtime::Buffer<float, 3> test_slot = rings.test.sliced(3, slot);
        Halide::Runtime::Buffer<float, 3> ref_slot = rings.ref.sliced(3, slot);
        if (pad(pair.test.y, pair.test.u, pair.test.v, pair.ref.y, pair.ref.u, pair.ref.v, bits,
                sub_x, sub_y, bt2020, eotf, display->y_peak, display->y_black, display->y_refl,
                display->gamma, rgb2dkl, test_slot, ref_slot) != 0) {
            std::fprintf(stderr, "error: padding pipeline failed\n");
            return 1;
        }
    }

    FILE *out = std::fopen(argv[6], "wb");
    if (out == nullptr) {
        std::fprintf(stderr, "error: can't write '%s'\n", argv[6]);
        return 1;
    }
    Halide::Runtime::Buffer<float, 4> temporal(width, height, 4, 2);
    for (FramePair &pair : frames) {
        const int slot = rings.take_slot();
        Halide::Runtime::Buffer<float, 3> test_slot = rings.test.sliced(3, slot);
        Halide::Runtime::Buffer<float, 3> ref_slot = rings.ref.sliced(3, slot);
        if (debug(pair.test.y, pair.test.u, pair.test.v, pair.ref.y, pair.ref.u, pair.ref.v, bits,
                  sub_x, sub_y, bt2020, eotf, display->y_peak, display->y_black, display->y_refl,
                  display->gamma, rgb2dkl, rings.test, rings.ref, slot, filters, test_slot,
                  ref_slot, temporal) != 0) {
            std::fprintf(stderr, "error: temporal debug pipeline failed\n");
            std::fclose(out);
            return 1;
        }
        std::fwrite(temporal.data(), sizeof(float), temporal.number_of_elements(), out);
    }
    std::fclose(out);
    std::printf("%d %d %d %zu\n", width, height, fl, frames.size());
    return 0;
}
