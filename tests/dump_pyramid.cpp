// Developer tool for tests/compare_pyramid.py (stage 5), compare_csf.py
// (stage 6) and compare_masking.py (stage 7): runs a pair of videos through
// stages 1 to <stage> frame by frame, exactly as main does (look-ahead,
// padding order, cvvdp_pad for padding frames, ring buffers, temporal
// filters, band count, CSF curves, masking values), but with a
// cvvdp_levels_debug pipeline for real frames (cvvdp_pyramid_debug,
// cvvdp_csf_debug or cvvdp_masking_debug), and saves that stage's result for
// the last frame.
//
// Usage: dump_pyramid <stage> <test video> <ref video> <version> <display> <frames> <output.raw>
// <stage> is 5, 6 or 7. Only the first <frames> frames are used (as if the
// videos ended there). Writes the last frame's levels 0 to band_count - 1 one
// after another, each width_b * height_b * channels float32 values: (x, y,
// channel) with x fastest. Level b is ceil(w_{b-1} / 2) x ceil(h_{b-1} / 2).
// The channels are those of cvvdp_levels_debug in the generator:
//   stage 5 (10): test contrast x4, reference contrast x4, test log10 L_bkg,
//                 reference log10 L_bkg
//   stage 6 (8):  S_test x4, S_ref x4
//   stage 7 (4):  D x4
// Prints "<width> <height> <fl> <frames> <band count> <ppd>".

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "HalideBuffer.h"
#include "bands.h"
#include "csf.h"
#include "cvvdp_csf_debug_u16.h"
#include "cvvdp_csf_debug_u8.h"
#include "cvvdp_masking_debug_u16.h"
#include "cvvdp_masking_debug_u8.h"
#include "masking.h"
#include "cvvdp_pad_u16.h"
#include "cvvdp_pad_u8.h"
#include "cvvdp_params.h"
#include "cvvdp_pyramid_debug_u16.h"
#include "cvvdp_pyramid_debug_u8.h"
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
    if (argc != 8) {
        std::fprintf(stderr, "Usage: dump_pyramid <stage> <test video> <ref video> <version> "
                     "<display> <frames> <output.raw>\n");
        return 2;
    }
    const int stage = std::atoi(argv[1]);
    if (stage < 5 || stage > 7) {
        std::fprintf(stderr, "error: stage must be 5, 6 or 7\n");
        return 2;
    }
    const int channels = (stage == 5) ? 10 : (stage == 6) ? 8 : 4;
    // Read the rest of the arguments as if the stage weren't there.
    argv++;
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
    const std::vector<double> bands =
        cvvdp::band_frequencies(width, height, display->ppd, version->bands_below_min_freq,
                                version->old_band_peaks);
    if (bands.empty()) {
        std::fprintf(stderr, "error: the video is too small for any spatial bands\n");
        return 1;
    }
    const int band_count = static_cast<int>(bands.size());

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
    // All these pipelines share one signature (see cvvdp_levels_debug).
    decltype(&cvvdp_pyramid_debug_u8) debug = nullptr;
    if (stage == 5) {
        debug = is_16_bit ? cvvdp_pyramid_debug_u16 : cvvdp_pyramid_debug_u8;
    } else if (stage == 6) {
        debug = is_16_bit ? cvvdp_csf_debug_u16 : cvvdp_csf_debug_u8;
    } else {
        debug = is_16_bit ? cvvdp_masking_debug_u16 : cvvdp_masking_debug_u8;
    }
    const bool sub_x = test->chroma_subsampling() != ChromaSubsampling::Yuv444;
    const bool sub_y = test->chroma_subsampling() == ChromaSubsampling::Yuv420;
    const bool bt2020 = test->color_matrix() == ColorMatrix::Bt2020;
    const int bits = test->bit_depth();
    const int eotf = static_cast<int>(display->eotf);
    Halide::Runtime::Buffer<float, 2> rgb2dkl = cvvdp::rgb2dkl_buffer(*display);
    Halide::Runtime::Buffer<float, 2> filters = cvvdp::temporal_filters(test->frames_per_second());
    cvvdp::RingBuffers rings(width, height, fl);
    Halide::Runtime::Buffer<float, 3> csf_curves =
        cvvdp::csf_curves(bands, version->sensitivity_correction);
    // Not const: Halide takes buffers as non-const halide_buffer_t pointers.
    cvvdp::MaskingParams masking = cvvdp::masking_params(*version);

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

    // One output buffer per level: the real size for the levels in use,
    // 1x1 for the rest (the pipeline fills those with a constant).
    std::vector<Halide::Runtime::Buffer<float, 3>> levels;
    int level_width = width;
    int level_height = height;
    for (int b = 0; b < cvvdp::kMaxBands; b++) {
        if (b < band_count) {
            levels.emplace_back(level_width, level_height, channels);
        } else {
            levels.emplace_back(1, 1, channels);
        }
        level_width = (level_width + 1) / 2;
        level_height = (level_height + 1) / 2;
    }

    for (FramePair &pair : frames) {
        const int slot = rings.take_slot();
        Halide::Runtime::Buffer<float, 3> test_slot = rings.test.sliced(3, slot);
        Halide::Runtime::Buffer<float, 3> ref_slot = rings.ref.sliced(3, slot);
        if (debug(pair.test.y, pair.test.u, pair.test.v, pair.ref.y, pair.ref.u, pair.ref.v, bits,
                  sub_x, sub_y, bt2020, eotf, display->y_peak, display->y_black, display->y_refl,
                  display->gamma, rgb2dkl, rings.test, rings.ref, slot, filters, band_count,
                  csf_curves, version->lum_adapt_reference, version->csf_extrapolate,
                  masking.mask_p, masking.mask_q, masking.xcm_pow, masking.d_max_pow,
                  test_slot, ref_slot, levels[0], levels[1], levels[2], levels[3], levels[4],
                  levels[5], levels[6], levels[7], levels[8], levels[9], levels[10], levels[11],
                  levels[12], levels[13]) != 0) {
            std::fprintf(stderr, "error: stage %d debug pipeline failed\n", stage);
            return 1;
        }
    }

    // The last frame's levels in use.
    FILE *out = std::fopen(argv[6], "wb");
    if (out == nullptr) {
        std::fprintf(stderr, "error: can't write '%s'\n", argv[6]);
        return 1;
    }
    for (int b = 0; b < band_count; b++) {
        std::fwrite(levels[b].data(), sizeof(float), levels[b].number_of_elements(), out);
    }
    std::fclose(out);
    std::printf("%d %d %d %zu %d %.17g\n", width, height, fl, frames.size(), band_count,
                display->ppd);
    return 0;
}
