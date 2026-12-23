// Developer tool for tests/compare_colour.py: runs stages 1-3 (input ->
// RGB -> display model -> A, RG, YV) on the first frame of a video and saves
// the result, so it can be compared with the official PyTorch code.
//
// Usage: dump_colour <video> <display> <output.raw>
// Writes width*height*3 float32 values: A, then RG, then YV, each a full
// image with x varying fastest. Prints how it read the video:
// "<width> <height> <bit depth> <chroma subsampling x><chroma subsampling y> (1/0) <bt709|bt2020|bt601>",
// followed by " full" for full-range video.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <vector>

#include "HalideBuffer.h"
#include "HalideRuntime.h"  // halide_float16_bits_to_float
#include "cvvdp_colour_yuv_cpu_u16.h"
#include "cvvdp_colour_yuv_cpu_u8.h"
#include "cvvdp_params.h"  // cvvdp::ResizeMode
#include "display_model.h"
#include "temporal.h"      // cvvdp::kRingType
#include "video_reader.h"
#include "ycbcr.h"         // cvvdp::ycbcr_coefficients

int main(int argc, char **argv) {
    if (argc != 4) {
        std::fprintf(stderr, "Usage: dump_colour <video> <display> <output.raw>\n");
        return 2;
    }
    const std::string video_path = argv[1];
    const std::optional<cvvdp::DisplayParams> display = cvvdp::display_params(argv[2]);
    if (!display) {
        std::fprintf(stderr, "error: unknown display '%s'\n", argv[2]);
        return 2;
    }

    std::optional<VideoReader> reader = VideoReader::open(video_path);
    if (!reader) {
        return 1;
    }
    if (reader->is_rgb()) {
        std::fprintf(stderr, "error: '%s' is an RGB video; dump_colour only checks Y'CbCr\n",
                     video_path.c_str());
        return 1;
    }
    VideoFrame frame;
    if (reader->next_frame(frame) != VideoReader::Status::Frame) {
        std::fprintf(stderr, "error: no frame decoded\n");
        return 1;
    }

    Halide::Runtime::Buffer<float, 2> rgb2dkl = cvvdp::rgb2dkl_buffer(*display);

    // A small 3-slot ring, written the way the library does it: float16 (as
    // the colour pipelines output, cvvdp::kRingType), and the output is a
    // slice (one slot) of the ring. The ring starts as NaN so we can check
    // that exactly the sliced slot was written. Its samples are read as their
    // 16-bit patterns (the runtime has no float16 type).
    const int slots = 3;
    const int write_ring_index = 1;
    Halide::Runtime::Buffer<void, 4> test_ring(cvvdp::kRingType, reader->width(), reader->height(),
                                               3, slots);
    uint16_t *ring_bits = static_cast<uint16_t *>(test_ring.data());
    const size_t slot_size = static_cast<size_t>(reader->width()) * reader->height() * 3;
    const uint16_t float16_nan = 0x7e00;
    std::fill(ring_bits, ring_bits + slot_size * slots, float16_nan);
    Halide::Runtime::Buffer<void, 3> test_ring_write_slot = test_ring.sliced(3, write_ring_index);
    const bool chroma_subsampling_x = reader->chroma_subsampling() != ChromaSubsampling::Yuv444;
    const bool chroma_subsampling_y = reader->chroma_subsampling() == ChromaSubsampling::Yuv420;
    const cvvdp_colour_space matrix = reader->color_matrix() == ColorMatrix::Bt2020  ? CVVDP_BT2020
                                      : reader->color_matrix() == ColorMatrix::Bt601 ? CVVDP_BT601
                                                                                     : CVVDP_BT709;
    const cvvdp::YcbcrCoefficients k = cvvdp::ycbcr_coefficients(
        reader->bit_depth(), reader->full_range() ? CVVDP_RANGE_FULL : CVVDP_RANGE_LIMITED, matrix);
    decltype(&cvvdp_colour_yuv_cpu_u8) colour =
        reader->bit_depth() > 8 ? cvvdp_colour_yuv_cpu_u16 : cvvdp_colour_yuv_cpu_u8;
    const int err = colour(frame.y, frame.u, frame.v, chroma_subsampling_x, chroma_subsampling_y,
                           k.y_div, k.y_sub, k.c_div, k.c_sub, k.cr_r, k.cb_g, k.cr_g, k.cb_b,
                           static_cast<int>(cvvdp::ResizeMode::None),
                           static_cast<int>(display->eotf), display->y_peak, display->y_black,
                           display->y_refl, display->gamma, display->exposure, rgb2dkl,
                           test_ring_write_slot);
    if (err != 0) {
        std::fprintf(stderr, "error: pipeline failed (%d)\n", err);
        return 1;
    }

    // The written slot must have no NaNs left, and the others must be untouched.
    // (A fresh ring is dense, slot last: slot k is slot_size samples from k * slot_size.)
    for (int slot = 0; slot < slots; slot++) {
        int nans = 0;
        for (size_t i = 0; i < slot_size; i++) {
            nans += std::isnan(halide_float16_bits_to_float(ring_bits[slot * slot_size + i])) ? 1 : 0;
        }
        const bool expect_written = slot == write_ring_index;
        if ((nans == 0) != expect_written) {
            std::fprintf(stderr, "error: ring slot %d %s\n", slot,
                         expect_written ? "was not fully written" : "was written by mistake");
            return 1;
        }
    }

    FILE *out = std::fopen(argv[3], "wb");
    if (out == nullptr) {
        std::fprintf(stderr, "error: can't write '%s'\n", argv[3]);
        return 1;
    }
    // The written slot, in its own order (x, y, c), as float32.
    std::vector<float> values(slot_size);
    for (size_t i = 0; i < slot_size; i++) {
        values[i] = halide_float16_bits_to_float(ring_bits[write_ring_index * slot_size + i]);
    }
    std::fwrite(values.data(), sizeof(float), values.size(), out);
    std::fclose(out);
    std::printf("%d %d %d %d%d %s%s\n", reader->width(), reader->height(), reader->bit_depth(),
                chroma_subsampling_x ? 1 : 0, chroma_subsampling_y ? 1 : 0,
                matrix == CVVDP_BT2020 ? "bt2020" : matrix == CVVDP_BT601 ? "bt601" : "bt709",
                reader->full_range() ? " full" : "");
    return 0;
}
