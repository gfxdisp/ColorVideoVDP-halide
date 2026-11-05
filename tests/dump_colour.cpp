// Developer tool for tests/compare_colour.py: runs stages 1-3 (input ->
// RGB -> display model -> A, RG, YV) on the first frame of a video and saves
// the result, so it can be compared with the official PyTorch code.
//
// Usage: dump_colour <video> <display> <output.raw>
// Writes width*height*3 float32 values: A, then RG, then YV, each a full
// image with x varying fastest. Prints how it read the video:
// "<width> <height> <bit depth> <chroma subsampling x><chroma subsampling y> (1/0) <bt709|bt2020>".

#include <cmath>
#include <cstdio>
#include <limits>
#include <optional>
#include <string>

#include "HalideBuffer.h"
#include "cvvdp_pad_u16.h"
#include "cvvdp_pad_u8.h"
#include "cvvdp_params.h"  // cvvdp::ResizeMode
#include "display_model.h"
#include "video_reader.h"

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
    YuvFrame frame;
    if (reader->next_frame(frame) != VideoReader::Status::Frame) {
        std::fprintf(stderr, "error: no frame decoded\n");
        return 1;
    }

    Halide::Runtime::Buffer<float, 2> rgb2dkl = cvvdp::rgb2dkl_buffer(*display);

    // Small 3-slot rings, written the way main does it: the output is a slice
    // (one slot) of each ring. The same frame is used for test and reference,
    // and only the test result is saved. The rings start as NaN so we can
    // check that exactly the sliced slot was written.
    const int slots = 3;
    const int write_ring_index = 1;
    Halide::Runtime::Buffer<float, 4> test_ring(reader->width(), reader->height(), 3, slots);
    Halide::Runtime::Buffer<float, 4> ref_ring(reader->width(), reader->height(), 3, slots);
    test_ring.fill(std::numeric_limits<float>::quiet_NaN());
    ref_ring.fill(std::numeric_limits<float>::quiet_NaN());
    Halide::Runtime::Buffer<float, 3> test_ring_write_slot = test_ring.sliced(3, write_ring_index);
    Halide::Runtime::Buffer<float, 3> ref_ring_write_slot = ref_ring.sliced(3, write_ring_index);
    const bool chroma_subsampling_x = reader->chroma_subsampling() != ChromaSubsampling::Yuv444;
    const bool chroma_subsampling_y = reader->chroma_subsampling() == ChromaSubsampling::Yuv420;
    const bool bt2020 = reader->color_matrix() == ColorMatrix::Bt2020;
    decltype(&cvvdp_pad_u8) pad = reader->bit_depth() > 8 ? cvvdp_pad_u16 : cvvdp_pad_u8;
    const int err = pad(frame.y, frame.u, frame.v, frame.y, frame.u, frame.v, reader->bit_depth(),
                        chroma_subsampling_x, chroma_subsampling_y, bt2020,
                        static_cast<int>(cvvdp::ResizeMode::None), static_cast<int>(display->eotf),
                        display->y_peak, display->y_black, display->y_refl, display->gamma,
                        rgb2dkl, test_ring_write_slot, ref_ring_write_slot);
    if (err != 0) {
        std::fprintf(stderr, "error: pipeline failed (%d)\n", err);
        return 1;
    }

    // The written slot must have no NaNs left, and the others must be untouched.
    for (int slot = 0; slot < slots; slot++) {
        const Halide::Runtime::Buffer<float, 3> view = test_ring.sliced(3, slot);
        int nans = 0;
        view.for_each_value([&](float v) { nans += std::isnan(v) ? 1 : 0; });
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
    // One slot of a freshly allocated ring is dense in exactly this order (x, y, c).
    std::fwrite(test_ring_write_slot.data(), sizeof(float),
                test_ring_write_slot.number_of_elements(), out);
    std::fclose(out);
    std::printf("%d %d %d %d%d %s\n", reader->width(), reader->height(), reader->bit_depth(),
                chroma_subsampling_x ? 1 : 0, chroma_subsampling_y ? 1 : 0,
                bt2020 ? "bt2020" : "bt709");
    return 0;
}
