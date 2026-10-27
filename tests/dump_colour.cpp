// Developer tool for tests/compare_colour.py: runs stages 1-3 (input ->
// RGB -> display model -> A, RG, YV) on the first frame of a video and saves
// the result, so it can be compared with the official PyTorch code.
//
// Usage: dump_colour <video> <display> <output.raw>
// Writes width*height*3 float32 values: A, then RG, then YV, each a full
// image with x varying fastest. Prints how it read the video:
// "<width> <height> <bit depth> <chroma shift x><chroma shift y> <bt709|bt2020>".

#include <cstdio>
#include <optional>
#include <string>

#include "HalideBuffer.h"
#include "cvvdp_pad_u16.h"
#include "cvvdp_pad_u8.h"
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

    Halide::Runtime::Buffer<float, 2> rgb2dkl(3, 3);
    for (int row = 0; row < 3; row++) {
        for (int col = 0; col < 3; col++) {
            rgb2dkl(col, row) = display->rgb2dkl[row][col];
        }
    }

    // A one-slot "ring" each for test and reference; the same frame is used
    // for both, and only the test result is saved.
    Halide::Runtime::Buffer<float, 4> test_slot(reader->width(), reader->height(), 3, 1);
    Halide::Runtime::Buffer<float, 4> ref_slot(reader->width(), reader->height(), 3, 1);
    const int shift_x = reader->chroma_subsampling() == ChromaSubsampling::Yuv444 ? 0 : 1;
    const int shift_y = reader->chroma_subsampling() == ChromaSubsampling::Yuv420 ? 1 : 0;
    const bool bt2020 = reader->color_matrix() == ColorMatrix::Bt2020;
    decltype(&cvvdp_pad_u8) pad = reader->bit_depth() > 8 ? cvvdp_pad_u16 : cvvdp_pad_u8;
    const int err = pad(frame.y, frame.u, frame.v, frame.y, frame.u, frame.v, reader->bit_depth(),
                        shift_x, shift_y, bt2020, static_cast<int>(display->eotf),
                        display->y_peak, display->y_black, display->y_refl, display->gamma,
                        rgb2dkl, test_slot, ref_slot);
    if (err != 0) {
        std::fprintf(stderr, "error: pipeline failed (%d)\n", err);
        return 1;
    }

    FILE *out = std::fopen(argv[3], "wb");
    if (out == nullptr) {
        std::fprintf(stderr, "error: can't write '%s'\n", argv[3]);
        return 1;
    }
    // A freshly allocated buffer is dense in exactly this order (x, y, c).
    std::fwrite(test_slot.data(), sizeof(float), test_slot.number_of_elements(), out);
    std::fclose(out);
    std::printf("%d %d %d %d%d %s\n", reader->width(), reader->height(), reader->bit_depth(),
                shift_x, shift_y, bt2020 ? "bt2020" : "bt709");
    return 0;
}
