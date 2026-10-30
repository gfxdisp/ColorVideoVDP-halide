// cvvdp_halide: ColorVideoVDP in Halide.
//
// Usage: cvvdp_halide --test <file> --ref <file> [--version V] [--display NAME]
//                     [--heatmap <file>]
//
// Inputs are either two images (PNG/JPEG) or two videos. Prints "JOD: <score>"
// and "Time: <ms> ms"; tests/compare_reference.py reads these lines.
//
// Flow (see the design diagram):
//   1. main reads the arguments and opens both inputs.
//   2. It computes the temporal filter length fl = 2*ceil(0.125*fps) + 1 and
//      creates a ring buffer of fl colour-transformed frames each for test and
//      reference, plus a one-frame heatmap buffer if --heatmap is given.
//   3. It feeds frames, one at a time, to the per-frame pipeline: first fl-1
//      padding frames (only written into the ring buffers), then the real
//      frames, each of which returns a quality value Q.
//   4. It pools the per-frame Q values into the final JOD score.
// The Halide pipelines (src/generators/cvvdp_generator.cpp) so far do stages
// 1-4 (input -> display model -> A, RG, YV -> temporal filtering); Q and the
// pooling are not written yet.

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "HalideBuffer.h"
#include "bands.h"
#include "cvvdp_frame_u16.h"
#include "cvvdp_frame_u8.h"
#include "cvvdp_image_u16.h"
#include "cvvdp_image_u8.h"
#include "cvvdp_pad_u16.h"
#include "cvvdp_pad_u8.h"
#include "cvvdp_params.h"
#include "cvvdp_versions.h"
#include "display_model.h"
#include "halide_image_io.h"
#include "temporal.h"
#include "video_reader.h"

namespace {

// ---- Arguments ---------------------------------------------------------------

struct Options {
    std::string test_path;
    std::string ref_path;
    const cvvdp::VersionParams *version = &cvvdp::kVersions[0];  // first = default
    std::string display = "standard_4k";
    cvvdp::DisplayParams display_params{};  // looked up from `display`
    std::string heatmap_path;  // empty: no heatmap
};

void print_usage() {
    std::fprintf(stderr,
                 "Usage: cvvdp_halide --test <file> --ref <file> [options]\n"
                 "\n"
                 "Compares a test image or video against a reference with ColorVideoVDP.\n"
                 "Both inputs must be images (.png, .jpg) or both videos.\n"
                 "\n"
                 "Options:\n"
                 "  --version V      model version:");
    for (const cvvdp::VersionParams &v : cvvdp::kVersions) {
        std::fprintf(stderr, " %s", v.version);
    }
    std::fprintf(stderr, " (default %s)\n", cvvdp::kVersions[0].version);
    std::fprintf(stderr,
                 "  --display NAME   display model from data/display_models.json\n"
                 "                   (default standard_4k)\n"
                 "  --heatmap FILE   also save a per-pixel difference heatmap to FILE\n");
}

const cvvdp::VersionParams *find_version(const std::string &name) {
    for (const cvvdp::VersionParams &v : cvvdp::kVersions) {
        if (name == v.version) {
            return &v;
        }
    }
    return nullptr;
}

// Returns nullopt (after printing why) if the arguments are invalid.
std::optional<Options> parse_args(int argc, char **argv) {
    Options options;
    for (int i = 1; i < argc; i++) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage();
            return std::nullopt;
        }
        // Every option takes a value.
        if (i + 1 >= argc) {
            std::fprintf(stderr, "error: %s needs a value\n\n", arg.c_str());
            print_usage();
            return std::nullopt;
        }
        const std::string value = argv[++i];
        if (arg == "--test") {
            options.test_path = value;
        } else if (arg == "--ref") {
            options.ref_path = value;
        } else if (arg == "--version") {
            options.version = find_version(value);
            if (options.version == nullptr) {
                std::fprintf(stderr, "error: unknown version '%s'\n\n", value.c_str());
                print_usage();
                return std::nullopt;
            }
        } else if (arg == "--display") {
            options.display = value;
        } else if (arg == "--heatmap") {
            options.heatmap_path = value;
        } else {
            std::fprintf(stderr, "error: unknown option '%s'\n\n", arg.c_str());
            print_usage();
            return std::nullopt;
        }
    }
    if (options.test_path.empty() || options.ref_path.empty()) {
        std::fprintf(stderr, "error: --test and --ref are both required\n\n");
        print_usage();
        return std::nullopt;
    }
    const std::optional<cvvdp::DisplayParams> display = cvvdp::display_params(options.display);
    if (!display) {
        std::fprintf(stderr, "error: unknown display '%s'. Known displays:", options.display.c_str());
        cvvdp::print_display_names();
        std::fprintf(stderr, "\n");
        return std::nullopt;
    }
    options.display_params = *display;
    return options;
}

// Images are recognised by extension; everything else is opened as a video.
bool is_image_path(const std::string &path) {
    const size_t dot = path.find_last_of('.');
    if (dot == std::string::npos) {
        return false;
    }
    std::string ext = path.substr(dot + 1);
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext == "png" || ext == "jpg" || ext == "jpeg";
}

// Chooses the spatial frequency bands for a width x height input (stage 5)
// and prints them. Returns nullopt (after printing why) if the input is too
// small. The count depends on the version (see band_frequencies()).
std::optional<std::vector<double>> choose_bands(int width, int height, double ppd,
                                                const cvvdp::VersionParams &version) {
    std::vector<double> frequencies =
        cvvdp::band_frequencies(width, height, ppd, version.bands_below_min_freq);
    if (frequencies.empty()) {
        std::fprintf(stderr, "error: %dx%d is too small to compare\n", width, height);
        return std::nullopt;
    }
    std::printf("Spatial bands: %zu at %.4g pixels/degree; peaks (cycles/degree):",
                frequencies.size(), ppd);
    for (double frequency : frequencies) {
        std::printf(" %.4g", frequency);
    }
    std::printf("\n");
    return frequencies;
}

// ---- Images ----------------------------------------------------------------------

// Loads an 8- or 16-bit RGB image. Returns nullopt (after printing why) if
// it can't be loaded or isn't RGB.
std::optional<Halide::Runtime::Buffer<void, 3>> load_rgb_image(const std::string &path) {
    // load() returns false on failure; load_image() would abort the program.
    Halide::Runtime::Buffer<> image;
    if (!Halide::Tools::load(path, &image)) {
        std::fprintf(stderr, "error: could not load '%s'\n", path.c_str());
        return std::nullopt;
    }
    if (image.dimensions() != 3 || image.channels() != 3) {
        std::fprintf(stderr, "error: '%s' is not an RGB image (grey and alpha images are not "
                     "supported yet)\n", path.c_str());
        return std::nullopt;
    }
    return Halide::Runtime::Buffer<void, 3>(image);
}

// Returns the per-frame Q values (one, for an image), or nullopt on error.
std::optional<std::vector<float>> run_images(const Options &options) {
    std::optional<Halide::Runtime::Buffer<void, 3>> test = load_rgb_image(options.test_path);
    std::optional<Halide::Runtime::Buffer<void, 3>> ref = load_rgb_image(options.ref_path);
    if (!test || !ref) {
        return std::nullopt;
    }
    if (test->width() != ref->width() || test->height() != ref->height()) {
        std::fprintf(stderr, "error: test is %dx%d but reference is %dx%d\n", test->width(),
                     test->height(), ref->width(), ref->height());
        return std::nullopt;
    }
    // The pipeline's input type is fixed when it's compiled: pick the 8- or
    // 16-bit version (both have the same signature).
    if (test->type() != ref->type()) {
        std::fprintf(stderr, "error: test and reference images must have the same bit depth\n");
        return std::nullopt;
    }
    const bool is_16_bit = test->type() == halide_type_of<uint16_t>();
    decltype(&cvvdp_image_u8) image_pipeline = is_16_bit ? cvvdp_image_u16 : cvvdp_image_u8;
    std::printf("Images: %dx%d, %d-bit\n", test->width(), test->height(), is_16_bit ? 16 : 8);
    const std::optional<std::vector<double>> bands =
        choose_bands(test->width(), test->height(), options.display_params.ppd, *options.version);
    if (!bands) {
        return std::nullopt;
    }

    // The pipeline always outputs a heatmap; --heatmap only decides whether
    // it's saved.
    Halide::Runtime::Buffer<float, 2> heatmap(test->width(), test->height());
    Halide::Runtime::Buffer<float, 0> q = Halide::Runtime::Buffer<float, 0>::make_scalar();
    Halide::Runtime::Buffer<float, 2> rgb2dkl = cvvdp::rgb2dkl_buffer(options.display_params);
    const cvvdp::DisplayParams &dm = options.display_params;
    const int err = image_pipeline(*test, *ref, static_cast<int>(dm.eotf), dm.y_peak, dm.y_black,
                                   dm.y_refl, dm.gamma, rgb2dkl, q, heatmap);
    if (err != 0) {
        std::fprintf(stderr, "error: the image pipeline failed (%d)\n", err);
        return std::nullopt;
    }
    return std::vector<float>{q()};
}

// ---- Videos ----------------------------------------------------------------------

const char *chroma_name(ChromaSubsampling chroma) {
    switch (chroma) {
    case ChromaSubsampling::Yuv420: return "4:2:0";
    case ChromaSubsampling::Yuv422: return "4:2:2";
    case ChromaSubsampling::Yuv444: return "4:4:4";
    }
    return "?";
}

// Checks that test and reference can be compared frame by frame.
bool videos_match(const VideoReader &test, const VideoReader &ref) {
    if (test.width() != ref.width() || test.height() != ref.height()) {
        std::fprintf(stderr, "error: test is %dx%d but reference is %dx%d\n", test.width(),
                     test.height(), ref.width(), ref.height());
        return false;
    }
    // Like the official (without --temp-resample), which compares the rates
    // exactly.
    if (test.frames_per_second() != ref.frames_per_second()) {
        std::fprintf(stderr, "error: test is %g fps but reference is %g fps\n",
                     test.frames_per_second(), ref.frames_per_second());
        return false;
    }
    return true;
}

// A decoded test frame and the reference frame at the same position.
struct FramePair {
    YuvFrame test;
    YuvFrame ref;
};

// Everything the video pipeline calls need that stays the same for a whole
// video. The u8 and u16 pipelines have the same signature, so plain function
// pointers can hold whichever matches the video's bit depth.
struct VideoPipelines {
    decltype(&cvvdp_pad_u8) pad;
    decltype(&cvvdp_frame_u8) frame;
    int bit_depth;
    bool chroma_subsampling_x;  // U/V are half width (4:2:0, 4:2:2)
    bool chroma_subsampling_y;  // U/V are half height (4:2:0)
    bool bt2020;
    cvvdp::DisplayParams display;
    Halide::Runtime::Buffer<float, 2> rgb2dkl;
    Halide::Runtime::Buffer<float, 2> temporal_filters;  // (fl, 4), from the fps
    int band_count;  // spatial frequency bands, from choose_bands()
};

VideoPipelines make_video_pipelines(const VideoReader &reader, const cvvdp::DisplayParams &display) {
    const bool is_16_bit = reader.bit_depth() > 8;
    VideoPipelines p;
    p.pad = is_16_bit ? cvvdp_pad_u16 : cvvdp_pad_u8;
    p.frame = is_16_bit ? cvvdp_frame_u16 : cvvdp_frame_u8;
    p.bit_depth = reader.bit_depth();
    p.chroma_subsampling_x = reader.chroma_subsampling() != ChromaSubsampling::Yuv444;
    p.chroma_subsampling_y = reader.chroma_subsampling() == ChromaSubsampling::Yuv420;
    p.bt2020 = reader.color_matrix() == ColorMatrix::Bt2020;
    p.display = display;
    p.rgb2dkl = cvvdp::rgb2dkl_buffer(display);
    p.temporal_filters = cvvdp::temporal_filters(reader.frames_per_second());
    p.band_count = 0;  // set by run_videos once the bands are chosen
    return p;
}

// A padding frame: colour-transforms the pair into ring slot `slot`. The
// output buffers are slices of the rings (one slot each, as a 3D view with no
// copy), so Halide writes straight into them. Returns false on error.
bool run_pad(VideoPipelines &p, FramePair &pair, cvvdp::RingBuffers &rings, int slot) {
    Halide::Runtime::Buffer<float, 3> test_ring_write_slot = rings.test.sliced(3, slot);
    Halide::Runtime::Buffer<float, 3> ref_ring_write_slot = rings.ref.sliced(3, slot);
    const cvvdp::DisplayParams &dm = p.display;
    const int err = p.pad(pair.test.y, pair.test.u, pair.test.v, pair.ref.y, pair.ref.u, pair.ref.v,
                          p.bit_depth, p.chroma_subsampling_x, p.chroma_subsampling_y, p.bt2020,
                          static_cast<int>(dm.eotf), dm.y_peak, dm.y_black, dm.y_refl, dm.gamma,
                          p.rgb2dkl, test_ring_write_slot, ref_ring_write_slot);
    if (err != 0) {
        std::fprintf(stderr, "error: the padding pipeline failed (%d)\n", err);
        return false;
    }
    return true;
}

// A real frame: writes ring slot `slot` like run_pad, reads the other fl-1
// slots, and returns the frame's Q (nullopt on error). The whole rings are
// passed as inputs and only the write slot as outputs; the pipeline never
// reads the write slot, so reads and writes don't touch the same memory.
std::optional<float> run_frame(VideoPipelines &p, FramePair &pair, cvvdp::RingBuffers &rings, int slot,
                               Halide::Runtime::Buffer<float, 2> &heatmap) {
    Halide::Runtime::Buffer<float, 3> test_ring_write_slot = rings.test.sliced(3, slot);
    Halide::Runtime::Buffer<float, 3> ref_ring_write_slot = rings.ref.sliced(3, slot);
    Halide::Runtime::Buffer<float, 0> q = Halide::Runtime::Buffer<float, 0>::make_scalar();
    const cvvdp::DisplayParams &dm = p.display;
    const int err = p.frame(pair.test.y, pair.test.u, pair.test.v, pair.ref.y, pair.ref.u,
                            pair.ref.v, p.bit_depth, p.chroma_subsampling_x, p.chroma_subsampling_y,
                            p.bt2020,
                            static_cast<int>(dm.eotf), dm.y_peak, dm.y_black, dm.y_refl, dm.gamma,
                            p.rgb2dkl, rings.test, rings.ref, slot, p.temporal_filters,
                            p.band_count, test_ring_write_slot, ref_ring_write_slot, q, heatmap);
    if (err != 0) {
        std::fprintf(stderr, "error: the frame pipeline failed (%d)\n", err);
        return std::nullopt;
    }
    return q();
}

enum class PairStatus { Frame, End, Error };

// Decodes the next frame of both videos. Ends when either video ends (so the
// shorter one decides the length, as in the official), warning if the other
// still has frames.
PairStatus next_pair(VideoReader &test, VideoReader &ref, FramePair &pair) {
    const VideoReader::Status test_status = test.next_frame(pair.test);
    const VideoReader::Status ref_status = ref.next_frame(pair.ref);
    if (test_status == VideoReader::Status::Error || ref_status == VideoReader::Status::Error) {
        return PairStatus::Error;
    }
    if (test_status == VideoReader::Status::End || ref_status == VideoReader::Status::End) {
        if (test_status != ref_status) {
            std::fprintf(stderr, "warning: the %s video has more frames; comparing only the "
                         "frames both have\n",
                         test_status == VideoReader::Status::Frame ? "test" : "reference");
        }
        return PairStatus::End;
    }
    return PairStatus::Frame;
}

std::optional<std::vector<float>> run_videos(const Options &options) {
    std::optional<VideoReader> test = VideoReader::open(options.test_path);
    std::optional<VideoReader> ref = VideoReader::open(options.ref_path);
    if (!test || !ref || !videos_match(*test, *ref)) {
        return std::nullopt;
    }
    const int width = test->width();
    const int height = test->height();
    const double fps = test->frames_per_second();
    const int fl = cvvdp::temporal_filter_length(fps);
    const cvvdp::TemporalPadding padding = options.version->temporal_padding;

    // Decode the first min(fl, N) frames ahead. Symmetric padding needs
    // frames 1..fl-1 before frame 0 can be scored, and decoding ahead also
    // tells us if the video is shorter than the filter. Each kept frame only
    // holds a reference to FFmpeg's data, so this costs no copies.
    std::vector<FramePair> lookahead;
    while (static_cast<int>(lookahead.size()) < fl) {
        FramePair pair;
        const PairStatus status = next_pair(*test, *ref, pair);
        if (status == PairStatus::Error) {
            return std::nullopt;
        }
        if (status == PairStatus::End) {
            break;
        }
        lookahead.push_back(std::move(pair));
    }
    if (lookahead.empty()) {
        std::fprintf(stderr, "error: the videos have no frames\n");
        return std::nullopt;
    }
    // Set if the whole video fitted in the look-ahead (so N is known).
    const bool ended_early = static_cast<int>(lookahead.size()) < fl;
    const int known_frame_count = static_cast<int>(lookahead.size());

    // The official scores a one-frame video as an image (it decides by
    // N_frames == 1). Our image pipeline takes RGB, not YUV, so this needs a
    // YUV version of it first.
    if (ended_early && known_frame_count == 1) {
        std::fprintf(stderr, "error: one-frame videos are not supported yet (the official "
                     "scores them as images)\n");
        return std::nullopt;
    }

    VideoPipelines pipelines = make_video_pipelines(*test, options.display_params);
    // The frame pipeline always outputs a heatmap; --heatmap only decides
    // whether it's saved.
    Halide::Runtime::Buffer<float, 2> heatmap(width, height);
    cvvdp::RingBuffers rings(width, height, fl);
    std::printf("Video: %dx%d, %g fps, %d-bit %s %s\n", width, height, fps, test->bit_depth(),
                chroma_name(test->chroma_subsampling()),
                test->color_matrix() == ColorMatrix::Bt2020 ? "BT.2020" : "BT.709");
    std::printf("Temporal filter: %d frames, %s padding; ring buffers %.1f MB\n", fl,
                padding == cvvdp::TemporalPadding::Symmetric ? "symmetric" : "replicate",
                rings.megabytes());
    const std::optional<std::vector<double>> bands =
        choose_bands(width, height, options.display_params.ppd, *options.version);
    if (!bands) {
        return std::nullopt;
    }
    pipelines.band_count = static_cast<int>(bands->size());

    // Padding: fill the fl-1 slots before frame 0, oldest first. Padding
    // frame -k (k = fl-1 down to 1) is frame 0 (replicate) or frame k
    // (symmetric; it bounces back and forth if the video is shorter).
    for (int source : cvvdp::padding_frame_sources(fl, known_frame_count, padding)) {
        if (!run_pad(pipelines, lookahead[source], rings, rings.take_slot())) {
            return std::nullopt;
        }
    }

    // The real frames: first those already decoded, then the rest of the
    // videos. Each look-ahead frame is released once used.
    std::vector<float> q_per_frame;
    for (FramePair &pair : lookahead) {
        const std::optional<float> q = run_frame(pipelines, pair, rings, rings.take_slot(), heatmap);
        if (!q) {
            return std::nullopt;
        }
        q_per_frame.push_back(*q);
        pair = FramePair();
    }
    lookahead.clear();

    if (!ended_early) {
        FramePair pair;
        while (true) {
            const PairStatus status = next_pair(*test, *ref, pair);
            if (status == PairStatus::Error) {
                return std::nullopt;
            }
            if (status == PairStatus::End) {
                break;
            }
            const std::optional<float> q =
                run_frame(pipelines, pair, rings, rings.take_slot(), heatmap);
            if (!q) {
                return std::nullopt;
            }
            q_per_frame.push_back(*q);
        }
    }
    std::printf("Frames: %zu\n", q_per_frame.size());
    return q_per_frame;
}

}  // namespace

int main(int argc, char **argv) {
    const std::optional<Options> options = parse_args(argc, argv);
    if (!options) {
        return 2;
    }
    const bool test_is_image = is_image_path(options->test_path);
    if (test_is_image != is_image_path(options->ref_path)) {
        std::fprintf(stderr, "error: --test and --ref must both be images or both be videos\n");
        return 2;
    }
    std::printf("ColorVideoVDP %s, display %s\n", options->version->version,
                options->display.c_str());
    if (!options->heatmap_path.empty()) {
        std::fprintf(stderr, "note: heatmap saving is not implemented yet; '%s' won't be "
                     "written\n", options->heatmap_path.c_str());
    }

    const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    const std::optional<std::vector<float>> q_per_frame =
        test_is_image ? run_images(*options) : run_videos(*options);
    if (!q_per_frame) {
        return 1;
    }
    const std::chrono::duration<double, std::milli> elapsed =
        std::chrono::steady_clock::now() - start;

    // TODO (with the Halide pipeline): pool the per-frame Q values into a
    // JOD score. Until then the score is NaN.
    const float jod = std::numeric_limits<float>::quiet_NaN();
    std::printf("JOD: %.6f\n", jod);
    std::printf("Time: %.3f ms\n", elapsed.count());
    return 0;
}
