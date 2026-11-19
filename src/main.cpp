// cvvdp-halide: ColorVideoVDP in Halide.
//
// Usage: cvvdp-halide -t <file>... -r <file>... [options]   (see print_usage)
//        cvvdp-halide -i      (command lines read from the input, one per line)
//
// The options follow the official run_cvvdp.py's. Each pair is two images
// (PNG/JPEG) or two videos. Prints "JOD: <score>" and "Time: <ms> ms" per
// pair (only the score with --quiet); tests/compare_jod.py reads these lines.
//
// Flow for a video pair (see the design diagram):
//   1. main reads the arguments and opens both inputs.
//   2. It computes the temporal filter length fl = 2*ceil(0.125*fps) + 1 and
//      creates a ring buffer of fl colour-transformed frames each for test and
//      reference (at the display's resolution with --full-screen-resize).
//   3. It feeds frames, one at a time, to the per-frame pipeline: first fl-1
//      padding frames (only written into the ring buffers), then the real
//      frames, each of which returns a quality value Q (and, with --heatmap,
//      a heatmap frame, written to the heatmap video).
//   4. It pools the per-frame Q values into the final JOD score.
// The Halide pipelines (src/generators/cvvdp_generator.cpp) do stages 1-10
// (up to each frame's Q, and the heatmap). Images use the image pipelines:
// the same stages with no temporal channel (3 channels), on the CPU.

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "HalideBuffer.h"
#include "bands.h"
#include "csf.h"
#include "masking.h"
// The pipelines. Colour (stages 1-3, input -> A, RG, YV), one video or image
// per call, for 8- and 16-bit samples:
#include "cvvdp_colour_rgb_u16.h"
#include "cvvdp_colour_rgb_u8.h"
#include "cvvdp_colour_yuv_u16.h"
#include "cvvdp_colour_yuv_u8.h"
// Metric (stages 4-10, A, RG, YV -> Q and the heatmap):
#include "cvvdp_frame.h"
#include "cvvdp_image.h"
#ifdef CVVDP_HEATMAP  // the heatmap pipelines (CMake option CVVDP_HEATMAP)
#include "cvvdp_frame_heatmap.h"
#include "cvvdp_image_heatmap.h"
#endif
#ifdef CVVDP_CUDA
#include "HalideRuntimeCuda.h"
#include "cuda_memory_pool.h"
#include "cvvdp_colour_rgb_cuda_u16.h"
#include "cvvdp_colour_rgb_cuda_u8.h"
#include "cvvdp_colour_yuv_cuda_u16.h"
#include "cvvdp_colour_yuv_cuda_u8.h"
#include "cvvdp_frame_cuda.h"
#ifdef CVVDP_HEATMAP
#include "cvvdp_frame_heatmap_cuda.h"
#endif
#endif
#ifdef CVVDP_METAL
#include "HalideRuntimeMetal.h"
#include "cvvdp_colour_rgb_metal_u16.h"
#include "cvvdp_colour_rgb_metal_u8.h"
#include "cvvdp_colour_yuv_metal_u16.h"
#include "cvvdp_colour_yuv_metal_u8.h"
#include "cvvdp_frame_metal.h"
#ifdef CVVDP_HEATMAP
#include "cvvdp_frame_heatmap_metal.h"
#endif
#endif
#ifdef CVVDP_VULKAN
#include "HalideRuntimeVulkan.h"
#include "cvvdp_colour_rgb_vulkan_u16.h"
#include "cvvdp_colour_rgb_vulkan_u8.h"
#include "cvvdp_colour_yuv_vulkan_u16.h"
#include "cvvdp_colour_yuv_vulkan_u8.h"
#include "cvvdp_frame_vulkan.h"
#ifdef CVVDP_HEATMAP
#include "cvvdp_frame_heatmap_vulkan.h"
#endif
#endif
#include "cvvdp_params.h"
#include "cvvdp_versions.h"
#include "display_model.h"
#include "halide_image_io.h"
#include "image_sequence.h"
#include "temporal.h"
#include "video_reader.h"
#include "video_writer.h"
#include "wildcards.h"

namespace {

// ---- Arguments ---------------------------------------------------------------

// --quiet: print nothing but each pair's JOD (and errors and warnings, which
// go to stderr). info() prints only when it's false.
bool g_quiet = false;
// --verbose: also print the details (the inputs, the temporal filter, the
// bands, ...). detail() prints only when it's true (and g_quiet is false).
bool g_verbose = false;

void info(const char *format, ...) {
    if (g_quiet) {
        return;
    }
    va_list args;
    va_start(args, format);
    std::vfprintf(stdout, format, args);
    va_end(args);
}

void detail(const char *format, ...) {
    if (g_quiet || !g_verbose) {
        return;
    }
    va_list args;
    va_start(args, format);
    std::vfprintf(stdout, format, args);
    va_end(args);
}

// --metric: the official ColorVideoVDP releases this computes, by their
// release number, and the model version each one implements (its
// VersionParams, from data/cvvdp_versions.json). 0.5.7, the release on PyPI,
// is model 0.5.6. The first is the default.
struct Metric {
    const char *name;   // as --metric takes it
    const char *model;  // VersionParams::version
};
constexpr Metric kMetrics[] = {{"0.5.7", "0.5.6"}, {"0.6.0", "0.6.0"}};

// The model's parameters (model version, e.g. "0.5.6"), or nullptr.
const cvvdp::VersionParams *find_version(const std::string &model) {
    for (const cvvdp::VersionParams &v : cvvdp::kVersions) {
        if (model == v.version) {
            return &v;
        }
    }
    return nullptr;
}

// The parameters of --metric `name` (e.g. "0.5.7"), or nullptr.
const cvvdp::VersionParams *find_metric(const std::string &name) {
    for (const Metric &metric : kMetrics) {
        if (name == metric.name) {
            return find_version(metric.model);
        }
    }
    return nullptr;
}

struct Options {
    // -t/--test, -r/--ref: one or more files each (names with a * are
    // expanded: see wildcards.h). As the official, the two lists are the same
    // length (pair k is test k with reference k), or one of them is a single
    // file, which is then compared with every file of the other.
    std::vector<std::string> test_paths;
    std::vector<std::string> ref_paths;
    // The pair being compared (set for each pair before running it).
    std::string test_path;
    std::string ref_path;
    // --metric's model (default: the first of kMetrics, 0.5.7 = model 0.5.6).
    const cvvdp::VersionParams *version = find_metric(kMetrics[0].name);
    std::string display = "standard_4k";
    cvvdp::DisplayParams display_params{};  // looked up from `display`
    bool list_displays = false;             // -d ?
    // --heatmap: none (nullopt) or the look; written as
    // <output_dir>/<test file name>_heatmap.png (images) or .mp4 (videos).
    std::optional<cvvdp::HeatmapType> heatmap;
    // --distogram: write each frame's per-band, per-channel Q (the data the
    // official's distogram is drawn from) to <output_dir>/<test>_distogram.json.
    bool distogram = false;
    std::string output_dir = ".";
    std::string result_path;   // --result: a CSV of the pairs' JODs; empty: none
    std::string frame_q_path;  // empty: don't save the per-frame Q values
    std::string device = "auto";  // auto, cpu, cuda, metal or vulkan (videos; images use the CPU)
    int cuda_index = 0;           // --device cuda:N: which CUDA GPU (cuda alone, auto: 0)
    bool list_devices = false;    // --device ?
    bool verbose = false;         // print a breakdown of where the time goes
    bool interactive = false;     // -i: read further command lines from the input
    // Overrides (unset: the display's, video's or version's own value).
    std::optional<double> pix_per_deg;                    // --pix-per-deg
    std::optional<cvvdp::TemporalPadding> temp_padding;   // --temp-padding
    std::optional<double> fps;                            // --fps (videos)
    // --frames first:step:last: which frames of image sequences to compare
    // (as the official, videos and single images ignore it). Unset: all.
    std::optional<FrameRange> frames;
    // --temp-resample: compare videos with different frame rates at a common
    // rate, at most this (unset: the rates must match).
    std::optional<double> temp_resample_max_fps;
    // --full-screen-resize: scale videos to the display's resolution with
    // this filter (unset: no scaling).
    std::optional<cvvdp::ResizeMode> resize;
};

// The official --temp-resample's default upper limit for the common rate.
constexpr double kTempResampleMaxFps = 166.0;

void print_usage() {
    std::fprintf(stderr,
                 "Usage: cvvdp-halide -t <file>... -r <file>... [options]\n"
                 "       cvvdp-halide -i      (read command lines from the input)\n"
                 "\n"
                 "Compares test images or videos against references with ColorVideoVDP.\n"
                 "Each pair is two images (.png, .jpg), or two videos: video files\n"
                 "(Y'CbCr or RGB) or image sequences, in any mix. An image sequence is\n"
                 "a file name with a frame number, e.g. frames/test_%%04d.png (frames\n"
                 "0, 1, 2, ... until one is missing, or those --frames picks), and\n"
                 "needs --fps. A one-frame\n"
                 "video is scored as an image, as the official does.\n"
                 "\n"
                 "Options:\n"
                 "  -t, --test FILE...   test images/videos\n"
                 "  -r, --ref FILE...    references: as many as tests (pair k is test k\n"
                 "                   with reference k), or one for all tests, or several\n"
                 "                   for one test. A name with a * is a wildcard pattern\n"
                 "                   (* ? [...], e.g. \"videos/*.mp4\"): its files, in A-Z\n"
                 "                   order\n"
                 "  --metric M       the official ColorVideoVDP release to compute:\n"
                 "                  ");
    for (const Metric &metric : kMetrics) {
        std::fprintf(stderr, " %s (model %s)", metric.name, metric.model);
    }
    std::fprintf(stderr, " (default %s)\n", kMetrics[0].name);
    std::fprintf(stderr,
                 "  -d, --display NAME  display model from data/display_models.json\n"
                 "                   (default standard_4k); '?' lists them\n"
                 "  --pix-per-deg PPD  use this many pixels per degree instead of the\n"
                 "                   display's\n"
                 "  --heatmap TYPE   also save a per-pixel difference heatmap: none, raw,\n"
                 "                   threshold (0-1 JOD) or supra-threshold (0-3 JOD)\n"
                 "                   (default none), as <test name>_heatmap.png (images)\n"
                 "                   or .mp4 (videos)\n"
                 "  -g, --distogram  also save each frame's Q per band and channel, the\n"
                 "                   data of the official's distogram, as\n"
                 "                   <test name>_distogram.json (draw it with\n"
                 "                   scripts/plot_distogram.py)\n"
                 "  -o, --output-dir DIR  where to save heatmaps and distograms (default:\n"
                 "                   the current folder; created if missing)\n"
                 "  --result FILE    write the JODs to a CSV file\n"
                 "  -q, --quiet      print only each pair's JOD\n"
                 "  --frame-q FILE   also save each frame's Q (before pooling over\n"
                 "                   frames) to FILE, one per line\n"
                 "  --device D       where to run videos: auto (a GPU if there is one:\n"
                 "                   CUDA, then Metal, then Vulkan; else the CPU), cpu, cuda\n"
                 "                   (= cuda:0), cuda:N (CUDA GPU N, numbered from 0 as\n"
                 "                   nvidia-smi does), metal (the Mac's GPU) or vulkan\n"
                 "                   (the first GPU) (default auto); '?'\n"
                 "                   lists them. Images always run on the CPU\n"
                 "  -v, --verbose    also print details (the inputs, temporal filter and\n"
                 "                   bands) and, for videos, where the time goes: set-up,\n"
                 "                   padding, and per frame decoding, pipeline call and\n"
                 "                   GPU wait\n"
                 "  -i, --interactive  read command lines (these options) from the input,\n"
                 "                   one per line, until it ends: saves start-up time\n"
                 "Videos only:\n"
                 "  --temp-padding P  how frames before the first are filled for the\n"
                 "                   temporal filters: replicate or symmetric (default:\n"
                 "                   the version's)\n"
                 "  --fps FPS        use this frame rate instead of the videos'\n"
                 "  --frames RANGE   image sequences only: the frames to compare, as\n"
                 "                   first:step:last, first:last or first: (e.g. 0:2:20 =\n"
                 "                   frames 0, 2, 4 ... 20; a single number N = N:). Each\n"
                 "                   part can be left out (first 0, step 1, last 10000)\n"
                 "  --temp-resample [MAX]  compare videos with different frame rates, at a\n"
                 "                   common rate of at most MAX fps (default 166), by\n"
                 "                   repeating frames\n"
                 "  -f, --full-screen-resize F  scale both videos to the display's\n"
                 "                   resolution with filter F: bilinear, bicubic, nearest\n"
                 "                   or area\n");
}

// Splits a line into arguments as a shell would (the official uses Python's
// shlex.split): spaces separate arguments; "..." or '...' group a part with
// spaces; \ escapes the next character outside single quotes.
std::vector<std::string> split_command_line(const std::string &line) {
    std::vector<std::string> args;
    std::string current;
    bool in_argument = false;
    char quote = 0;  // the open quote character, or 0
    for (size_t i = 0; i < line.size(); i++) {
        const char ch = line[i];
        if (quote != 0) {
            if (ch == quote) {
                quote = 0;
            } else if (ch == '\\' && quote == '"' && i + 1 < line.size()) {
                current += line[++i];
            } else {
                current += ch;
            }
        } else if (ch == '"' || ch == '\'') {
            quote = ch;
            in_argument = true;
        } else if (ch == '\\' && i + 1 < line.size()) {
            current += line[++i];
            in_argument = true;
        } else if (std::isspace(static_cast<unsigned char>(ch))) {
            if (in_argument) {
                args.push_back(current);
                current.clear();
                in_argument = false;
            }
        } else {
            current += ch;
            in_argument = true;
        }
    }
    if (in_argument) {
        args.push_back(current);
    }
    return args;
}

// True if `text` is a whole number like 166 or 59.94.
bool parse_number(const std::string &text, double &value) {
    if (text.empty()) {
        return false;
    }
    char *end = nullptr;
    value = std::strtod(text.c_str(), &end);
    return end != nullptr && *end == '\0';
}

// --frames, as the official reads it: "first:step:last", "first:last" or
// "first" (each part a whole number, or empty for its default: first 0,
// step 1, last 10000; last is included). So "5" and "5:" both mean frame 5 to
// the last. Returns nullopt if a part isn't a whole number, there are more
// than three parts, or the step is 0. (The official silently uses the
// default for a part that isn't a number, and fails on a step of 0.)
std::optional<FrameRange> parse_frame_range(const std::string &text) {
    std::vector<std::string> parts(1);
    for (char ch : text) {
        if (ch == ':') {
            parts.emplace_back();
        } else {
            parts.back() += ch;
        }
    }
    if (parts.size() > 3) {
        return std::nullopt;
    }
    // The defaults: [first, step, last] or [first, last].
    std::vector<int> values = parts.size() == 3 ? std::vector<int>{0, 1, 10000}
                                                : std::vector<int>{0, 10000};
    for (size_t k = 0; k < parts.size(); k++) {
        const std::string &part = parts[k];
        if (part.empty()) {
            continue;
        }
        // Digits only (as Python's isnumeric(): no sign), at most 9 so it fits an int.
        if (part.size() > 9 || !std::all_of(part.begin(), part.end(), [](char c) {
                return std::isdigit(static_cast<unsigned char>(c)) != 0;
            })) {
            return std::nullopt;
        }
        values[k] = std::stoi(part);
    }
    FrameRange range;
    range.first = values[0];
    range.step = parts.size() == 3 ? values[1] : 1;
    range.last = values.back();
    if (range.step < 1) {
        return std::nullopt;
    }
    return range;
}

// Returns nullopt (after printing why) if the arguments are invalid. args:
// the arguments without the program name.
std::optional<Options> parse_args(const std::vector<std::string> &args) {
    Options options;
    g_quiet = false;  // (each interactive line sets its own)
    g_verbose = false;
    bool frames_single_number = false;  // --frames N (no colon): see the note below
    const int count = static_cast<int>(args.size());
    for (int i = 0; i < count; i++) {
        const std::string &arg = args[i];
        // Options without a value.
        if (arg == "--help" || arg == "-h") {
            print_usage();
            return std::nullopt;
        }
        if (arg == "--verbose" || arg == "-v") {
            options.verbose = true;
            g_verbose = true;
            continue;
        }
        if (arg == "-q" || arg == "--quiet") {
            g_quiet = true;
            continue;
        }
        if (arg == "-i" || arg == "--interactive") {
            options.interactive = true;
            continue;
        }
        if (arg == "-g" || arg == "--distogram") {
            options.distogram = true;
            // The official takes an optional number here (the plot's largest
            // JOD); we only write the data, so a number is skipped.
            double unused = 0.0;
            if (i + 1 < count && parse_number(args[i + 1], unused)) {
                i++;
            }
            continue;
        }
        if (arg == "--temp-resample") {
            // An optional number: the most frames per second to resample to.
            double max_fps = kTempResampleMaxFps;
            if (i + 1 < count && parse_number(args[i + 1], max_fps)) {
                i++;
                if (max_fps <= 0.0) {
                    max_fps = kTempResampleMaxFps;  // the official: 0 means the default
                }
            }
            options.temp_resample_max_fps = max_fps;
            continue;
        }
        // Options with one or more files.
        if (arg == "-t" || arg == "--test" || arg == "-r" || arg == "--ref") {
            std::vector<std::string> &paths =
                (arg == "-t" || arg == "--test") ? options.test_paths : options.ref_paths;
            // Every following argument up to the next option.
            while (i + 1 < count && !(args[i + 1].size() > 1 && args[i + 1][0] == '-')) {
                paths.push_back(args[++i]);
            }
            if (paths.empty()) {
                std::fprintf(stderr, "error: %s needs at least one file\n\n", arg.c_str());
                print_usage();
                return std::nullopt;
            }
            continue;
        }
        // Every other option takes one value.
        if (i + 1 >= count) {
            std::fprintf(stderr, "error: %s needs a value\n\n", arg.c_str());
            print_usage();
            return std::nullopt;
        }
        const std::string value = args[++i];
        double number = 0.0;
        if (arg == "--pix-per-deg" || arg == "--fps") {
            if (!parse_number(value, number) || number <= 0.0) {
                std::fprintf(stderr, "error: %s needs a positive number, not '%s'\n\n", arg.c_str(),
                             value.c_str());
                print_usage();
                return std::nullopt;
            }
        }
        if (arg == "--metric") {
            options.version = find_metric(value);
            if (options.version == nullptr) {
                std::fprintf(stderr, "error: unknown metric '%s'\n\n", value.c_str());
                print_usage();
                return std::nullopt;
            }
        } else if (arg == "-d" || arg == "--display") {
            options.display = value;
            options.list_displays = value == "?";
        } else if (arg == "--pix-per-deg") {
            options.pix_per_deg = number;
        } else if (arg == "--fps") {
            options.fps = number;
        } else if (arg == "--frames") {
            options.frames = parse_frame_range(value);
            if (!options.frames) {
                std::fprintf(stderr, "error: --frames needs first:step:last, first:last or "
                             "first: with whole numbers (0 or more; a part can be left out), "
                             "and a step of 1 or more, not '%s'\n\n", value.c_str());
                print_usage();
                return std::nullopt;
            }
            frames_single_number = value.find(':') == std::string::npos;
        } else if (arg == "--result") {
            options.result_path = value;
        } else if (arg == "--temp-padding") {
            if (value == "replicate") {
                options.temp_padding = cvvdp::TemporalPadding::Replicate;
            } else if (value == "symmetric") {
                options.temp_padding = cvvdp::TemporalPadding::Symmetric;
            } else {
                std::fprintf(stderr, "error: unknown temporal padding '%s' (replicate or "
                             "symmetric)\n\n", value.c_str());
                print_usage();
                return std::nullopt;
            }
        } else if (arg == "-f" || arg == "--full-screen-resize") {
            if (value == "nearest") {
                options.resize = cvvdp::ResizeMode::Nearest;
            } else if (value == "bilinear") {
                options.resize = cvvdp::ResizeMode::Bilinear;
            } else if (value == "bicubic") {
                options.resize = cvvdp::ResizeMode::Bicubic;
            } else if (value == "area") {
                options.resize = cvvdp::ResizeMode::Area;
            } else {
                std::fprintf(stderr, "error: unknown resize filter '%s' (bilinear, bicubic, "
                             "nearest or area)\n\n", value.c_str());
                print_usage();
                return std::nullopt;
            }
        } else if (arg == "--heatmap") {
            if (value == "none") {
                options.heatmap = std::nullopt;
            } else if (value == "raw") {
                options.heatmap = cvvdp::HeatmapType::Raw;
            } else if (value == "threshold") {
                options.heatmap = cvvdp::HeatmapType::Threshold;
            } else if (value == "supra-threshold") {
                options.heatmap = cvvdp::HeatmapType::SupraThreshold;
            } else {
                std::fprintf(stderr, "error: unknown heatmap type '%s' (none, raw, threshold or "
                             "supra-threshold)\n\n", value.c_str());
                print_usage();
                return std::nullopt;
            }
#ifndef CVVDP_HEATMAP
            // Built without the heatmap pipelines (CVVDP_HEATMAP off).
            if (options.heatmap) {
                std::fprintf(stderr, "error: this build has no heatmaps (configure with "
                             "-DCVVDP_HEATMAP=ON)\n");
                return std::nullopt;
            }
#endif
        } else if (arg == "-o" || arg == "--output-dir") {
            options.output_dir = value;
        } else if (arg == "--frame-q") {
            options.frame_q_path = value;
        } else if (arg == "--device") {
            // cuda:N picks a CUDA GPU by number (from 0, as nvidia-smi
            // numbers them); plain cuda is cuda:0.
            const std::string number = value.rfind("cuda:", 0) == 0 ? value.substr(5) : "";
            if (value == "?") {
                options.list_devices = true;
            } else if (!number.empty() && number.size() <= 3 &&
                       std::all_of(number.begin(), number.end(), [](char c) {
                           return std::isdigit(static_cast<unsigned char>(c)) != 0;
                       })) {
                options.device = "cuda";
                options.cuda_index = std::stoi(number);
            } else if (value.rfind("vulkan:", 0) == 0) {
                // Halide's Vulkan runtime always uses the first suitable GPU.
                std::fprintf(stderr, "error: Vulkan can't choose a GPU by number (it uses the "
                             "first one); use --device vulkan\n");
                return std::nullopt;
            } else if (value == "auto" || value == "cpu" || value == "cuda" || value == "metal" ||
                       value == "vulkan") {
                options.device = value;
                options.cuda_index = 0;
            } else {
                std::fprintf(stderr, "error: unknown device '%s' (auto, cpu, cuda, cuda:N, "
                             "metal or vulkan; '?' lists them)\n\n", value.c_str());
                print_usage();
                return std::nullopt;
            }
        } else {
            std::fprintf(stderr, "error: unknown option '%s'\n\n", arg.c_str());
            print_usage();
            return std::nullopt;
        }
    }
    // After the loop, so a -q anywhere on the line hides it. (Not for 0,
    // which is every frame either way.)
    if (frames_single_number && options.frames->first > 0) {
        info("note: --frames %d means frame %d to the last, not the first %d frames (use 0:%d "
             "for those)\n", options.frames->first, options.frames->first, options.frames->first,
             options.frames->first - 1);
    }
    // -d ?, --device ? and -i need nothing else (run_command and main handle them).
    if (options.list_displays || options.list_devices || options.interactive) {
        return options;
    }
    if (options.test_paths.empty() || options.ref_paths.empty()) {
        std::fprintf(stderr, "error: --test and --ref are both required\n\n");
        print_usage();
        return std::nullopt;
    }
    // Wildcards, then the official's checks on the lists (and its messages).
    options.test_paths = expand_wildcards(options.test_paths);
    options.ref_paths = expand_wildcards(options.ref_paths);
    if (options.test_paths.empty()) {
        std::fprintf(stderr, "error: No test images/videos found.\n");
        return std::nullopt;
    }
    if (options.ref_paths.empty()) {
        std::fprintf(stderr, "error: No reference images/videos found.\n");
        return std::nullopt;
    }
    const size_t test_count = options.test_paths.size();
    const size_t ref_count = options.ref_paths.size();
    if (test_count != ref_count && test_count != 1 && ref_count != 1) {
        std::fprintf(stderr, "error: Pass the same number of reference and test sources, or a "
                     "single reference (to be used with all test sources), or a single test (to "
                     "be used with all reference sources).\n");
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
    if (options.pix_per_deg) {
        options.display_params.ppd = *options.pix_per_deg;
    }
    return options;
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
    detail("Spatial bands: %zu at %.4g pixels/degree; peaks (cycles/degree):",
                frequencies.size(), ppd);
    for (double frequency : frequencies) {
        detail(" %.4g", frequency);
    }
    detail("\n");
    return frequencies;
}

// Prints where the pair runs and the metric's set-up, in the official's
// format (with its black level and reflected light added up as Lblack), e.g.
//   Device: cuda:0
//   ColorVideoVDP v0.6.0, 75.4 [pix/deg], Lpeak=200, Lblack=0.5979 [cd/m^2], (standard_4k)
void print_header(const Options &options, const std::string &device) {
    const cvvdp::DisplayParams &display = options.display_params;
    info("Device: %s\n", device.c_str());
    info("ColorVideoVDP v%s, %.4g [pix/deg], Lpeak=%.5g, Lblack=%.4g [cd/m^2], (%s)\n",
         options.version->version, display.ppd, display.y_peak,
         display.y_black + display.y_refl, options.display.c_str());
}

// ---- Heatmap ---------------------------------------------------------------------

// The grey level of the "raw" heatmap per unit of the pipeline's JOD loss / 10.
// 0.1 is the official's (its writer divides the map by 10 again), so 1 JOD of
// loss is grey 0.01, nearly black; 1.0 would show 1 JOD as grey 0.1. (Only
// used by the heatmap pipelines, so only in builds that have them.)
#ifdef CVVDP_HEATMAP
constexpr float kRawScale = 0.1f;
#endif

// Where a heatmap or distogram goes, as the official names them:
// <output_dir>/<test file name without extension><suffix>, e.g. suffix
// "_heatmap.png". Creates output_dir if it doesn't exist. Returns nullopt
// (after printing why) if it can't.
std::optional<std::string> output_path(const Options &options, const std::string &suffix) {
    const std::filesystem::path dir(options.output_dir);
    std::error_code error;
    std::filesystem::create_directories(dir, error);
    if (error) {
        std::fprintf(stderr, "error: could not create '%s': %s\n", options.output_dir.c_str(),
                     error.message().c_str());
        return std::nullopt;
    }
    const std::string stem = std::filesystem::path(options.test_path).stem().string();
    return (dir / (stem + suffix)).string();
}

// ---- What comparing one pair gives -------------------------------------------------

// band_q[channel][band]: one frame's Q per channel and band (the official
// Q_per_ch for the frame), the bands in use only.
using BandQ = std::vector<std::vector<float>>;

struct PairResult {
    std::vector<float> q_per_frame;
    std::vector<BandQ> band_q;             // per frame; empty without --distogram
    std::vector<double> band_frequencies;  // the bands' peaks, cycles/degree; baseband last
    double fps = 0.0;                      // the rate compared at; 0 for images
    int channels = 0;                      // 4 for video, 3 for images
    // Scored as an image (an image pair, or a one-frame video, as the
    // official): the JOD uses image_int.
    bool image = false;
};

// A pipeline's band_q output, (channel, band), on the CPU, as a BandQ with
// the first band_count bands.
BandQ read_band_q(const Halide::Runtime::Buffer<float, 2> &buffer, int channels, int band_count) {
    BandQ band_q(channels, std::vector<float>(band_count));
    for (int c = 0; c < channels; c++) {
        for (int b = 0; b < band_count; b++) {
            band_q[c][b] = buffer(c, b);
        }
    }
    return band_q;
}

// ---- Colour pipelines (stages 1-3) -------------------------------------------------

// Which colour pipeline one video's (or image's) frames go through, and how
// to read them. Each video has its own, so test and reference can differ
// (Y'CbCr or R'G'B', 8- or 16-bit).
struct ColourPipeline {
    bool rgb = false;  // R'G'B' frames (rgb_pipeline), else Y'CbCr (yuv_pipeline)
    decltype(&cvvdp_colour_yuv_u8) yuv_pipeline = nullptr;
    decltype(&cvvdp_colour_rgb_u8) rgb_pipeline = nullptr;
    // Y'CbCr only: how to read the planes.
    int bit_depth = 8;
    bool chroma_subsampling_x = false;  // U/V are half width (4:2:0, 4:2:2)
    bool chroma_subsampling_y = false;  // U/V are half height (4:2:0)
    bool bt2020 = false;
};

// The colour pipeline for frames that are R'G'B' (rgb) or Y'CbCr, with
// samples of bit_depth bits; on the CPU (gpu nullptr) or the GPU. They all
// output float16 (cvvdp::kRingType): ring slots, or image buffers.
ColourPipeline colour_pipeline(bool rgb, int bit_depth, const halide_device_interface_t *gpu) {
    const bool is_16_bit = bit_depth > 8;
    ColourPipeline c;
    c.rgb = rgb;
    c.bit_depth = bit_depth;
    if (rgb) {
        c.rgb_pipeline = is_16_bit ? cvvdp_colour_rgb_u16 : cvvdp_colour_rgb_u8;
    } else {
        c.yuv_pipeline = is_16_bit ? cvvdp_colour_yuv_u16 : cvvdp_colour_yuv_u8;
    }
#ifdef CVVDP_CUDA
    if (gpu == halide_cuda_device_interface()) {
        if (rgb) {
            c.rgb_pipeline = is_16_bit ? cvvdp_colour_rgb_cuda_u16 : cvvdp_colour_rgb_cuda_u8;
        } else {
            c.yuv_pipeline = is_16_bit ? cvvdp_colour_yuv_cuda_u16 : cvvdp_colour_yuv_cuda_u8;
        }
    }
#endif
#ifdef CVVDP_METAL
    if (gpu == halide_metal_device_interface()) {
        if (rgb) {
            c.rgb_pipeline = is_16_bit ? cvvdp_colour_rgb_metal_u16 : cvvdp_colour_rgb_metal_u8;
        } else {
            c.yuv_pipeline = is_16_bit ? cvvdp_colour_yuv_metal_u16 : cvvdp_colour_yuv_metal_u8;
        }
    }
#endif
#ifdef CVVDP_VULKAN
    if (gpu == halide_vulkan_device_interface()) {
        if (rgb) {
            c.rgb_pipeline = is_16_bit ? cvvdp_colour_rgb_vulkan_u16 : cvvdp_colour_rgb_vulkan_u8;
        } else {
            c.yuv_pipeline = is_16_bit ? cvvdp_colour_yuv_vulkan_u16 : cvvdp_colour_yuv_vulkan_u8;
        }
    }
#endif
    (void)gpu;  // unused in a CPU-only build
    return c;
}

// The colour pipeline for a video's (or image sequence's) frames.
ColourPipeline colour_pipeline(const FrameSource &source, const halide_device_interface_t *gpu) {
    ColourPipeline c = colour_pipeline(source.is_rgb(), source.bit_depth(), gpu);
    c.chroma_subsampling_x = source.chroma_subsampling() != ChromaSubsampling::Yuv444;
    c.chroma_subsampling_y = source.chroma_subsampling() == ChromaSubsampling::Yuv420;
    c.bt2020 = source.color_matrix() == ColorMatrix::Bt2020;
    return c;
}

// Stages 1-3 for one frame: its A, RG, YV into `out`, (x, y, channel) with 3
// channels, at out's size (with resize_mode, a cvvdp::ResizeMode value, the
// frame is scaled to it; with None it must be the frame's size). `out` is a
// ring slot (videos) or an image buffer, both float16 (cvvdp::kRingType). Returns
// false (after printing why) on error. (rgb2dkl isn't const: the pipelines
// take halide_buffer_t *.)
bool run_colour_pipeline(const ColourPipeline &c, VideoFrame &frame, int resize_mode,
                         const cvvdp::DisplayParams &dm, Halide::Runtime::Buffer<float, 2> &rgb2dkl,
                         halide_buffer_t *out) {
    const int eotf = static_cast<int>(dm.eotf);
    int err = 0;
    if (c.rgb) {
        err = c.rgb_pipeline(frame.rgb, resize_mode, eotf, dm.y_peak, dm.y_black, dm.y_refl,
                             dm.gamma, rgb2dkl, out);
    } else {
        err = c.yuv_pipeline(frame.y, frame.u, frame.v, c.bit_depth, c.chroma_subsampling_x,
                             c.chroma_subsampling_y, c.bt2020, resize_mode, eotf, dm.y_peak,
                             dm.y_black, dm.y_refl, dm.gamma, rgb2dkl, out);
    }
    if (err != 0) {
        std::fprintf(stderr, "error: the colour pipeline failed (%d)\n", err);
        return false;
    }
    return true;
}

// ---- Images ----------------------------------------------------------------------

// Stages 4-9 (and 10, the heatmap) for an image pair, from their A, RG, YV
// (x, y, channel; 3 channels, the same size, float16): the image Q (one "frame") and,
// with --distogram, its band Q; or nullopt on error. Also used for one-frame
// videos, which the official scores as images.
std::optional<PairResult> score_images(const Options &options,
                                       Halide::Runtime::Buffer<void, 3> &test_dkl,
                                       Halide::Runtime::Buffer<void, 3> &ref_dkl) {
    const int width = test_dkl.width();
    const int height = test_dkl.height();
    const std::optional<std::vector<double>> bands =
        choose_bands(width, height, options.display_params.ppd, *options.version);
    if (!bands) {
        return std::nullopt;
    }

    // The model inputs, as for videos (see run_videos); images have no
    // transient channel, so no temporal filters or ch_trans_w.
    const cvvdp::VersionParams &version = *options.version;
    Halide::Runtime::Buffer<float, 3> csf_curves =
        cvvdp::csf_curves(*bands, version.sensitivity_correction);
    cvvdp::MaskingParams masking = cvvdp::masking_params(version);
    Halide::Runtime::Buffer<float, 1> baseband_weight(4);
    for (int c = 0; c < 4; c++) {
        baseband_weight(c) = version.baseband_weight[c];
    }
    Halide::Runtime::Buffer<float, 0> q = Halide::Runtime::Buffer<float, 0>::make_scalar();
    const int channels = 3;
    const int band_count = static_cast<int>(bands->size());
    Halide::Runtime::Buffer<float, 2> band_q(channels, cvvdp::kMaxBands);

    PairResult result;
    result.image = true;
    result.band_frequencies = *bands;
    result.channels = channels;
    if (!options.heatmap) {
        const int err = cvvdp_image(test_dkl, ref_dkl, band_count, csf_curves,
                                    version.lum_adapt_reference, version.csf_extrapolate,
                                    masking.mask_p, masking.mask_q, masking.xcm_pow,
                                    masking.d_max_pow, baseband_weight, q, band_q);
        if (err != 0) {
            std::fprintf(stderr, "error: the image pipeline failed (%d)\n", err);
            return std::nullopt;
        }
        result.q_per_frame.push_back(q());
        if (options.distogram) {
            result.band_q.push_back(read_band_q(band_q, channels, band_count));
        }
        return result;
    }

#ifndef CVVDP_HEATMAP
    // No heatmap pipelines in this build: parse_args refuses --heatmap, so
    // this isn't reached.
    return std::nullopt;
#else
    // With a heatmap: the heatmap pipeline (the same Q, plus the heatmap),
    // then the heatmap saved as a PNG (as the official does for an image or a
    // one-frame video). The heatmap is RGB interleaved, as the pipeline
    // writes it.
    const std::optional<std::string> path = output_path(options, "_heatmap.png");
    if (!path) {
        return std::nullopt;
    }
    Halide::Runtime::Buffer<uint8_t, 3> heatmap =
        Halide::Runtime::Buffer<uint8_t, 3>::make_interleaved(width, height, 3);
    const int err = cvvdp_image_heatmap(test_dkl, ref_dkl, band_count, csf_curves,
                                        version.lum_adapt_reference, version.csf_extrapolate,
                                        masking.mask_p, masking.mask_q, masking.xcm_pow,
                                        masking.d_max_pow, baseband_weight, version.image_int,
                                        version.jod_a, version.jod_exp,
                                        static_cast<int>(*options.heatmap), kRawScale, q, band_q,
                                        heatmap);
    if (err != 0) {
        std::fprintf(stderr, "error: the image heatmap pipeline failed (%d)\n", err);
        return std::nullopt;
    }
    // (save takes the image first, unlike load.)
    if (!Halide::Tools::save(heatmap, *path)) {
        std::fprintf(stderr, "error: could not save the heatmap to '%s'\n", path->c_str());
        return std::nullopt;
    }
    info("Heatmap: %s\n", path->c_str());
    result.q_per_frame.push_back(q());
    if (options.distogram) {
        result.band_q.push_back(read_band_q(band_q, channels, band_count));
    }
    return result;
#endif
}

// A single image pair: loads both, runs the RGB colour pipeline on each (on
// the CPU, like the image metric pipelines), then score_images. nullopt on
// error.
std::optional<PairResult> run_images(const Options &options) {
    print_header(options, "cpu");  // images always run on the CPU
    if (options.resize) {
        std::fprintf(stderr, "error: --full-screen-resize is only for videos (the official "
                     "doesn't support it for images either)\n");
        return std::nullopt;
    }
    if (options.frames) {
        std::fprintf(stderr, "warning: --frames only works with image sequences\n");
    }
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
    const int test_bits = test->type() == halide_type_of<uint16_t>() ? 16 : 8;
    const int ref_bits = ref->type() == halide_type_of<uint16_t>() ? 16 : 8;
    if (test_bits == ref_bits) {
        detail("Images: %dx%d, %d-bit\n", test->width(), test->height(), test_bits);
    } else {
        detail("Images: %dx%d, test %d-bit, reference %d-bit\n", test->width(), test->height(),
             test_bits, ref_bits);
    }

    // ---- Stages 1-3: each image -> A, RG, YV (the RGB colour pipeline, for
    //      each image's bit depth). Images are never resized (the official
    //      doesn't either). ----
    Halide::Runtime::Buffer<float, 2> rgb2dkl = cvvdp::rgb2dkl_buffer(options.display_params);
    const int no_resize = static_cast<int>(cvvdp::ResizeMode::None);
    Halide::Runtime::Buffer<void, 3> test_dkl(cvvdp::kRingType, test->width(), test->height(), 3);
    Halide::Runtime::Buffer<void, 3> ref_dkl(cvvdp::kRingType, ref->width(), ref->height(), 3);
    VideoFrame test_frame;
    test_frame.is_rgb = true;
    test_frame.rgb = interleaved_copy(*test);
    VideoFrame ref_frame;
    ref_frame.is_rgb = true;
    ref_frame.rgb = interleaved_copy(*ref);
    if (!run_colour_pipeline(colour_pipeline(true, test_bits, nullptr), test_frame, no_resize,
                             options.display_params, rgb2dkl, test_dkl) ||
        !run_colour_pipeline(colour_pipeline(true, ref_bits, nullptr), ref_frame, no_resize,
                             options.display_params, rgb2dkl, ref_dkl)) {
        return std::nullopt;
    }

    // ---- Stages 4-10: the image metric pipeline. ----
    return score_images(options, test_dkl, ref_dkl);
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

// Checks that test and reference can be compared frame by frame. Different
// frame rates are only allowed with --temp-resample (`resample`).
bool videos_match(const FrameSource &test, const FrameSource &ref, bool resample) {
    if (test.width() != ref.width() || test.height() != ref.height()) {
        std::fprintf(stderr, "error: test is %dx%d but reference is %dx%d\n", test.width(),
                     test.height(), ref.width(), ref.height());
        return false;
    }
    // Like the official (without --temp-resample), which compares the rates
    // exactly.
    if (!resample && test.frames_per_second() != ref.frames_per_second()) {
        std::fprintf(stderr, "error: test is %g fps but reference is %g fps (--temp-resample "
                     "compares them at a common rate)\n",
                     test.frames_per_second(), ref.frames_per_second());
        return false;
    }
    return true;
}

// --temp-resample's common frame rate, as the official
// (video_source_temp_resample_file): for whole-number rates, the smallest rate
// both divide (test * ref / gcd), but at most max_fps; otherwise max_fps.
// Returns nullopt (after printing why) if a video is faster than max_fps.
std::optional<double> resample_rate(double test_fps, double ref_fps, double max_fps) {
    if (test_fps > max_fps || ref_fps > max_fps) {
        std::fprintf(stderr, "error: --temp-resample's limit (%g fps) is below the test (%g fps) "
                     "or reference (%g fps) rate; pass a larger one, e.g. --temp-resample %g\n",
                     max_fps, test_fps, ref_fps, std::max(test_fps, ref_fps));
        return std::nullopt;
    }
    if (test_fps == std::floor(test_fps) && ref_fps == std::floor(ref_fps)) {
        const long long a = static_cast<long long>(test_fps);
        const long long b = static_cast<long long>(ref_fps);
        const double common = static_cast<double>(a) * static_cast<double>(b) /
                              static_cast<double>(std::gcd(a, b));
        return std::min(common, max_fps);
    }
    return max_fps;
}

// A decoded test frame and the reference frame at the same position.
struct FramePair {
    VideoFrame test;
    VideoFrame ref;
};

enum class PairStatus { Frame, End, Error };

// The frame pairs to compare, in order:
//   - normally, frame k of each video;
//   - with --temp-resample, at a common rate R: output frame i uses, from a
//     video at f fps, its frame floor((i + 0.5) * f / R) (the official's
//     choice: the frame showing at the middle of output frame i). Frames are
//     repeated (shared, not copied) when R > f.
// Ends when either video ends (the shorter one decides the length, as in the
// official; without resampling it warns if the other still has frames).
// (--frames is applied by the image sequences themselves.)
class PairSource {
public:
    // test_fps, ref_fps: the videos' rates (--fps replaces both).
    PairSource(FrameSource &test, FrameSource &ref, double test_fps, double ref_fps,
               std::optional<double> resample_fps)
        : test_{&test, test_fps},
          ref_{&ref, ref_fps},
          resample_fps_(resample_fps) {}

    PairStatus next(FramePair &pair) {
        PairStatus status = resample_fps_ ? next_resampled(pair) : next_in_step(pair);
        if (status == PairStatus::Frame) {
            produced_++;
        }
        return status;
    }

private:
    struct Stream {
        FrameSource *reader;
        double fps;
        int decoded = -1;      // the index of `current`
        VideoFrame current{};  // the last frame decoded (none yet)
    };

    PairStatus next_in_step(FramePair &pair) {
        const FrameSource::Status test_status = test_.reader->next_frame(pair.test);
        const FrameSource::Status ref_status = ref_.reader->next_frame(pair.ref);
        if (test_status == FrameSource::Status::Error || ref_status == FrameSource::Status::Error) {
            return PairStatus::Error;
        }
        if (test_status == FrameSource::Status::End || ref_status == FrameSource::Status::End) {
            if (test_status != ref_status) {
                std::fprintf(stderr, "warning: the %s video has more frames; comparing only the "
                             "frames both have\n",
                             test_status == FrameSource::Status::Frame ? "test" : "reference");
            }
            return PairStatus::End;
        }
        return PairStatus::Frame;
    }

    // Decodes `stream` up to its frame `wanted` and shares it into `out`.
    PairStatus frame_at(Stream &stream, int wanted, VideoFrame &out) {
        while (stream.decoded < wanted) {
            const FrameSource::Status status = stream.reader->next_frame(stream.current);
            if (status == FrameSource::Status::Error) {
                return PairStatus::Error;
            }
            if (status == FrameSource::Status::End) {
                return PairStatus::End;
            }
            stream.decoded++;
        }
        out = stream.current.share();
        return PairStatus::Frame;
    }

    PairStatus next_resampled(FramePair &pair) {
        const double position = (static_cast<double>(produced_) + 0.5) / *resample_fps_;
        const int test_wanted = static_cast<int>(std::floor(position * test_.fps));
        const int ref_wanted = static_cast<int>(std::floor(position * ref_.fps));
        const PairStatus test_status = frame_at(test_, test_wanted, pair.test);
        if (test_status != PairStatus::Frame) {
            return test_status;
        }
        return frame_at(ref_, ref_wanted, pair.ref);
    }

    Stream test_, ref_;
    std::optional<double> resample_fps_;
    int produced_ = 0;
};

// Everything the video pipeline calls need that stays the same for a whole
// video. The u8 and u16 pipelines have the same signature, so plain function
// pointers can hold whichever matches the video's bit depth.
// ---- Device (CPU or GPU) -------------------------------------------------------

// Halide reports errors through a handler that prints them. While checking
// for a GPU a failure is an expected answer, not an error, so it's dropped.
void ignore_halide_error(void *, const char *) {}

// True if Halide can use the GPU behind `gpu` (a GPU and driver are
// present): it tries to allocate a tiny buffer there.
bool gpu_available(const halide_device_interface_t *gpu) {
    const halide_error_handler_t previous = halide_set_error_handler(ignore_halide_error);
    Halide::Runtime::Buffer<float, 1> probe(1);
    const int err = probe.device_malloc(gpu);
    halide_set_error_handler(previous);
    return err == 0;  // probe frees the allocation when it goes out of scope
}

// A GPU API this build has pipelines for.
struct GpuApi {
    const char *name;                       // as --device takes it
    const halide_device_interface_t *gpu;   // Halide's device interface for it
    const char *missing;                    // why it can't be used, if it can't
};

// The GPU APIs this build has, in the order --device auto tries them: CUDA
// first (the tested and, on NVIDIA, faster one), then Metal (native on a
// Mac, where Vulkan only runs on top of it, through MoltenVK), then Vulkan.
std::vector<GpuApi> built_gpu_apis() {
    std::vector<GpuApi> apis;
#ifdef CVVDP_CUDA
    apis.push_back({"cuda", halide_cuda_device_interface(), "no CUDA GPU (or NVIDIA driver) was found"});
#endif
#ifdef CVVDP_METAL
    apis.push_back({"metal", halide_metal_device_interface(), "no Metal GPU was found"});
#endif
#ifdef CVVDP_VULKAN
    apis.push_back({"vulkan", halide_vulkan_device_interface(),
                    "no GPU with a Vulkan 1.3 driver was found"});
#endif
    return apis;
}

#ifdef CVVDP_CUDA
// Makes Halide's CUDA pipelines run on CUDA GPU number `index` (from 0, as
// nvidia-smi numbers them; without this, Halide uses the last GPU). Halide's
// CUDA runtime keeps one context, for the GPU it was first used on, so a
// different GPU (interactive mode: another line's cuda:N) needs that context
// released first.
void select_cuda_device(int index) {
    static int current = -1;  // the GPU the context is for; -1: none yet
    if (index == current) {
        return;
    }
    if (current != -1) {
        halide_device_release(nullptr, halide_cuda_device_interface());
    }
    halide_set_gpu_device(index);
    current = index;
}
#endif

// The name a GPU is shown by: cuda:N, or metal or vulkan (which can't choose
// a GPU).
std::string gpu_label(const GpuApi &api, int cuda_index) {
    return std::string(api.name) == "cuda" ? "cuda:" + std::to_string(cuda_index) : api.name;
}

// Checks whether `api` can be used: for CUDA, GPU number cuda_index.
bool api_available(const GpuApi &api, int cuda_index) {
#ifdef CVVDP_CUDA
    if (api.gpu == halide_cuda_device_interface()) {
        select_cuda_device(cuda_index);
    }
#endif
    (void)cuda_index;
    return gpu_available(api.gpu);
}

// Picks where videos run from --device, as pycvvdp does: "auto" uses a GPU
// if there is one (CUDA GPU 0, then Metal, then Vulkan), else the CPU;
// "cuda" (GPU options.cuda_index), "metal" or "vulkan" that API only. Returns the GPU's Halide
// device interface, nullptr for the CPU, or nullopt (after printing why) if
// the requested device can't be used. Prints the choice (print_header).
std::optional<const halide_device_interface_t *> choose_device(const Options &options) {
    const std::string &name = options.device;
    if (name == "cpu") {
        print_header(options, "cpu");
        return nullptr;
    }
    const std::vector<GpuApi> apis = built_gpu_apis();
    if (name != "auto") {
        for (const GpuApi &api : apis) {
            if (name == api.name) {
                const std::string label = gpu_label(api, options.cuda_index);
                if (!api_available(api, options.cuda_index)) {
                    if (name == "cuda" && options.cuda_index > 0) {
                        std::fprintf(stderr, "error: --device %s, but there is no CUDA GPU %d "
                                     "('--device ?' lists them)\n", label.c_str(),
                                     options.cuda_index);
                    } else {
                        std::fprintf(stderr, "error: --device %s, but %s\n", label.c_str(),
                                     api.missing);
                    }
                    return std::nullopt;
                }
                print_header(options, label);
                return api.gpu;
            }
        }
        std::string option = name;  // the CMake option's name: CUDA, METAL or VULKAN
        std::transform(option.begin(), option.end(), option.begin(), [](char c) {
            return static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        });
        std::fprintf(stderr, "error: --device %s, but this build has no %s support (configure "
                     "with -DCVVDP_%s=ON)\n", name.c_str(), name.c_str(), option.c_str());
        return std::nullopt;
    }
    for (const GpuApi &api : apis) {
        if (api_available(api, 0)) {
            print_header(options, gpu_label(api, 0));
            return api.gpu;
        }
    }
    print_header(options, apis.empty() ? "cpu" : "cpu (no GPU found)");
    return nullptr;
}

// --device ?: prints the devices this build can use on this machine, e.g.
// "Devices: cpu cuda:0 cuda:1 vulkan". CUDA GPUs are found by trying each
// number in turn until one fails.
void list_devices() {
    std::printf("Devices: cpu");
    for (const GpuApi &api : built_gpu_apis()) {
        if (std::string(api.name) == "cuda") {
            for (int index = 0; index < 64 && api_available(api, index); index++) {
                std::printf(" cuda:%d", index);
            }
        } else if (api_available(api, 0)) {
            std::printf(" %s", api.name);
        }
    }
    std::printf("\n");
}

struct VideoPipelines {
    // The device the pipelines run on: a GPU's Halide device interface, or
    // nullptr for the CPU.
    const halide_device_interface_t *gpu;
    // Stages 1-3, one video per call, for each video's frames (Y'CbCr or
    // R'G'B', 8- or 16-bit); used for padding and real frames alike.
    ColourPipeline test_colour;
    ColourPipeline ref_colour;
    // Stages 4-9 for a real frame, from the ring buffers.
    decltype(&cvvdp_frame) frame;
#ifdef CVVDP_HEATMAP
    decltype(&cvvdp_frame_heatmap) frame_heatmap;  // used with --heatmap
#endif
    int resize_mode = static_cast<int>(cvvdp::ResizeMode::None);  // --full-screen-resize
    // --heatmap: the look (a cvvdp::HeatmapType value); -1: no heatmap. And
    // the version's jod_a, jod_exp for it.
    int heatmap_type = -1;
    float jod_a = 0.0f;
    float jod_exp = 0.0f;
    cvvdp::DisplayParams display;
    Halide::Runtime::Buffer<float, 2> rgb2dkl;
    Halide::Runtime::Buffer<float, 2> temporal_filters;  // (fl, 4), from the fps
    int band_count;  // spatial frequency bands, from choose_bands()
    // Stage 6: the CSF table interpolated at each band's frequency (32, 4,
    // kMaxBands), and the version's flags for the per-pixel lookup.
    Halide::Runtime::Buffer<float, 3> csf_curves;
    bool lum_adapt_reference;
    bool csf_extrapolate;
    cvvdp::MaskingParams masking;  // stage 7: the version's masking values
    // Stage 9: the version's transient channel weight and baseband weights.
    float ch_trans_w;
    Halide::Runtime::Buffer<float, 1> baseband_weight;  // (4)
};

// gpu: from choose_device (nullptr: the CPU pipelines). fps: the rate the
// frames are compared at (for the temporal filters).
VideoPipelines make_video_pipelines(const FrameSource &test, const FrameSource &ref,
                                    const cvvdp::DisplayParams &display,
                                    const halide_device_interface_t *gpu, double fps) {
    VideoPipelines p;
    p.gpu = gpu;
    p.test_colour = colour_pipeline(test, gpu);
    p.ref_colour = colour_pipeline(ref, gpu);
    p.frame = cvvdp_frame;
#ifdef CVVDP_HEATMAP
    p.frame_heatmap = cvvdp_frame_heatmap;
#endif
#ifdef CVVDP_CUDA
    if (gpu == halide_cuda_device_interface()) {
        p.frame = cvvdp_frame_cuda;
#ifdef CVVDP_HEATMAP
        p.frame_heatmap = cvvdp_frame_heatmap_cuda;
#endif
    }
#endif
#ifdef CVVDP_METAL
    if (gpu == halide_metal_device_interface()) {
        p.frame = cvvdp_frame_metal;
#ifdef CVVDP_HEATMAP
        p.frame_heatmap = cvvdp_frame_heatmap_metal;
#endif
    }
#endif
#ifdef CVVDP_VULKAN
    if (gpu == halide_vulkan_device_interface()) {
        p.frame = cvvdp_frame_vulkan;
#ifdef CVVDP_HEATMAP
        p.frame_heatmap = cvvdp_frame_heatmap_vulkan;
#endif
    }
#endif
    p.display = display;
    p.rgb2dkl = cvvdp::rgb2dkl_buffer(display);
    p.temporal_filters = cvvdp::temporal_filters(fps);
    // Set by run_videos once the bands are chosen.
    p.band_count = 0;
    p.lum_adapt_reference = false;
    p.csf_extrapolate = false;
    p.ch_trans_w = 0.0f;
    return p;
}

// ---- Timing (--verbose) ----------------------------------------------------------

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Where one real frame's time went.
struct FrameTiming {
    double decode_ms = 0.0;  // decoding this frame of both videos (FFmpeg)
    double call_ms = 0.0;    // the pipeline calls (colour for each video, then
                             // the frame pipeline), until they return. On a
                             // GPU: queuing the kernels, plus any waits inside
                             // (freeing GPU memory waits for the GPU)
    double wait_ms = 0.0;    // copying q back: on a GPU, waiting for it to
                             // finish the frame; ~0 on the CPU
};

// On a GPU, an output a pipeline wrote is marked "device dirty": newer on the
// GPU than in its CPU memory. The ring slots are only ever read by later
// pipeline calls, on the GPU, so their CPU copy is never needed; this says
// so. (Otherwise Halide would refuse to drop the buffer view with its newer
// data on the GPU, in debug builds.) Does nothing on the CPU.
template<typename BufferType>
void keep_on_gpu(BufferType &buffer) {
    buffer.set_device_dirty(false);
}

// Stages 1-3 for one video's frame: the colour pipeline writes its A, RG, YV
// into slot `slot` of that video's ring. The output is a slice of the ring
// (one slot, as a 3D view with no copy), so Halide writes straight into it.
// Returns false on error.
bool run_colour(VideoPipelines &p, const ColourPipeline &colour, VideoFrame &frame,
                Halide::Runtime::Buffer<void, 4> &ring, int slot) {
    Halide::Runtime::Buffer<void, 3> ring_write_slot = ring.sliced(3, slot);
    if (!run_colour_pipeline(colour, frame, p.resize_mode, p.display, p.rgb2dkl, ring_write_slot)) {
        return false;
    }
    keep_on_gpu(ring_write_slot);
    return true;
}

// A padding frame: the pair's A, RG, YV into ring slot `slot` of each ring.
// Returns false on error.
bool run_pad(VideoPipelines &p, FramePair &pair, cvvdp::RingBuffers &rings, int slot) {
    return run_colour(p, p.test_colour, pair.test, rings.test, slot) &&
           run_colour(p, p.ref_colour, pair.ref, rings.ref, slot);
}

// A real frame: writes ring slot `slot` like run_pad, then runs the frame
// pipeline, which reads all fl slots (the new frame and the fl-1 before it),
// and returns the frame's Q (nullopt on error). Fills in timing's call_ms
// (all three pipeline calls) and wait_ms.
// band_q: if not null, the frame's band Q goes here (--distogram).
// heatmap: if not null (--heatmap), the heatmap pipeline is used and the
// frame's heatmap (RGB interleaved, the slots' size) is written here, on the
// CPU.
std::optional<float> run_frame(VideoPipelines &p, FramePair &pair, cvvdp::RingBuffers &rings, int slot,
                               FrameTiming &timing, BandQ *band_q,
                               Halide::Runtime::Buffer<uint8_t, 3> *heatmap) {
    Halide::Runtime::Buffer<float, 0> q = Halide::Runtime::Buffer<float, 0>::make_scalar();
    Halide::Runtime::Buffer<float, 2> band_q_buffer(4, cvvdp::kMaxBands);
    const Clock::time_point call_start = Clock::now();
    // ---- Stages 1-3: the new frames into their slots. ----
    if (!run_pad(p, pair, rings, slot)) {
        return std::nullopt;
    }
    // ---- Stages 4-9 (and 10): the frame pipeline, from the rings. ----
    int err = 0;
    if (heatmap == nullptr) {
        err = p.frame(rings.test, rings.ref, slot, p.temporal_filters, p.band_count, p.csf_curves,
                      p.lum_adapt_reference, p.csf_extrapolate, p.masking.mask_p, p.masking.mask_q,
                      p.masking.xcm_pow, p.masking.d_max_pow, p.ch_trans_w, p.baseband_weight, q,
                      band_q_buffer);
    } else {
#ifdef CVVDP_HEATMAP
        err = p.frame_heatmap(rings.test, rings.ref, slot, p.temporal_filters, p.band_count,
                              p.csf_curves, p.lum_adapt_reference, p.csf_extrapolate,
                              p.masking.mask_p, p.masking.mask_q, p.masking.xcm_pow,
                              p.masking.d_max_pow, p.ch_trans_w, p.baseband_weight, p.jod_a,
                              p.jod_exp, p.heatmap_type, kRawScale, q, band_q_buffer, *heatmap);
#else
        // No heatmap pipelines in this build: parse_args refuses --heatmap,
        // so no heatmap frame is ever asked for.
        err = -1;
#endif
    }
    timing.call_ms = ms_since(call_start);
    if (err != 0) {
        std::fprintf(stderr, "error: the frame pipeline failed (%d)\n", err);
        return std::nullopt;
    }
    // On a GPU, q was computed there: copy the one float back (waits for
    // the GPU to finish the frame). On the CPU this does nothing. The same
    // for band_q and the heatmap when they're wanted.
    const Clock::time_point wait_start = Clock::now();
    if (q.copy_to_host() != 0) {
        std::fprintf(stderr, "error: couldn't copy the frame's Q from the GPU\n");
        return std::nullopt;
    }
    if (band_q != nullptr) {
        if (band_q_buffer.copy_to_host() != 0) {
            std::fprintf(stderr, "error: couldn't copy the frame's band Q from the GPU\n");
            return std::nullopt;
        }
        *band_q = read_band_q(band_q_buffer, 4, p.band_count);
    } else {
        keep_on_gpu(band_q_buffer);
    }
    if (heatmap != nullptr && heatmap->copy_to_host() != 0) {
        std::fprintf(stderr, "error: couldn't copy the frame's heatmap from the GPU\n");
        return std::nullopt;
    }
    timing.wait_ms = ms_since(wait_start);
    return q();
}

// Where the time before the first real frame went, for --verbose.
struct SetupTiming {
    double device_ms = 0.0;      // choosing the device (on a GPU: starting CUDA)
    double ring_alloc_ms = 0.0;  // allocating the ring buffers on the GPU
    double padding_ms = 0.0;     // the padding frames' pipeline calls
    int padding_frames = 0;
};

// Prints the --verbose breakdown: set-up, then one line per real frame, then
// totals, the first frame (which also pays one-off costs, e.g. the GPU driver
// compiling the kernels) and the average of the rest.
void print_timing(const SetupTiming &setup, const std::vector<FrameTiming> &frames) {
    std::printf("\nTiming (ms)\n");
    std::printf("  choose device:        %9.1f\n", setup.device_ms);
    std::printf("  ring buffers on GPU:  %9.1f\n", setup.ring_alloc_ms);
    std::printf("  padding (%2d frames):  %9.1f\n", setup.padding_frames, setup.padding_ms);
    std::printf("\n  %5s %9s %9s %9s %9s\n", "frame", "decode", "call", "wait", "total");
    FrameTiming total;
    FrameTiming rest;  // all but the first frame
    for (size_t i = 0; i < frames.size(); i++) {
        const FrameTiming &t = frames[i];
        std::printf("  %5zu %9.1f %9.1f %9.1f %9.1f\n", i, t.decode_ms, t.call_ms, t.wait_ms,
                    t.decode_ms + t.call_ms + t.wait_ms);
        total.decode_ms += t.decode_ms;
        total.call_ms += t.call_ms;
        total.wait_ms += t.wait_ms;
        if (i > 0) {
            rest.decode_ms += t.decode_ms;
            rest.call_ms += t.call_ms;
            rest.wait_ms += t.wait_ms;
        }
    }
    std::printf("  %5s %9.1f %9.1f %9.1f %9.1f\n", "total", total.decode_ms, total.call_ms,
                total.wait_ms, total.decode_ms + total.call_ms + total.wait_ms);
    if (frames.size() > 1) {
        const double n = static_cast<double>(frames.size() - 1);
        std::printf("  %5s %9.1f %9.1f %9.1f %9.1f   (average of frames 1-%zu)\n", "avg",
                    rest.decode_ms / n, rest.call_ms / n, rest.wait_ms / n,
                    (rest.decode_ms + rest.call_ms + rest.wait_ms) / n, frames.size() - 1);
    }
    std::printf("  decode: FFmpeg, both videos; call: the colour and frame pipelines until\n"
                "  they return;\n"
                "  wait: copying Q back (on a GPU, waiting for the frame to finish)\n");

    // The metric alone, without decoding, as metric benchmarks usually time
    // it (timing/benchmark_pytorch.py times the official this way): padding +
    // every frame's call + wait. Also without frame 0, which pays one-off
    // costs (e.g. the GPU driver loading the kernels), as a warm-up would.
    const double metric_ms = setup.padding_ms + total.call_ms + total.wait_ms;
    std::printf("\n  metric only (padding + call + wait):  %9.1f ms  (%.1f ms per frame)\n",
                metric_ms, frames.empty() ? 0.0 : metric_ms / static_cast<double>(frames.size()));
    if (frames.size() > 1) {
        const double warm_ms = setup.padding_ms + rest.call_ms + rest.wait_ms;
        std::printf("  metric only, without frame 0:          %9.1f ms  (%.1f ms per frame)\n",
                    warm_ms, warm_ms / static_cast<double>(frames.size() - 1));
    }
    std::printf("\n");
}

// Opens one input of a video pair: an image sequence (a file name with a
// frame number, e.g. frames/test_%04d.png; needs --fps, as in the official)
// or a video file (Y'CbCr or R'G'B'). Returns null (after printing why) if
// it can't be opened.
std::unique_ptr<FrameSource> open_source(const std::string &path, const Options &options) {
    if (is_image_sequence_path(path)) {
        if (!options.fps) {
            std::fprintf(stderr, "error: '%s' is an image sequence: it needs --fps (the frame "
                         "rate sets the temporal filters)\n", path.c_str());
            return nullptr;
        }
        std::optional<ImageSequence> sequence =
            ImageSequence::open(path, *options.fps, options.frames.value_or(FrameRange()));
        if (!sequence) {
            return nullptr;
        }
        return std::make_unique<ImageSequence>(std::move(*sequence));
    }
    if (is_image_path(path)) {
        std::fprintf(stderr, "error: '%s' is a single image: it can only be compared with another "
                     "image (for an image sequence, give a frame number pattern, e.g. "
                     "test_%%04d.png)\n", path.c_str());
        return nullptr;
    }
    std::optional<VideoReader> reader = VideoReader::open(path);
    if (!reader) {
        return nullptr;
    }
    return std::make_unique<VideoReader>(std::move(*reader));
}

// One input, for messages: e.g. "1920x1080, 25 fps, 8-bit 4:2:0 BT.709" or
// "1920x1080, 30 fps, 16-bit RGB".
std::string describe_source(const FrameSource &source) {
    char text[160];
    if (source.is_rgb()) {
        std::snprintf(text, sizeof(text), "%dx%d, %g fps, %d-bit RGB", source.width(),
                      source.height(), source.frames_per_second(), source.bit_depth());
    } else {
        std::snprintf(text, sizeof(text), "%dx%d, %g fps, %d-bit %s %s", source.width(),
                      source.height(), source.frames_per_second(), source.bit_depth(),
                      chroma_name(source.chroma_subsampling()),
                      source.color_matrix() == ColorMatrix::Bt2020 ? "BT.2020" : "BT.709");
    }
    return text;
}

// Returns each frame's Q and, with --distogram, its band Q; or nullopt on
// error. Writes the heatmap video with --heatmap. Test and reference can be
// any mix of videos (Y'CbCr or R'G'B') and image sequences, of the same size.
std::optional<PairResult> run_videos(const Options &options) {
    const bool resample = options.temp_resample_max_fps.has_value();
    // --frames picks frames from image sequences only (open_source); say so
    // when one or both sides are video files.
    if (options.frames) {
        const bool test_sequence = is_image_sequence_path(options.test_path);
        const bool ref_sequence = is_image_sequence_path(options.ref_path);
        if (!test_sequence && !ref_sequence) {
            std::fprintf(stderr, "warning: --frames only works with image sequences; comparing "
                         "every frame\n");
        } else if (test_sequence != ref_sequence) {
            std::fprintf(stderr, "warning: --frames only picks the frames of the image sequence "
                         "(the %s); the %s video's frames are all used, in order\n",
                         test_sequence ? "test" : "reference",
                         test_sequence ? "reference" : "test");
        }
    }
    std::unique_ptr<FrameSource> test = open_source(options.test_path, options);
    std::unique_ptr<FrameSource> ref = open_source(options.ref_path, options);
    // (--fps replaces both rates, so they needn't match then.)
    if (!test || !ref || !videos_match(*test, *ref, resample || options.fps.has_value())) {
        return std::nullopt;
    }
    const std::string test_description = describe_source(*test);
    const std::string ref_description = describe_source(*ref);
    detail("Video: %s\n", test_description.c_str());
    if (ref_description != test_description) {
        detail("Reference: %s\n", ref_description.c_str());
    }
    // The rates: the videos' own, or --fps for both; with --temp-resample,
    // frames are compared at a common rate.
    const double test_fps = options.fps ? *options.fps : test->frames_per_second();
    const double ref_fps = options.fps ? *options.fps : ref->frames_per_second();
    std::optional<double> resample_fps;
    if (resample) {
        resample_fps = resample_rate(test_fps, ref_fps, *options.temp_resample_max_fps);
        if (!resample_fps) {
            return std::nullopt;
        }
    }
    const double fps = resample_fps ? *resample_fps : test_fps;
    // --full-screen-resize: the frames are compared at the display's
    // resolution (only if the video's differs, as the official).
    const cvvdp::DisplayParams &display = options.display_params;
    int width = test->width();
    int height = test->height();
    cvvdp::ResizeMode resize_mode = cvvdp::ResizeMode::None;
    if (options.resize && (display.width != width || display.height != height)) {
        width = display.width;
        height = display.height;
        resize_mode = *options.resize;
    }
    const int fl = cvvdp::temporal_filter_length(fps);
    const cvvdp::TemporalPadding padding =
        options.temp_padding ? *options.temp_padding : options.version->temporal_padding;
    PairSource source(*test, *ref, test_fps, ref_fps, resample_fps);

    // Decode the first min(fl, N) frames ahead. Symmetric padding needs
    // frames 1..fl-1 before frame 0 can be scored, and decoding ahead also
    // tells us if the video is shorter than the filter. Each kept frame only
    // holds a reference to FFmpeg's data, so this costs no copies.
    std::vector<FramePair> lookahead;
    std::vector<FrameTiming> timings;  // one per real frame, for --verbose
    while (static_cast<int>(lookahead.size()) < fl) {
        FramePair pair;
        const Clock::time_point decode_start = Clock::now();
        const PairStatus status = source.next(pair);
        if (status == PairStatus::Error) {
            return std::nullopt;
        }
        if (status == PairStatus::End) {
            break;
        }
        FrameTiming timing;
        timing.decode_ms = ms_since(decode_start);
        timings.push_back(timing);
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
    // N_frames == 1): each frame's A, RG, YV from its colour pipeline (on the
    // CPU, like the image metric pipelines; resized with
    // --full-screen-resize, as the official's video reader does), then the
    // image metric.
    if (ended_early && known_frame_count == 1) {
        print_header(options, "cpu");  // scored as an image, on the CPU
        detail("One frame: scored as an image, as the official does\n");
        Halide::Runtime::Buffer<float, 2> rgb2dkl = cvvdp::rgb2dkl_buffer(display);
        Halide::Runtime::Buffer<void, 3> test_dkl(cvvdp::kRingType, width, height, 3);
        Halide::Runtime::Buffer<void, 3> ref_dkl(cvvdp::kRingType, width, height, 3);
        const int resize = static_cast<int>(resize_mode);
        if (!run_colour_pipeline(colour_pipeline(*test, nullptr), lookahead[0].test, resize, display,
                                 rgb2dkl, test_dkl) ||
            !run_colour_pipeline(colour_pipeline(*ref, nullptr), lookahead[0].ref, resize, display,
                                 rgb2dkl, ref_dkl)) {
            return std::nullopt;
        }
        return score_images(options, test_dkl, ref_dkl);
    }

    SetupTiming setup;
    Clock::time_point start = Clock::now();
    const std::optional<const halide_device_interface_t *> gpu = choose_device(options);
    setup.device_ms = ms_since(start);
    if (!gpu) {
        return std::nullopt;
    }
    VideoPipelines pipelines = make_video_pipelines(*test, *ref, display, *gpu, fps);
    pipelines.resize_mode = static_cast<int>(resize_mode);
    if (options.heatmap) {
        pipelines.heatmap_type = static_cast<int>(*options.heatmap);
        pipelines.jod_a = options.version->jod_a;
        pipelines.jod_exp = options.version->jod_exp;
    }
    // At the size compared at (the display's with --full-screen-resize).
    cvvdp::RingBuffers rings(width, height, fl);
    // On a GPU the ring buffers live there: the pipelines write each new
    // frame's slot and read the older slots on the GPU, so the frames never
    // travel between CPU and GPU memory.
    start = Clock::now();
    if (*gpu != nullptr &&
        (rings.test.device_malloc(*gpu) != 0 || rings.ref.device_malloc(*gpu) != 0)) {
        std::fprintf(stderr, "error: couldn't allocate the ring buffers on the GPU\n");
        return std::nullopt;
    }
    setup.ring_alloc_ms = ms_since(start);
    // On a GPU, keep the memory the pipelines free (every stored stage, every
    // frame) in a pool and hand it back on the next frame's allocations,
    // instead of really freeing it: freeing GPU memory waits for the GPU to
    // finish, and allocating it is slow.
    if (*gpu != nullptr) {
        halide_reuse_device_allocations(nullptr, true);
    }
    if (resize_mode != cvvdp::ResizeMode::None) {
        detail("Resized to the display's %dx%d\n", width, height);
    }
    if (resample_fps) {
        detail("Resampled: test %g fps, reference %g fps, compared at %g fps\n", test_fps, ref_fps,
             *resample_fps);
    } else if (options.fps) {
        detail("Frame rate: %g fps (--fps)\n", fps);
    }
    detail("Temporal filter: %d frames, %s padding; ring buffers %.1f MB\n", fl,
         padding == cvvdp::TemporalPadding::Symmetric ? "symmetric" : "replicate",
         rings.megabytes());
    const std::optional<std::vector<double>> bands =
        choose_bands(width, height, display.ppd, *options.version);
    if (!bands) {
        return std::nullopt;
    }
    pipelines.band_count = static_cast<int>(bands->size());
    pipelines.csf_curves = cvvdp::csf_curves(*bands, options.version->sensitivity_correction);
    pipelines.lum_adapt_reference = options.version->lum_adapt_reference;
    pipelines.csf_extrapolate = options.version->csf_extrapolate;
    pipelines.masking = cvvdp::masking_params(*options.version);
    pipelines.ch_trans_w = options.version->ch_trans_w;
    pipelines.baseband_weight = Halide::Runtime::Buffer<float, 1>(4);
    for (int c = 0; c < 4; c++) {
        pipelines.baseband_weight(c) = options.version->baseband_weight[c];
    }

    // Padding: fill the fl-1 slots before frame 0, oldest first. Padding
    // frame -k (k = fl-1 down to 1) is frame 0 (replicate) or frame k
    // (symmetric; it bounces back and forth if the video is shorter).
    start = Clock::now();
    for (int source : cvvdp::padding_frame_sources(fl, known_frame_count, padding)) {
        if (!run_pad(pipelines, lookahead[source], rings, rings.take_slot())) {
            return std::nullopt;
        }
        setup.padding_frames++;
    }
    setup.padding_ms = ms_since(start);

    // --heatmap: the video it's written to, and the frame buffer each
    // frame's heatmap comes back in (RGB interleaved, as the pipeline writes it).
    std::optional<VideoWriter> heatmap_video;
    Halide::Runtime::Buffer<uint8_t, 3> heatmap_frame;
    std::string heatmap_file;
    if (options.heatmap) {
        const std::optional<std::string> path = output_path(options, "_heatmap.mp4");
        if (!path) {
            return std::nullopt;
        }
        heatmap_file = *path;
        heatmap_video = VideoWriter::open(heatmap_file, width, height, fps);
        if (!heatmap_video) {
            return std::nullopt;
        }
        heatmap_frame = Halide::Runtime::Buffer<uint8_t, 3>::make_interleaved(width, height, 3);
    }

    // Scores one real frame: its Q, band Q (--distogram) and heatmap frame
    // (--heatmap) go into the result and the heatmap video.
    PairResult result;
    result.fps = fps;
    result.channels = 4;
    result.band_frequencies = *bands;
    const std::function<bool(FramePair &, FrameTiming &)> score =
        [&](FramePair &pair, FrameTiming &timing) {
            BandQ band_q;
            const std::optional<float> q =
                run_frame(pipelines, pair, rings, rings.take_slot(), timing,
                          options.distogram ? &band_q : nullptr,
                          heatmap_video ? &heatmap_frame : nullptr);
            if (!q) {
                return false;
            }
            result.q_per_frame.push_back(*q);
            if (options.distogram) {
                result.band_q.push_back(std::move(band_q));
            }
            return !heatmap_video || heatmap_video->write_frame(heatmap_frame);
        };

    // The real frames: first those already decoded, then the rest of the
    // videos. Each look-ahead frame is released once used.
    for (size_t i = 0; i < lookahead.size(); i++) {
        if (!score(lookahead[i], timings[i])) {
            return std::nullopt;
        }
        lookahead[i] = FramePair();
    }
    lookahead.clear();

    if (!ended_early) {
        FramePair pair;
        while (true) {
            const Clock::time_point decode_start = Clock::now();
            const PairStatus status = source.next(pair);
            if (status == PairStatus::Error) {
                return std::nullopt;
            }
            if (status == PairStatus::End) {
                break;
            }
            FrameTiming timing;
            timing.decode_ms = ms_since(decode_start);
            if (!score(pair, timing)) {
                return std::nullopt;
            }
            timings.push_back(timing);
        }
    }
    if (heatmap_video) {
        if (!heatmap_video->close()) {
            return std::nullopt;
        }
        info("Heatmap: %s\n", heatmap_file.c_str());
    }
    detail("Frames: %zu\n", result.q_per_frame.size());
    if (options.verbose) {
        print_timing(setup, timings);
    }
    return result;
}

// ---- Pooling over frames and the JOD score -----------------------------------------

// The official safe_pow, in float32: (x + 1e-5)^p - 1e-5^p.
float safe_pow(float x, float p) {
    const float epsilon = 0.00001f;
    return std::pow(x + epsilon, p) - std::pow(epsilon, p);
}

// The official met2jod, in float32 like the official: Q -> JOD score.
//   JOD = 10 - jod_a * Q^jod_exp           for Q > 0.1
//   JOD = 10 - jod_a * 0.1^(jod_exp-1) * Q  for Q <= 0.1 (a straight line
//         with the same value at 0.1: the power is too steep near 0)
float met2jod(float q, const cvvdp::VersionParams &version) {
    const float q_t = 0.1f;
    if (q <= q_t) {
        const float jod_a_p = version.jod_a * std::pow(q_t, version.jod_exp - 1.0f);
        return 10.0f - jod_a_p * q;
    }
    return 10.0f - version.jod_a * std::pow(q, version.jod_exp);
}

// A video's JOD score from its frames' Q (the end of the official
// do_pooling_and_jods):
//   Q = lp_norm over frames of Q_frame, beta_t (2), averaged
//     = safe_pow(mean of safe_pow(Q_frame, 2), 1/2), then met2jod.
float video_jod(const std::vector<float> &q_per_frame, const cvvdp::VersionParams &version) {
    // The frames' sum in double, so a long video's total doesn't lose
    // precision; the official sums in float32 with pairwise steps.
    double sum = 0.0;
    for (float q : q_per_frame) {
        sum += safe_pow(q, cvvdp::kBetaT);
    }
    const float mean = static_cast<float>(sum / static_cast<double>(q_per_frame.size()));
    return met2jod(safe_pow(mean, 1.0f / cvvdp::kBetaT), version);
}

// An image's JOD (the official do_pooling_and_jods for one frame): no
// pooling over frames; Q is multiplied by image_int, the integration
// correction for images, then turned into a JOD.
float image_jod(float q_image, const cvvdp::VersionParams &version) {
    return met2jod(q_image * version.image_int, version);
}

// Writes one Q per line (full float precision). Returns false on error.
bool write_frame_q(const std::string &path, const std::vector<float> &q_per_frame) {
    std::ofstream file(path);
    if (!file) {
        std::fprintf(stderr, "error: can't write '%s'\n", path.c_str());
        return false;
    }
    file.precision(9);
    for (float q : q_per_frame) {
        file << q << '\n';
    }
    return static_cast<bool>(file);
}

// A string as a JSON string literal (quotes, backslashes and control
// characters escaped; Windows paths have backslashes).
std::string json_string(const std::string &text) {
    std::string out = "\"";
    for (char ch : text) {
        if (ch == '"' || ch == '\\') {
            out += '\\';
            out += ch;
        } else if (static_cast<unsigned char>(ch) < 0x20) {
            char escaped[8];
            std::snprintf(escaped, sizeof(escaped), "\\u%04x", ch);
            out += escaped;
        } else {
            out += ch;
        }
    }
    return out + "\"";
}

// --distogram: the data the official draws its distogram from, as JSON:
//   version, test, reference, fps (0 for images),
//   band_frequencies: each band's peak frequency in cycles/degree, the
//     baseband last,
//   channels: the channel names (A-sust, RG, YV, A-trans; images have 3),
//   q_per_ch[frame][channel][band]: Q of each band and channel (the
//     official's stats["Q_per_ch"], before the channel and baseband weights),
//   jod_a, jod_exp, ch_chrom_w, ch_trans_w, baseband_weight (4 values): the
//     version's numbers that scripts/plot_distogram.py needs to turn Q into
//     JODs, as the official's export_distogram does.
// Returns false (after printing why) if it can't be written.
bool write_distogram(const std::string &path, const Options &options, const PairResult &result) {
    std::ofstream file(path);
    if (!file) {
        std::fprintf(stderr, "error: can't write '%s'\n", path.c_str());
        return false;
    }
    file.precision(9);
    const char *channel_names[4] = {"A-sust", "RG", "YV", "A-trans"};
    file << "{\n  \"version\": " << json_string(options.version->version) << ",\n"
         << "  \"test\": " << json_string(options.test_path) << ",\n"
         << "  \"reference\": " << json_string(options.ref_path) << ",\n"
         << "  \"fps\": " << result.fps << ",\n  \"band_frequencies\": [";
    for (size_t b = 0; b < result.band_frequencies.size(); b++) {
        file << (b ? ", " : "") << result.band_frequencies[b];
    }
    file << "],\n  \"channels\": [";
    for (int c = 0; c < result.channels; c++) {
        file << (c ? ", " : "") << json_string(channel_names[c]);
    }
    file << "],\n  \"q_per_ch\": [";
    for (size_t f = 0; f < result.band_q.size(); f++) {
        file << (f ? ",\n    [" : "\n    [");
        for (size_t c = 0; c < result.band_q[f].size(); c++) {
            file << (c ? ", [" : "[");
            for (size_t b = 0; b < result.band_q[f][c].size(); b++) {
                file << (b ? ", " : "") << result.band_q[f][c][b];
            }
            file << "]";
        }
        file << "]";
    }
    const cvvdp::VersionParams &version = *options.version;
    file << "\n  ],\n  \"jod_a\": " << version.jod_a << ",\n"
         << "  \"jod_exp\": " << version.jod_exp << ",\n"
         << "  \"ch_chrom_w\": " << cvvdp::kChChromW << ",\n"
         << "  \"ch_trans_w\": " << version.ch_trans_w << ",\n  \"baseband_weight\": [";
    for (int c = 0; c < 4; c++) {
        file << (c ? ", " : "") << version.baseband_weight[c];
    }
    file << "]\n}\n";
    return static_cast<bool>(file);
}

// Compares options.test_path with options.ref_path and prints the JOD.
// Returns the JOD, or nullopt on error (after printing why).
std::optional<float> run_pair(const Options &options) {
    // Two single images: the image path. Anything else (videos, image
    // sequences, in any mix): the video path, which says if a single image
    // was paired with a video.
    const bool test_is_image =
        is_image_path(options.test_path) && !is_image_sequence_path(options.test_path);
    const bool ref_is_image =
        is_image_path(options.ref_path) && !is_image_sequence_path(options.ref_path);
    // (The device and the ColorVideoVDP line come from print_header, once the
    // device is chosen.)
    detail("%s vs %s\n", options.test_path.c_str(), options.ref_path.c_str());

    const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    const std::optional<PairResult> result =
        test_is_image && ref_is_image ? run_images(options) : run_videos(options);
    if (!result) {
        return std::nullopt;
    }
    const std::chrono::duration<double, std::milli> elapsed =
        std::chrono::steady_clock::now() - start;

    if (!options.frame_q_path.empty() && !write_frame_q(options.frame_q_path, result->q_per_frame)) {
        return std::nullopt;
    }
    if (options.distogram) {
        const std::optional<std::string> path = output_path(options, "_distogram.json");
        if (!path || !write_distogram(*path, options, *result)) {
            return std::nullopt;
        }
        info("Distogram data: %s\n", path->c_str());
    }
    const float jod = result->image ? image_jod(result->q_per_frame.front(), *options.version)
                                    : video_jod(result->q_per_frame, *options.version);
    if (g_quiet) {
        std::printf("%.4f\n", jod);  // the official's --quiet format
    } else {
        std::printf("JOD: %.6f\n", jod);
    }
    info("Time: %.3f ms\n", elapsed.count());
#ifdef CVVDP_PROFILE
    // Built with -DCVVDP_PROFILE=ON: the time spent in each pipeline stage.
    halide_profiler_report(nullptr);
#endif
    return jod;
}

// Runs one command line's pairs (and -d ?). Writes --result's CSV as the
// official: a header "test, reference, cvvdp", then a row per pair. Returns
// the exit code: 0, or 1 if any pair failed.
int run_command(Options options) {
    if (options.list_displays) {
        std::printf("Displays:");
        std::fflush(stdout);
        cvvdp::print_display_names();
        std::fprintf(stderr, "\n");
        return 0;
    }
    if (options.list_devices) {
        list_devices();
        return 0;
    }
    std::ofstream csv;
    if (!options.result_path.empty()) {
        csv.open(options.result_path);
        if (!csv) {
            std::fprintf(stderr, "error: can't write '%s'\n", options.result_path.c_str());
            return 1;
        }
        csv.precision(9);
        csv << "test, reference, cvvdp\n";
    }
    const size_t test_count = options.test_paths.size();
    const size_t ref_count = options.ref_paths.size();
    int exit_code = 0;
    for (size_t k = 0; k < std::max(test_count, ref_count); k++) {
        options.test_path = options.test_paths[std::min(k, test_count - 1)];
        options.ref_path = options.ref_paths[std::min(k, ref_count - 1)];
        const std::optional<float> jod = run_pair(options);
        if (!jod) {
            exit_code = 1;
            continue;
        }
        if (csv.is_open()) {
            csv << options.test_path << ", " << options.ref_path << ", " << *jod << "\n";
        }
    }
    return exit_code;
}

#ifdef CVVDP_VULKAN
// Releases Halide's Vulkan device and instance when main returns (by any
// return). Otherwise Halide's runtime releases them itself, in a destructor
// that runs while the program exits, and on Linux with the NVIDIA driver that
// crashes (segfault, after the results are printed): by then the driver's
// Vulkan library has been shut down. Does nothing if Vulkan wasn't used.
struct VulkanRelease {
    VulkanRelease() = default;
    VulkanRelease(const VulkanRelease &) = delete;
    VulkanRelease &operator=(const VulkanRelease &) = delete;
    ~VulkanRelease() { halide_device_release(nullptr, halide_vulkan_device_interface()); }
};
#endif

}  // namespace

int main(int argc, char **argv) {
#ifdef CVVDP_CUDA
    // First, before anything uses CUDA: see cuda_memory_pool.cpp.
    cvvdp::install_cuda_memory_pool();
#endif
#ifdef CVVDP_VULKAN
    const VulkanRelease vulkan_release;
#endif
    const std::vector<std::string> args(argv + 1, argv + argc);
    const std::optional<Options> options = parse_args(args);
    if (!options) {
        return 2;
    }
    if (!options->interactive) {
        return run_command(*options);
    }
    // -i: each line of the input is a command line of its own (the program
    // and Halide only start once). Runs until the input ends.
    int exit_code = 0;
    std::string line;
    while (std::getline(std::cin, line)) {
        const std::vector<std::string> line_args = split_command_line(line);
        if (line_args.empty()) {
            continue;
        }
        const std::optional<Options> line_options = parse_args(line_args);
        if (!line_options) {
            exit_code = 2;
            continue;
        }
        if (line_options->interactive) {
            std::fprintf(stderr, "warning: -i inside interactive mode is ignored\n");
            continue;
        }
        exit_code = std::max(exit_code, run_command(*line_options));
        std::fflush(stdout);
    }
    return exit_code;
}
