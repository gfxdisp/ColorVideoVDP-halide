// cvvdp-halide: ColorVideoVDP in Halide, the command-line program.
//
// Usage: cvvdp-halide -t <file>... -r <file>... [options]   (see print_usage)
//        cvvdp-halide -i      (command lines read from the input, one per line)
//
// The options follow the official run_cvvdp.py's. Each pair is two images
// (PNG/JPEG) or two videos. Prints "JOD: <score>" and "Time: <ms> ms" per
// pair (only the score with --quiet); tests/compare_jod.py reads these lines.
//
// The metric itself is the cvvdp library (include/cvvdp.h); this program
// reads the inputs and writes the outputs around it. For each pair:
//   1. It opens both inputs: images (PNG/JPEG), video files (FFmpeg) or image
//      sequences, and works out the frame rate they're compared at
//      (--temp-resample: a common rate, frames repeated).
//   2. It opens a library session with the options (version, display, ...)
//      and the two inputs' formats, on --device (the library keeps the GPU
//      set up for every pair and -i line).
//   3. It pushes each frame pair as it decodes it, and writes each heatmap
//      frame the library gives back (--heatmap) to the heatmap video.
//   4. It finishes the session, prints the JOD, and writes the frames' Q
//      (--frame-q), the distogram data (--distogram) and the CSV (--result).

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "HalideBuffer.h"
#include "cvvdp.h"
#include "halide_image_io.h"
#include "image_sequence.h"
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

// True if `name` is one of the space-separated words in `list` (the
// library's lists of versions and displays).
bool in_list(const char *list, const std::string &name) {
    std::istringstream words(list);
    std::string word;
    while (words >> word) {
        if (word == name) {
            return true;
        }
    }
    return false;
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
    // --metric: the version (cvvdp_versions()); empty: the library's
    // default.
    std::string metric;
    // --metric dm-preview, dm-preview-exr, dm-preview-sbs or
    // dm-preview-exr-sbs (pycvvdp's names): instead of comparing, write what
    // the display model makes of each frame pair, as OpenEXR (see
    // PreviewOutput). Empty: compare.
    std::string preview;
    std::string display = "standard_4k";
    bool list_displays = false;  // -d ?
    // --config-paths: files and folders where display_models.json,
    // color_spaces.json and cvvdp_parameters.json are looked for before the
    // library's own (as pycvvdp's --config-paths; see cvvdp.h).
    std::vector<std::string> config_paths;
    // --heatmap: written as <output_dir>/<test file name>_heatmap.png (images)
    // or .mp4 (videos).
    cvvdp_heatmap_type heatmap = CVVDP_HEATMAP_NONE;
    // --distogram: write each frame's per-band, per-channel Q (the data the
    // official's distogram is drawn from) to <output_dir>/<test>_distogram.json.
    bool distogram = false;
    std::string output_dir = ".";
    std::string result_path;   // --result: a CSV of the pairs' JODs; empty: none
    std::string frame_q_path;  // empty: don't save the per-frame Q values
    std::string device = "auto";  // as cvvdp_config.device takes it (videos; images use the CPU)
    bool list_devices = false;    // --device ?
    bool show_version = false;    // --version
    bool verbose = false;         // print a breakdown of where the time goes
    bool interactive = false;     // -i: read further command lines from the input
    // Overrides (0 / default: the display's, video's or version's own value).
    double pix_per_deg = 0.0;                                       // --pix-per-deg
    cvvdp_temp_padding temp_padding = CVVDP_PADDING_DEFAULT;    // --temp-padding
    std::optional<double> fps;                                      // --fps (videos)
    // --frames first:step:last: which frames of image sequences to compare
    // (as the official, videos and single images ignore it). Unset: all.
    std::optional<FrameRange> frames;
    // --temp-resample: compare videos with different frame rates at a common
    // rate, at most this (unset: the rates must match).
    std::optional<double> temp_resample_max_fps;
    // --full-screen-resize: scale both inputs to the display's resolution with
    // this filter (none: no scaling).
    cvvdp_resize resize = CVVDP_RESIZE_NONE;
};

// The official --temp-resample's default upper limit for the common rate.
constexpr double kTempResampleMaxFps = 166.0;

// --metric's display-model previews, as pycvvdp names them. Here dm-preview
// and dm-preview-exr do the same (and so do the two -sbs ones): pycvvdp's
// dm-preview writes a video as an HDR H.265 video, which this program can't
// write, so it writes OpenEXR frames, as dm-preview-exr.
constexpr const char *kPreviewMetrics =
    "dm-preview dm-preview-exr dm-preview-sbs dm-preview-exr-sbs";

void print_usage() {
    cvvdp_config defaults;
    cvvdp_config_init(&defaults);
    std::fprintf(stderr,
                 "Usage: cvvdp-halide -t <file>... -r <file>... [options]\n"
                 "       cvvdp-halide -i      (read command lines from the input)\n"
                 "\n"
                 "Compares test images or videos against references with ColorVideoVDP.\n"
                 "Each pair is two images (.png, .jpg, .exr), or two videos: video files\n"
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
                 "  --metric M       the ColorVideoVDP version to compute: %s\n"
                 "                   (default %s). Or a display-model preview, as\n"
                 "                   pycvvdp's: dm-preview, dm-preview-sbs (and their\n"
                 "                   -exr names, which do the same here): no JOD; saves\n"
                 "                   test and reference as the display shows them (linear\n"
                 "                   BT.709 RGB, cd/m^2) as OpenEXR in --output-dir:\n"
                 "                   <test name>-test.exr and -reference.exr, one per frame\n"
                 "                   for videos (<test name>-0000-test.exr, ...). -sbs: both\n"
                 "                   in one image, the reference below the test (beside it\n"
                 "                   if portrait)\n",
                 cvvdp_versions(), defaults.version);
    std::fprintf(stderr,
                 "  -d, --display NAME  display model from display_models.json (next to\n"
                 "                   the library, or in --config-paths) (default\n"
                 "                   standard_4k); '?' lists them\n"
                 "  --config-paths PATH...  files and folders with their own\n"
                 "                   display_models.json, color_spaces.json and/or\n"
                 "                   cvvdp_parameters.json (0.6.0's parameters), read\n"
                 "                   before the library's (as pycvvdp's; also the\n"
                 "                   CVVDP_PATH environment variable)\n"
                 "  --pix-per-deg PPD  use this many pixels per degree instead of the\n"
                 "                   display's\n"
                 "  --heatmap TYPE   also save a per-pixel difference heatmap: none, raw,\n"
                 "                   threshold (0-1 JOD) or supra-threshold (0-3 JOD)\n"
                 "                   (default none), as <test name>_heatmap.png (images)\n"
                 "                   or .mp4 (videos)\n"
                 "  -g, --distogram  also save each frame's Q per band and channel, the\n"
                 "                   data of the official's distogram, as\n"
                 "                   <test name>_distogram.json (draw it with\n"
                 "                   cvvdp-plot-distogram)\n"
                 "  -o, --output-dir DIR  where to save heatmaps and distograms (default:\n"
                 "                   the current folder; created if missing)\n"
                 "  --result FILE    write the JODs to a CSV file\n"
                 "  -q, --quiet      print only each pair's JOD\n"
                 "  --frame-q FILE   also save each frame's Q (before pooling over\n"
                 "                   frames) to FILE, one per line\n"
                 "  --device D       where to run videos: auto (a GPU if there is one:\n"
                 "                   CUDA, then Metal, then Vulkan, then OpenCL; else the\n"
                 "                   CPU), cpu, cuda (= cuda:0), cuda:N (CUDA GPU N,\n"
                 "                   numbered from 0 as nvidia-smi does), metal (the Mac's\n"
                 "                   GPU), vulkan (the first GPU), opencl (= opencl:0) or\n"
                 "                   opencl:N (OpenCL GPU N, from 0) (default auto); '?'\n"
                 "                   lists them. Images always run on the CPU\n"
                 "  -v, --verbose    also print details (the inputs, temporal filter and\n"
                 "                   bands) and, for videos, where the time goes: set-up,\n"
                 "                   and per frame decoding and the library's work\n"
                 "  -i, --interactive  read command lines (these options) from the input,\n"
                 "                   one per line, until it ends: saves start-up time.\n"
                 "                   Each line ends with \"#done <exit code>\" on stdout\n"
                 "  --version        print this program's version and the ColorVideoVDP\n"
                 "                   versions it computes\n"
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
                 "  -f, --full-screen-resize F  scale both videos or images to the\n"
                 "                   display's resolution with filter F: bilinear, bicubic,\n"
                 "                   nearest or area (their sizes can differ)\n");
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

// --config-paths as the library takes them: a NULL-terminated list of the
// files and folders (pointing into `options`, so valid while it is).
std::vector<const char *> config_path_list(const Options &options) {
    std::vector<const char *> list;
    for (const std::string &path : options.config_paths) {
        list.push_back(path.c_str());
    }
    list.push_back(nullptr);
    return list;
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
        if (arg == "--version") {
            options.show_version = true;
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
        // Options with one or more files (or folders).
        if (arg == "-t" || arg == "--test" || arg == "-r" || arg == "--ref" ||
            arg == "--config-paths") {
            std::vector<std::string> &paths =
                (arg == "-t" || arg == "--test")   ? options.test_paths
                : (arg == "-r" || arg == "--ref") ? options.ref_paths
                                                  : options.config_paths;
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
            if (in_list(kPreviewMetrics, value)) {
                options.preview = value;
            } else if (in_list(cvvdp_versions(), value)) {
                options.metric = value;
            } else {
                std::fprintf(stderr, "error: unknown metric '%s' (%s %s)\n\n", value.c_str(),
                             cvvdp_versions(), kPreviewMetrics);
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
                options.temp_padding = CVVDP_PADDING_REPLICATE;
            } else if (value == "symmetric") {
                options.temp_padding = CVVDP_PADDING_SYMMETRIC;
            } else {
                std::fprintf(stderr, "error: unknown temporal padding '%s' (replicate or "
                             "symmetric)\n\n", value.c_str());
                print_usage();
                return std::nullopt;
            }
        } else if (arg == "-f" || arg == "--full-screen-resize") {
            if (value == "nearest") {
                options.resize = CVVDP_RESIZE_NEAREST;
            } else if (value == "bilinear") {
                options.resize = CVVDP_RESIZE_BILINEAR;
            } else if (value == "bicubic") {
                options.resize = CVVDP_RESIZE_BICUBIC;
            } else if (value == "area") {
                options.resize = CVVDP_RESIZE_AREA;
            } else {
                std::fprintf(stderr, "error: unknown resize filter '%s' (bilinear, bicubic, "
                             "nearest or area)\n\n", value.c_str());
                print_usage();
                return std::nullopt;
            }
        } else if (arg == "--heatmap") {
            if (value == "none") {
                options.heatmap = CVVDP_HEATMAP_NONE;
            } else if (value == "raw") {
                options.heatmap = CVVDP_HEATMAP_RAW;
            } else if (value == "threshold") {
                options.heatmap = CVVDP_HEATMAP_THRESHOLD;
            } else if (value == "supra-threshold") {
                options.heatmap = CVVDP_HEATMAP_SUPRA_THRESHOLD;
            } else {
                std::fprintf(stderr, "error: unknown heatmap type '%s' (none, raw, threshold or "
                             "supra-threshold)\n\n", value.c_str());
                print_usage();
                return std::nullopt;
            }
        } else if (arg == "-o" || arg == "--output-dir") {
            options.output_dir = value;
        } else if (arg == "--frame-q") {
            options.frame_q_path = value;
        } else if (arg == "--device") {
            // cuda:N picks a CUDA GPU by number (from 0, as nvidia-smi
            // numbers them), opencl:N an OpenCL GPU; plain cuda is cuda:0,
            // and plain opencl is opencl:0.
            std::string gpu_number;
            if (value.rfind("cuda:", 0) == 0) {
                gpu_number = value.substr(5);
            } else if (value.rfind("opencl:", 0) == 0) {
                gpu_number = value.substr(7);
            }
            if (value == "?") {
                options.list_devices = true;
            } else if (!gpu_number.empty() && gpu_number.size() <= 3 &&
                       std::all_of(gpu_number.begin(), gpu_number.end(), [](char c) {
                           return std::isdigit(static_cast<unsigned char>(c)) != 0;
                       })) {
                options.device = value;
            } else if (value.rfind("vulkan:", 0) == 0) {
                // Halide's Vulkan runtime always uses the first suitable GPU.
                std::fprintf(stderr, "error: Vulkan can't choose a GPU by number (it uses the "
                             "first one); use --device vulkan\n");
                return std::nullopt;
            } else if (value == "auto" || value == "cpu" || value == "cuda" || value == "metal" ||
                       value == "vulkan" || value == "opencl") {
                options.device = value;
            } else {
                std::fprintf(stderr, "error: unknown device '%s' (auto, cpu, cuda, cuda:N, "
                             "metal, vulkan, opencl or opencl:N; '?' lists them)\n\n",
                             value.c_str());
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
    // A display-model preview computes no metric: refuse the outputs that
    // need one, rather than skip them without a word.
    if (!options.preview.empty()) {
        const char *conflict = options.heatmap != CVVDP_HEATMAP_NONE ? "--heatmap"
                               : options.distogram                   ? "--distogram"
                               : !options.frame_q_path.empty()       ? "--frame-q"
                               : !options.result_path.empty()        ? "--result"
                                                                     : nullptr;
        if (conflict != nullptr) {
            std::fprintf(stderr, "error: %s can't be used with --metric %s (it computes no "
                         "metric)\n", conflict, options.preview.c_str());
            return std::nullopt;
        }
    }
    // -d ?, --device ?, --version and -i need nothing else (run_command and
    // main handle them).
    if (options.list_displays || options.list_devices || options.show_version ||
        options.interactive) {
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
    // The display, read now so a bad name or file is reported before
    // anything is loaded.
    cvvdp_display_model display;
    if (cvvdp_display_model_init(&display, options.display.c_str(),
                                 config_path_list(options).data()) != CVVDP_OK) {
        std::fprintf(stderr, "error: %s\n", cvvdp_last_error());
        return std::nullopt;
    }
    return options;
}

// The library's config for the options. `display` and `paths` (the
// --config-paths list) are filled in too: the config points to them, so they
// must live until the session is opened.
cvvdp_config make_config(const Options &options, cvvdp_display_model &display,
                         std::vector<const char *> &paths) {
    paths = config_path_list(options);
    cvvdp_display_model_init(&display, options.display.c_str(),
                             paths.data());  // checked by parse_args
    if (options.pix_per_deg > 0.0) {
        display.pixels_per_degree = options.pix_per_deg;
    }
    cvvdp_config config;
    cvvdp_config_init(&config);
    config.device = options.device.c_str();
    if (!options.metric.empty()) {
        config.version = options.metric.c_str();
    }
    config.display = &display;
    config.config_paths = paths.data();
    config.temp_padding = options.temp_padding;
    config.full_screen_resize = options.resize;
    config.heatmap = options.heatmap;
    config.distogram = options.distogram ? 1 : 0;
    config.display_preview = options.preview.empty() ? 0 : 1;
    return config;
}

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

// Prints the library's last error.
void print_library_error() {
    std::fprintf(stderr, "error: %s\n", cvvdp_last_error());
}

// ---- Frames --------------------------------------------------------------------------

const char *chroma_name(ChromaSubsampling chroma) {
    switch (chroma) {
    case ChromaSubsampling::Yuv420: return "4:2:0";
    case ChromaSubsampling::Yuv422: return "4:2:2";
    case ChromaSubsampling::Yuv444: return "4:4:4";
    }
    return "?";
}

// A Y'CbCr matrix's name, for messages.
const char *matrix_name(ColorMatrix matrix) {
    switch (matrix) {
    case ColorMatrix::Bt709: return "BT.709";
    case ColorMatrix::Bt2020: return "BT.2020";
    case ColorMatrix::Bt601: return "BT.601";
    }
    return "?";
}

// One input, for messages: e.g. "1920x1080, 25 fps, 8-bit 4:2:0 BT.709",
// "1920x1080, 25 fps, 8-bit 4:2:0 BT.601 full range" or "1920x1080, 30 fps,
// 16-bit RGB".
std::string describe_source(const FrameSource &source) {
    char text[160];
    if (source.is_rgb()) {
        std::snprintf(text, sizeof(text), "%dx%d, %g fps, %d-bit %sRGB", source.width(),
                      source.height(), source.frames_per_second(), source.bit_depth(),
                      source.is_float() ? "float " : "");
    } else {
        std::snprintf(text, sizeof(text), "%dx%d, %g fps, %d-bit %s %s%s", source.width(),
                      source.height(), source.frames_per_second(), source.bit_depth(),
                      chroma_name(source.chroma_subsampling()),
                      matrix_name(source.color_matrix()),
                      source.full_range() ? " full range" : "");
    }
    return text;
}

// An input's format for the library, compared at `fps` (0 for an image).
// R'G'B' frames hold 8- or 16-bit samples (more than 8 bits are scaled to 16
// by the reader), which is what the library takes.
cvvdp_format source_format(const FrameSource &source, double fps) {
    cvvdp_format format{};
    format.width = source.width();
    format.height = source.height();
    format.fps = fps;
    format.sample_type = CVVDP_SAMPLES_UINT;
    if (source.is_float()) {
        format.layout = CVVDP_RGB;
        format.bit_depth = 32;
        format.sample_type = CVVDP_SAMPLES_FLOAT;
    } else if (source.is_rgb()) {
        format.layout = CVVDP_RGB;
        format.bit_depth = source.bit_depth() > 8 ? 16 : 8;
    } else {
        format.layout = source.chroma_subsampling() == ChromaSubsampling::Yuv420   ? CVVDP_YUV420
                        : source.chroma_subsampling() == ChromaSubsampling::Yuv422 ? CVVDP_YUV422
                                                                                   : CVVDP_YUV444;
        format.bit_depth = source.bit_depth();
    }
    format.colour_space = source.color_matrix() == ColorMatrix::Bt2020  ? CVVDP_BT2020
                          : source.color_matrix() == ColorMatrix::Bt601 ? CVVDP_BT601
                                                                        : CVVDP_BT709;
    format.range = source.full_range() ? CVVDP_RANGE_FULL : CVVDP_RANGE_LIMITED;
    return format;
}

// The stride between rows of a frame buffer, in bytes.
template<int Dims>
ptrdiff_t row_stride_bytes(const Halide::Runtime::Buffer<void, Dims> &buffer) {
    return static_cast<ptrdiff_t>(buffer.dim(1).stride()) * buffer.type().bytes();
}

// A decoded frame as the library takes it: pointers into its planes (no
// copy), with each row's stride in bytes. (R'G'B' frames are interleaved, as
// the library takes them.)
cvvdp_frame library_frame(const VideoFrame &frame) {
    cvvdp_frame out{};
    if (frame.is_rgb) {
        out.planes[0] = frame.rgb.data();
        out.row_strides[0] = row_stride_bytes(frame.rgb);  // pixel, channel stride 0: interleaved
    } else {
        out.planes[0] = frame.y.data();
        out.planes[1] = frame.u.data();
        out.planes[2] = frame.v.data();
        out.row_strides[0] = row_stride_bytes(frame.y);
        out.row_strides[1] = row_stride_bytes(frame.u);
        out.row_strides[2] = row_stride_bytes(frame.v);
    }
    return out;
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

// ---- Timing (--verbose) ----------------------------------------------------------

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Where one frame's time went.
struct FrameTiming {
    double decode_ms = 0.0;  // decoding this frame of both inputs
    double push_ms = 0.0;    // cvvdp_push_frame
};

// Where the rest of a video's time went.
struct SetupTiming {
    double open_ms = 0.0;     // cvvdp_session_open (on a GPU: setting it up, the first
                              // time, and allocating the ring buffers)
    double finish_ms = 0.0;   // cvvdp_session_finish
};

// Prints the --verbose breakdown: set-up, then one line per frame, then
// totals and the metric's time.
void print_timing(const SetupTiming &setup, const std::vector<FrameTiming> &frames) {
    std::printf("\nTiming (ms)\n");
    std::printf("  session open:         %9.1f\n", setup.open_ms);
    std::printf("\n  %5s %9s %9s %9s\n", "frame", "decode", "push", "total");
    FrameTiming total;
    for (size_t i = 0; i < frames.size(); i++) {
        const FrameTiming &t = frames[i];
        std::printf("  %5zu %9.1f %9.1f %9.1f\n", i, t.decode_ms, t.push_ms,
                    t.decode_ms + t.push_ms);
        total.decode_ms += t.decode_ms;
        total.push_ms += t.push_ms;
    }
    std::printf("  %5s %9.1f %9.1f %9.1f\n", "total", total.decode_ms, total.push_ms,
                total.decode_ms + total.push_ms);
    std::printf("  finish:               %9.1f\n", setup.finish_ms);
    std::printf("  decode: FFmpeg (or the image files), both inputs; push: the library, which\n"
                "  keeps the first frames until it has a temporal filter's worth (padding\n"
                "  needs them), then scores those and every later frame as it's pushed;\n"
                "  finish: the frames still kept (short videos) and the JOD\n");

    // The metric alone, without decoding, as metric benchmarks usually time
    // it (timing/benchmark_pytorch.py times the official this way): every
    // push and the finish.
    const double metric_ms = total.push_ms + setup.finish_ms;
    std::printf("\n  metric only (push + finish):  %9.1f ms  (%.1f ms per frame)\n\n", metric_ms,
                frames.empty() ? 0.0 : metric_ms / static_cast<double>(frames.size()));
}

// ---- Outputs -------------------------------------------------------------------------

// Writes one Q per line (full float precision). Returns false on error.
bool write_frame_q(const std::string &path, const float *q, int frames) {
    std::ofstream file(path);
    if (!file) {
        std::fprintf(stderr, "error: can't write '%s'\n", path.c_str());
        return false;
    }
    file.precision(9);
    for (int f = 0; f < frames; f++) {
        file << q[f] << '\n';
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
//   version (as --metric), test, reference, fps (0 for images),
//   band_frequencies: each band's peak frequency in cycles/degree, the
//     baseband last,
//   channels: the channel names (A-sust, RG, YV, A-trans; images have 3),
//   q_per_ch[frame][channel][band]: Q of each band and channel (the
//     official's stats["Q_per_ch"], before the channel and baseband weights),
//   jod_a, jod_exp, ch_chrom_w, ch_trans_w, baseband_weight (4 values): the
//     version's numbers that cvvdp_halide/plot.py needs to turn Q into
//     JODs, as the official's export_distogram does.
// Returns false (after printing why) if it can't be written.
bool write_distogram(const std::string &path, const Options &options, const cvvdp_distogram &d,
                     double fps) {
    std::ofstream file(path);
    if (!file) {
        std::fprintf(stderr, "error: can't write '%s'\n", path.c_str());
        return false;
    }
    cvvdp_config defaults;
    cvvdp_config_init(&defaults);
    file.precision(9);
    const char *channel_names[4] = {"A-sust", "RG", "YV", "A-trans"};
    file << "{\n  \"version\": "
         << json_string(options.metric.empty() ? defaults.version : options.metric) << ",\n"
         << "  \"test\": " << json_string(options.test_path) << ",\n"
         << "  \"reference\": " << json_string(options.ref_path) << ",\n"
         << "  \"fps\": " << fps << ",\n  \"band_frequencies\": [";
    for (int b = 0; b < d.bands; b++) {
        file << (b ? ", " : "") << d.band_frequencies[b];
    }
    file << "],\n  \"channels\": [";
    for (int c = 0; c < d.channels; c++) {
        file << (c ? ", " : "") << json_string(channel_names[c]);
    }
    file << "],\n  \"q_per_ch\": [";
    for (int f = 0; f < d.frames; f++) {
        file << (f ? ",\n    [" : "\n    [");
        for (int c = 0; c < d.channels; c++) {
            file << (c ? ", [" : "[");
            for (int b = 0; b < d.bands; b++) {
                file << (b ? ", " : "") << d.q[(f * d.channels + c) * d.bands + b];
            }
            file << "]";
        }
        file << "]";
    }
    // The weights are float32 in the model: printed as floats, as before.
    file << "\n  ],\n  \"jod_a\": " << static_cast<float>(d.jod_a) << ",\n"
         << "  \"jod_exp\": " << static_cast<float>(d.jod_exp) << ",\n"
         << "  \"ch_chrom_w\": " << static_cast<float>(d.ch_chrom_w) << ",\n"
         << "  \"ch_trans_w\": " << static_cast<float>(d.ch_trans_w)
         << ",\n  \"baseband_weight\": [";
    for (int c = 0; c < 4; c++) {
        file << (c ? ", " : "") << static_cast<float>(d.baseband_weight[c]);
    }
    file << "]\n}\n";
    return static_cast<bool>(file);
}

// --heatmap: where the heatmap frames the library gives back go. A video's
// go into <test name>_heatmap.mp4, opened when the first one arrives; a
// one-frame comparison's (an image, scored after finish) into
// <test name>_heatmap.png, as the official does.
class HeatmapOutput {
public:
    HeatmapOutput(const Options &options, double fps) : options_(options), fps_(fps) {}

    // Receives and writes every heatmap frame that's ready. `finished`: after
    // cvvdp_session_finish; `frames`: how many frame pairs were pushed.
    // Returns false (after printing why) on error.
    bool receive(cvvdp_session *session, bool finished, int frames) {
        if (options_.heatmap == CVVDP_HEATMAP_NONE) {
            return true;
        }
        cvvdp_heatmap_frame frame;
        cvvdp_status status;
        while ((status = cvvdp_receive_heatmap_frame(session, &frame)) == CVVDP_OK) {
            // The frame as an interleaved RGB buffer (no copy).
            const halide_dimension_t shape[3] = {
                {0, frame.width, 3}, {0, frame.height, static_cast<int32_t>(frame.stride)}, {0, 3, 1}};
            Halide::Runtime::Buffer<uint8_t, 3> rgb(const_cast<uint8_t *>(frame.rgb), 3, shape);
            if (finished && frames == 1) {
                const std::optional<std::string> path = output_path(options_, "_heatmap.png");
                // (save takes the image first, unlike load.)
                if (!path || !Halide::Tools::save(rgb, *path)) {
                    std::fprintf(stderr, "error: could not save the heatmap\n");
                    return false;
                }
                path_ = *path;
                continue;
            }
            if (!video_) {
                const std::optional<std::string> path = output_path(options_, "_heatmap.mp4");
                if (!path) {
                    return false;
                }
                path_ = *path;
                video_ = VideoWriter::open(path_, frame.width, frame.height, fps_);
                if (!video_) {
                    return false;
                }
            }
            if (!video_->write_frame(rgb)) {
                return false;
            }
        }
        if (status != CVVDP_AGAIN && status != CVVDP_END) {
            print_library_error();
            return false;
        }
        return true;
    }

    // After the last frame: closes the video and says where the heatmap is.
    bool close() {
        if (video_ && !video_->close()) {
            return false;
        }
        if (!path_.empty()) {
            info("Heatmap: %s\n", path_.c_str());
        }
        return true;
    }

private:
    const Options &options_;
    double fps_;
    std::optional<VideoWriter> video_;
    std::string path_;
};

// --metric dm-preview (and the other names in kPreviewMetrics): writes each
// frame pair's display-model preview the library gives back (linear BT.709
// RGB, cd/m^2) as OpenEXR, named as pycvvdp's dm-preview names them:
// <output_dir>/<test name>-test.exr and <test name>-reference.exr, with the
// frame number for a video of more than one frame
// (<test name>-0000-test.exr, ...). The -sbs names put both into the -test
// file: the reference below the test, or to its right if the frame is
// taller than wide, as pycvvdp concatenates them.
class PreviewOutput {
public:
    PreviewOutput(const Options &options, bool video) : options_(options), video_(video) {
        const std::string &name = options.preview;
        side_by_side_ = name.size() >= 4 && name.compare(name.size() - 4, 4, "-sbs") == 0;
    }

    // Receives and writes every preview frame that's ready. Returns false
    // (after printing why) on error.
    bool receive(cvvdp_session *session) {
        if (options_.preview.empty()) {
            return true;
        }
        cvvdp_preview_frame frame;
        cvvdp_status status;
        while ((status = cvvdp_receive_preview_frame(session, &frame)) == CVVDP_OK) {
            if (!write(frame)) {
                return false;
            }
        }
        if (status != CVVDP_AGAIN && status != CVVDP_END) {
            print_library_error();
            return false;
        }
        return true;
    }

    // After the last frame: a one-frame video's files lose their frame
    // number (as pycvvdp names them, which counts the frames first); then
    // says what was written.
    bool close() {
        if (options_.preview.empty() || first_.empty()) {
            return true;
        }
        if (video_ && frames_ == 1) {
            for (std::string &path : first_) {
                // "<test>-0000-test.exr" -> "<test>-test.exr" (the last "-0000-").
                std::string renamed = path;
                renamed.erase(renamed.rfind("-0000-"), 5);
                std::error_code error;
                std::filesystem::rename(path, renamed, error);
                if (error) {
                    std::fprintf(stderr, "error: could not rename '%s': %s\n", path.c_str(),
                                 error.message().c_str());
                    return false;
                }
                path = renamed;
            }
        }
        if (frames_ == 1) {
            info("Display-model preview: %s%s%s\n", first_.front().c_str(),
                 first_.size() > 1 ? " and " : "", first_.size() > 1 ? first_.back().c_str() : "");
        } else {
            info("Display-model preview: %d frames, %s ... %s\n", frames_, first_.front().c_str(),
                 last_.c_str());
        }
        return true;
    }

private:
    bool write(const cvvdp_preview_frame &frame) {
        // pycvvdp's dm-preview writes a video as an HDR video; say once that
        // this one doesn't.
        if (video_ && frames_ == 0 && options_.preview.find("-exr") == std::string::npos &&
            !g_quiet) {
            std::fprintf(stderr, "note: --metric %s writes OpenEXR frames here (as dm-preview-exr"
                         "%s), not an HDR video as pycvvdp does\n", options_.preview.c_str(),
                         side_by_side_ ? "-sbs" : "");
        }
        char number[32] = "";
        if (video_) {
            std::snprintf(number, sizeof(number), "-%04d", frame.frame);
        }
        const std::optional<std::string> test_path =
            output_path(options_, std::string(number) + "-test.exr");
        if (!test_path) {
            return false;
        }
        std::vector<std::string> written = {*test_path};
        bool ok = true;
        if (side_by_side_) {
            // One image: the reference after the test along the frame's
            // shorter side.
            const bool beside = frame.width < frame.height;
            const int width = beside ? 2 * frame.width : frame.width;
            const int height = beside ? frame.height : 2 * frame.height;
            std::vector<float> both(static_cast<size_t>(width) * height * 3);
            const size_t row_floats = static_cast<size_t>(frame.width) * 3;
            for (int y = 0; y < frame.height; y++) {
                const float *test_row = reinterpret_cast<const float *>(
                    reinterpret_cast<const char *>(frame.test) + y * frame.stride);
                const float *ref_row = reinterpret_cast<const float *>(
                    reinterpret_cast<const char *>(frame.ref) + y * frame.stride);
                float *test_out = both.data() + static_cast<size_t>(y) * width * 3;
                float *ref_out = beside ? test_out + row_floats
                                        : both.data() + static_cast<size_t>(y + frame.height) * width * 3;
                std::copy(test_row, test_row + row_floats, test_out);
                std::copy(ref_row, ref_row + row_floats, ref_out);
            }
            ok = save_exr(*test_path, width, height, both.data(),
                          static_cast<ptrdiff_t>(width) * 3 * sizeof(float));
        } else {
            const std::optional<std::string> ref_path =
                output_path(options_, std::string(number) + "-reference.exr");
            ok = ref_path && save_exr(*test_path, frame.width, frame.height, frame.test, frame.stride) &&
                 save_exr(*ref_path, frame.width, frame.height, frame.ref, frame.stride);
            if (ref_path) {
                written.push_back(*ref_path);
            }
        }
        if (frames_ == 0) {
            first_ = written;
        }
        last_ = written.back();
        frames_++;
        return ok;
    }

    const Options &options_;
    bool video_;
    bool side_by_side_ = false;
    int frames_ = 0;
    std::vector<std::string> first_;  // the first frame's file(s), for close()
    std::string last_;                // the last file written
};

// ---- One comparison through the library --------------------------------------------

// Closes a session when it goes out of scope.
struct SessionCloser {
    void operator()(cvvdp_session *session) const { cvvdp_session_close(session); }
};

// Scores one pair: opens a session for test_format and ref_format, pushes
// every frame pair `next` gives (until End), and writes the heatmap,
// --frame-q and distogram (or, for --metric dm-preview, the preview files).
// Returns the JOD (0 for a preview), or nullopt (after printing why).
std::optional<double> score(const Options &options, const cvvdp_format &test_format,
                            const cvvdp_format &ref_format,
                            const std::function<PairStatus(FramePair &)> &next) {
    cvvdp_display_model display;
    std::vector<const char *> paths;
    const cvvdp_config config = make_config(options, display, paths);
    SetupTiming setup;
    Clock::time_point start = Clock::now();
    const std::unique_ptr<cvvdp_session, SessionCloser> session(
        cvvdp_session_open(&config, &test_format, &ref_format));
    setup.open_ms = ms_since(start);
    if (!session) {
        print_library_error();
        return std::nullopt;
    }
    // Where it runs and the model, in the official's format, e.g.
    //   Device: cuda:0
    //   ColorVideoVDP v0.6.0, 75.4 [pix/deg], Lpeak=200, Lblack=0.5979 [cd/m^2], (standard_4k)
    const std::string session_info = cvvdp_session_info(session.get());
    info("Device: %s\n", cvvdp_session_device(session.get()));
    info("%s", session_info.substr(0, session_info.find('\n') + 1).c_str());

    // Each frame pair, pushed as it's decoded; the heatmap frames written as
    // they come back.
    HeatmapOutput heatmap(options, test_format.fps);
    PreviewOutput preview(options, test_format.fps > 0.0);
    std::vector<FrameTiming> timings;
    int frames = 0;
    FramePair pair;
    while (true) {
        FrameTiming timing;
        start = Clock::now();
        const PairStatus status = next(pair);
        if (status == PairStatus::Error) {
            return std::nullopt;
        }
        if (status == PairStatus::End) {
            break;
        }
        timing.decode_ms = ms_since(start);
        const cvvdp_frame test = library_frame(pair.test);
        const cvvdp_frame ref = library_frame(pair.ref);
        start = Clock::now();
        if (cvvdp_push_frame(session.get(), &test, &ref) != CVVDP_OK) {
            print_library_error();
            return std::nullopt;
        }
        timing.push_ms = ms_since(start);
        timings.push_back(timing);
        frames++;
        if (!heatmap.receive(session.get(), false, frames) || !preview.receive(session.get())) {
            return std::nullopt;
        }
    }
    pair = FramePair();
    if (frames == 0) {
        std::fprintf(stderr, "error: the videos have no frames\n");
        return std::nullopt;
    }
    start = Clock::now();
    const double jod = cvvdp_session_finish(session.get());
    setup.finish_ms = ms_since(start);
    if (std::isnan(jod)) {
        print_library_error();
        return std::nullopt;
    }
    if (!heatmap.receive(session.get(), true, frames) || !heatmap.close() ||
        !preview.receive(session.get()) || !preview.close()) {
        return std::nullopt;
    }
    // The rest of the library's description (after finish, it also says if
    // the pair was scored as an image).
    const std::string details = cvvdp_session_info(session.get());
    detail("%s", details.substr(details.find('\n') + 1).c_str());
    detail("Frames: %d\n", frames);

    const float *q = nullptr;
    int q_frames = 0;
    if (!options.frame_q_path.empty() &&
        (cvvdp_session_frame_q(session.get(), &q, &q_frames) != CVVDP_OK ||
         !write_frame_q(options.frame_q_path, q, q_frames))) {
        return std::nullopt;
    }
    if (options.distogram) {
        cvvdp_distogram distogram;
        if (cvvdp_session_distogram(session.get(), &distogram) != CVVDP_OK) {
            print_library_error();
            return std::nullopt;
        }
        const std::optional<std::string> path = output_path(options, "_distogram.json");
        if (!path || !write_distogram(*path, options, distogram, frames == 1 ? 0.0 : test_format.fps)) {
            return std::nullopt;
        }
        info("Distogram data: %s\n", path->c_str());
    }
    if (options.verbose && test_format.fps > 0.0) {
        print_timing(setup, timings);
    }
    return jod;
}

// ---- Images ----------------------------------------------------------------------

// A single image pair: loads both (8- or 16-bit RGB, or float32 RGB from
// OpenEXR) and scores them as a one-frame session, on the CPU. nullopt on
// error.
std::optional<double> run_images(const Options &options) {
    if (options.frames) {
        std::fprintf(stderr, "warning: --frames only works with image sequences\n");
    }
    std::optional<Halide::Runtime::Buffer<void, 3>> test = load_rgb_image(options.test_path);
    std::optional<Halide::Runtime::Buffer<void, 3>> ref = load_rgb_image(options.ref_path);
    if (!test || !ref) {
        return std::nullopt;
    }
    const ImageSamples test_samples = image_samples(*test);
    const ImageSamples ref_samples = image_samples(*ref);
    const char *test_kind = test_samples.is_float ? " float" : "";
    const char *ref_kind = ref_samples.is_float ? " float" : "";
    // Their size, or both sizes if they differ (--full-screen-resize).
    std::string size = std::to_string(test->width()) + "x" + std::to_string(test->height());
    if (ref->width() != test->width() || ref->height() != test->height()) {
        size += " against " + std::to_string(ref->width()) + "x" + std::to_string(ref->height());
    }
    if (test_samples.bit_depth == ref_samples.bit_depth &&
        test_samples.is_float == ref_samples.is_float) {
        detail("Images: %s, %d-bit%s\n", size.c_str(), test_samples.bit_depth, test_kind);
    } else {
        detail("Images: %s, test %d-bit%s, reference %d-bit%s\n", size.c_str(),
               test_samples.bit_depth, test_kind, ref_samples.bit_depth, ref_kind);
    }
    // One frame each, interleaved RGB (as the library takes it), fps 0.
    FramePair images;
    images.test.is_rgb = true;
    images.test.rgb = interleaved_copy(*test);
    images.ref.is_rgb = true;
    images.ref.rgb = interleaved_copy(*ref);
    const cvvdp_format test_format = {
        test->width(), test->height(), 0.0, CVVDP_RGB, test_samples.bit_depth, CVVDP_BT709,
        test_samples.is_float ? CVVDP_SAMPLES_FLOAT : CVVDP_SAMPLES_UINT,
        CVVDP_RANGE_LIMITED};  // range: unused for RGB
    const cvvdp_format ref_format = {
        ref->width(), ref->height(), 0.0, CVVDP_RGB, ref_samples.bit_depth, CVVDP_BT709,
        ref_samples.is_float ? CVVDP_SAMPLES_FLOAT : CVVDP_SAMPLES_UINT,
        CVVDP_RANGE_LIMITED};  // range: unused for RGB
    bool given = false;
    return score(options, test_format, ref_format, [&](FramePair &pair) {
        if (given) {
            return PairStatus::End;
        }
        given = true;
        pair = std::move(images);
        return PairStatus::Frame;
    });
}

// ---- Videos ----------------------------------------------------------------------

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

// A video pair: test and reference can be any mix of videos (Y'CbCr or
// R'G'B') and image sequences, of the same size (or of any sizes, with
// --full-screen-resize). Returns the JOD, or nullopt on error.
std::optional<double> run_videos(const Options &options) {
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
    if (!test || !ref) {
        return std::nullopt;
    }
    const std::string test_description = describe_source(*test);
    const std::string ref_description = describe_source(*ref);
    detail("Video: %s\n", test_description.c_str());
    if (ref_description != test_description) {
        detail("Reference: %s\n", ref_description.c_str());
    }
    // The rates: the videos' own, or --fps for both (so they needn't match
    // then); with --temp-resample, frames are compared at a common rate.
    // Like the official without --temp-resample, the rates must be exactly
    // equal.
    const double test_fps = options.fps ? *options.fps : test->frames_per_second();
    const double ref_fps = options.fps ? *options.fps : ref->frames_per_second();
    std::optional<double> resample_fps;
    if (resample) {
        const double rate = cvvdp_get_resample_rate(test_fps, ref_fps, *options.temp_resample_max_fps);
        if (rate == 0.0) {
            std::fprintf(stderr, "error: --temp-resample's limit (%g fps) is below the test (%g "
                         "fps) or reference (%g fps) rate; pass a larger one, e.g. "
                         "--temp-resample %g\n", *options.temp_resample_max_fps, test_fps, ref_fps,
                         std::max(test_fps, ref_fps));
            return std::nullopt;
        }
        resample_fps = rate;
        detail("Resampled: test %g fps, reference %g fps, compared at %g fps\n", test_fps, ref_fps,
               rate);
    } else if (test_fps != ref_fps) {
        std::fprintf(stderr, "error: test is %g fps but reference is %g fps (--temp-resample "
                     "compares them at a common rate)\n", test_fps, ref_fps);
        return std::nullopt;
    } else if (options.fps) {
        detail("Frame rate: %g fps (--fps)\n", test_fps);
    }
    const double fps = resample_fps ? *resample_fps : test_fps;

    PairSource source(*test, *ref, test_fps, ref_fps, resample_fps);
    return score(options, source_format(*test, fps), source_format(*ref, fps),
                 [&source](FramePair &pair) { return source.next(pair); });
}

// ---- Commands ----------------------------------------------------------------------

// Compares options.test_path with options.ref_path and prints the JOD.
// Returns the JOD, or nullopt on error (after printing why).
std::optional<double> run_pair(const Options &options) {
    // Two single images: the image path. Anything else (videos, image
    // sequences, in any mix): the video path, which says if a single image
    // was paired with a video.
    const bool test_is_image =
        is_image_path(options.test_path) && !is_image_sequence_path(options.test_path);
    const bool ref_is_image =
        is_image_path(options.ref_path) && !is_image_sequence_path(options.ref_path);
    detail("%s vs %s\n", options.test_path.c_str(), options.ref_path.c_str());

    const Clock::time_point start = Clock::now();
    const std::optional<double> jod = test_is_image && ref_is_image
                                          ? run_images(options)
                                          : run_videos(options);
    if (!jod) {
        return std::nullopt;
    }
    const double elapsed_ms = ms_since(start);
    if (!options.preview.empty()) {
        // A display-model preview: no JOD (PreviewOutput said what it wrote).
    } else if (g_quiet) {
        std::printf("%.4f\n", *jod);  // the official's --quiet format
    } else {
        std::printf("JOD: %.6f\n", *jod);
    }
    info("Time: %.3f ms\n", elapsed_ms);
    return jod;
}

// Runs one command line's pairs (and -d ?, --device ?). Writes --result's
// CSV as the official: a header "test, reference, cvvdp", then a row per
// pair. Returns the exit code: 0, or 1 if any pair failed.
int run_command(Options options) {
    if (options.list_displays) {
        const char *names = cvvdp_displays(config_path_list(options).data());
        if (cvvdp_last_status() != CVVDP_OK) {
            std::fprintf(stderr, "error: %s\n", cvvdp_last_error());
            return 1;
        }
        std::printf("Displays: %s\n", names);
        return 0;
    }
    if (options.list_devices) {
        std::printf("Devices: %s\n", cvvdp_devices());
        return 0;
    }
    if (options.show_version) {
        // CVVDP_VERSION: this program's release (cvvdp.h when it was built);
        // the library's is the loaded one's. cvvdp_versions() lists the
        // default first.
        std::printf("cvvdp-halide %s\nlibrary: %s (%s)\nColorVideoVDP versions: %s (the first "
                    "is the default)\n", CVVDP_VERSION, cvvdp_library_version(),
                    cvvdp_library_path(), cvvdp_versions());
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
        const std::optional<double> jod = run_pair(options);
        if (!jod) {
            exit_code = 1;
            continue;
        }
        if (csv.is_open()) {
            // As a float, as before (the JOD is computed in float32).
            csv << options.test_path << ", " << options.ref_path << ", "
                << static_cast<float>(*jod) << "\n";
        }
    }
    return exit_code;
}

// Warns (once, on stderr) if the library loaded isn't the release this
// program was built with: e.g. an older copy found first on the library
// search path (LD_LIBRARY_PATH, PATH), which can give wrong results or crash.
void warn_if_library_differs() {
    if (std::strcmp(cvvdp_library_version(), CVVDP_VERSION) != 0) {
        std::fprintf(stderr, "warning: cvvdp-halide %s is using the library of release %s, "
                     "from '%s'. Use the library built with this program: remove or update that "
                     "copy, or check LD_LIBRARY_PATH (Linux) or PATH (Windows).\n",
                     CVVDP_VERSION, cvvdp_library_version(), cvvdp_library_path());
    }
}

}  // namespace

int main(int argc, char **argv) {
    warn_if_library_differs();
    const std::vector<std::string> args(argv + 1, argv + argc);
    const std::optional<Options> options = parse_args(args);
    if (!options) {
        return 2;
    }
    if (!options->interactive) {
        return run_command(*options);
    }
    // -i: each line of the input is a command line of its own (the program
    // starts once, and the library keeps the GPU set up between lines). Runs
    // until the input ends. Each (non-empty) line ends with "#done <code>" on
    // stdout, its exit code (0, 1 if a pair failed, 2 for bad arguments), so
    // a program driving this one (e.g. python/cvvdp_halide/cli_metric.py)
    // knows the line is finished, even when it failed and printed nothing
    // but errors on stderr.
    int exit_code = 0;
    std::string line;
    while (std::getline(std::cin, line)) {
        const std::vector<std::string> line_args = split_command_line(line);
        if (line_args.empty()) {
            continue;
        }
        int line_exit_code = 0;
        const std::optional<Options> line_options = parse_args(line_args);
        if (!line_options) {
            line_exit_code = 2;
        } else if (line_options->interactive) {
            std::fprintf(stderr, "warning: -i inside interactive mode is ignored\n");
        } else {
            line_exit_code = run_command(*line_options);
        }
        exit_code = std::max(exit_code, line_exit_code);
        std::fflush(stderr);
        std::printf("#done %d\n", line_exit_code);
        std::fflush(stdout);
    }
    return exit_code;
}
