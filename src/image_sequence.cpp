#include "image_sequence.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <regex>

#include "halide_image_io.h"

namespace {

// The official's frame number pattern (convert_c2python_format_str): % then
// optional digits then d, e.g. %d, %4d, %04d.
const std::regex kFrameNumber("%(\\d)*d");

template<typename T>
Halide::Runtime::Buffer<T, 3> interleaved_copy_of(const Halide::Runtime::Buffer<void, 3> &image) {
    Halide::Runtime::Buffer<T, 3> out =
        Halide::Runtime::Buffer<T, 3>::make_interleaved(image.width(), image.height(), 3);
    out.copy_from(image.template as<T>());
    return out;
}

}  // namespace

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

bool is_image_sequence_path(const std::string &path) {
    return is_image_path(path) && std::regex_search(path, kFrameNumber);
}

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

Halide::Runtime::Buffer<void, 3> interleaved_copy(const Halide::Runtime::Buffer<void, 3> &image) {
    Halide::Runtime::Buffer<void, 3> out;
    if (image.type() == halide_type_of<uint16_t>()) {
        out = interleaved_copy_of<uint16_t>(image);
    } else {
        out = interleaved_copy_of<uint8_t>(image);
    }
    // Written on the CPU: a GPU pipeline must upload it.
    out.set_host_dirty();
    return out;
}

std::optional<ImageSequence> ImageSequence::open(const std::string &pattern, double fps,
                                                 const FrameRange &range) {
    std::smatch match;
    if (!std::regex_search(pattern, match, kFrameNumber)) {
        std::fprintf(stderr, "error: '%s' has no frame number (e.g. %%04d)\n", pattern.c_str());
        return std::nullopt;
    }
    ImageSequence sequence;
    sequence.prefix_ = match.prefix().str();
    sequence.suffix_ = match.suffix().str();
    // The number's format: %d, or e.g. %04d (zero-padded to 4 digits) or %4d
    // (space-padded, as the official's Python formatting does it).
    const std::string spec = match.str();
    sequence.digits_ = spec.size() > 2 ? std::stoi(spec.substr(1, spec.size() - 2)) : 0;
    sequence.pad_ = spec.size() > 2 && spec[1] == '0' ? '0' : ' ';
    sequence.fps_ = fps;
    sequence.range_ = range;

    // Count the frames: the range's numbers in order, until a file is missing.
    // (long long: first + count * step can pass the int range for a big step.)
    for (long long number = range.first; number <= range.last; number += range.step) {
        if (!std::filesystem::exists(sequence.file_name(static_cast<int>(number)))) {
            break;
        }
        sequence.frame_count_++;
    }
    if (sequence.frame_count_ == 0) {
        std::fprintf(stderr, "error: no frames found for '%s' (its first frame would be '%s')\n",
                     pattern.c_str(), sequence.file_name(range.first).c_str());
        return std::nullopt;
    }

    // The first frame gives the size and bit depth.
    std::optional<Halide::Runtime::Buffer<void, 3>> first =
        load_rgb_image(sequence.file_name(range.first));
    if (!first) {
        return std::nullopt;
    }
    sequence.width_ = first->width();
    sequence.height_ = first->height();
    sequence.bit_depth_ = first->type() == halide_type_of<uint16_t>() ? 16 : 8;
    sequence.first_ = *first;
    return sequence;
}

std::string ImageSequence::file_name(int number) const {
    // As printf's %0<digits>d or %<digits>d.
    std::string text = std::to_string(number);
    if (static_cast<int>(text.size()) < digits_) {
        text.insert(0, static_cast<size_t>(digits_) - text.size(), pad_);
    }
    return prefix_ + text + suffix_;
}

ImageSequence::Status ImageSequence::next_frame(VideoFrame &frame) {
    if (next_ >= frame_count_) {
        return Status::End;
    }
    const std::string name = file_name(frame_number(next_));
    Halide::Runtime::Buffer<void, 3> image;
    if (next_ == 0) {
        image = first_;
        first_ = Halide::Runtime::Buffer<void, 3>();  // only needed once
    } else {
        std::optional<Halide::Runtime::Buffer<void, 3>> loaded = load_rgb_image(name);
        if (!loaded) {
            return Status::Error;
        }
        image = *loaded;
    }
    // Every frame must match frame 0, which the rest of the program is set
    // up from.
    const int depth = image.type() == halide_type_of<uint16_t>() ? 16 : 8;
    if (image.width() != width_ || image.height() != height_ || depth != bit_depth_) {
        std::fprintf(stderr, "error: '%s' is %dx%d %d-bit, but the sequence's first frame is "
                     "%dx%d %d-bit\n", name.c_str(), image.width(), image.height(), depth, width_,
                     height_, bit_depth_);
        return Status::Error;
    }
    frame = VideoFrame();
    frame.is_rgb = true;
    frame.rgb = interleaved_copy(image);
    next_++;
    return Status::Frame;
}
