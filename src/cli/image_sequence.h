// ImageSequence: a video given as numbered image files, as the official
// ColorVideoVDP takes them (video_source_image_frames): a file name with a
// C-style frame number, e.g. "frames/test_%04d.png", and a frame rate
// (--fps, required). Frames are read from 0, or the frames --frames picks
// (see FrameRange), until the first missing file. Each frame is an 8- or
// 16-bit RGB image (PNG, JPEG) or a float RGB one (OpenEXR, read as float32),
// loaded when it's read and handed out as interleaved R'G'B'.
//
// Also the image helpers the single-image path shares.

#pragma once

#include "HalideBuffer.h"

#include <optional>
#include <string>

#include "video_reader.h"  // FrameSource, VideoFrame

// True if `path` names an image file (by extension: .png, .jpg, .jpeg, .exr).
bool is_image_path(const std::string &path);

// True if `path` is an image file name with a frame number pattern (%d,
// %04d, ...): an image sequence.
bool is_image_sequence_path(const std::string &path);

// Loads an RGB image: 8- or 16-bit (PNG, JPEG), or float32 (OpenEXR: its R,
// G and B channels, half or float, as float32; linear values, as the official
// reads them with pyexr). Returns nullopt (after printing why) if it can't be
// loaded or isn't RGB.
std::optional<Halide::Runtime::Buffer<void, 3>> load_rgb_image(const std::string &path);

// Saves interleaved float32 RGB (width x height pixels, `stride` bytes from
// one row to the next) as an OpenEXR image with float R, G and B channels
// (PIZ compression, as pyexr writes them). Returns false (after printing why)
// if it can't be written.
bool save_exr(const std::string &path, int width, int height, const float *rgb, ptrdiff_t stride);

// What a loaded image's samples are: 8, 16 or 32 bits, and whether they're
// floats (OpenEXR) or unsigned integers.
struct ImageSamples {
    int bit_depth = 8;
    bool is_float = false;
};
ImageSamples image_samples(const Halide::Runtime::Buffer<void, 3> &image);

// An interleaved copy (RGBRGB...) of an image, as the RGB colour pipeline
// takes it. (Halide's loader gives separate R, G and B planes.)
Halide::Runtime::Buffer<void, 3> interleaved_copy(const Halide::Runtime::Buffer<void, 3> &image);

// Which frames of a sequence to read (--frames first:step:last, as the
// official): first, first + step, first + 2 * step, ... up to last
// (included), stopping at the first missing file. The default is the
// official's when --frames isn't given: 0, 1, 2, ... 9999.
struct FrameRange {
    int first = 0;
    int step = 1;
    int last = 9999;
};

class ImageSequence : public FrameSource {
public:
    // Opens the sequence `pattern` (see is_image_sequence_path) at `fps`
    // frames per second: counts its frames in `range` and loads the first
    // (for the size and bit depth). Returns nullopt (after printing why) if
    // the range's first frame is missing or can't be loaded.
    static std::optional<ImageSequence> open(const std::string &pattern, double fps,
                                             const FrameRange &range);

    int width() const override { return width_; }
    int height() const override { return height_; }
    double frames_per_second() const override { return fps_; }
    int bit_depth() const override { return samples_.bit_depth; }
    bool is_float() const override { return samples_.is_float; }
    bool is_rgb() const override { return true; }
    ChromaSubsampling chroma_subsampling() const override { return ChromaSubsampling::Yuv444; }
    ColorMatrix color_matrix() const override { return ColorMatrix::Bt709; }
    int frame_count() const { return frame_count_; }

    Status next_frame(VideoFrame &frame) override;

private:
    ImageSequence() = default;

    // The file name of frame number `number` (the number in the file name).
    std::string file_name(int number) const;
    // The frame number of the sequence's frame `index` (0 = the range's first).
    int frame_number(int index) const { return range_.first + index * range_.step; }

    std::string prefix_;  // the pattern before and after the frame number
    std::string suffix_;
    int digits_ = 0;      // the number's minimum width (%04d: 4; %d: 0)
    char pad_ = '0';      // what it's padded with: %04d '0', %4d ' '
    FrameRange range_;
    int frame_count_ = 0;
    int next_ = 0;        // the index of the next frame to read
    int width_ = 0;
    int height_ = 0;
    double fps_ = 0.0;
    ImageSamples samples_;  // the first frame's
    // The first frame, loaded by open(), handed out by the first next_frame().
    Halide::Runtime::Buffer<void, 3> first_;
};
