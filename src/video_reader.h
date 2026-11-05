// VideoReader: decodes a video file frame by frame with FFmpeg and exposes
// each frame's Y, U and V planes as Halide buffers, without converting them.
// The conversion to RGB happens later (in Halide), the same way the official
// ColorVideoVDP does it, so both see the same pixels.
//
// FFmpeg types are only forward-declared here so that code including this
// header doesn't need FFmpeg's headers; everything FFmpeg-specific lives in
// video_reader.cpp.

#pragma once

#include "HalideBuffer.h"

#include <memory>
#include <optional>
#include <string>

struct AVFormatContext;
struct AVCodecContext;
struct AVPacket;
struct AVFrame;

// How much the U and V planes are scaled down compared with Y.
enum class ChromaSubsampling {
    Yuv420,  // half width, half height
    Yuv422,  // half width, full height
    Yuv444,  // full size
};

// Which YCbCr -> RGB matrix the video uses. Like the official code, anything
// not marked as BT.2020 is treated as BT.709.
enum class ColorMatrix {
    Bt709,
    Bt2020,
};

// One decoded frame. It holds its own reference to FFmpeg's frame data, so it
// stays valid after VideoReader decodes more frames (needed to keep frames
// for padding). Moving it is cheap; the pixels are never copied.
class YuvFrame {
public:
    // The planes as 2D (x, y) buffers pointing into FFmpeg's memory. The
    // element type is uint8 for 8-bit video and uint16 for 10/12/16-bit.
    // U and V are smaller than Y unless the video is 4:4:4.
    Halide::Runtime::Buffer<void, 2> y;
    Halide::Runtime::Buffer<void, 2> u;
    Halide::Runtime::Buffer<void, 2> v;

    // Another YuvFrame for the same decoded frame, sharing its data (no
    // pixels copied), e.g. to use one frame twice (--temp-resample).
    YuvFrame share() const;

private:
    friend class VideoReader;
    struct FrameFreer { void operator()(AVFrame *p) const; };
    std::unique_ptr<AVFrame, FrameFreer> frame_;
};

class VideoReader {
public:
    enum class Status { Frame, End, Error };

    // Opens the best video stream in `path`. Returns nullopt (after printing
    // why) if the file can't be opened, has no decodable video stream, or
    // uses a pixel format that isn't planar YUV.
    static std::optional<VideoReader> open(const std::string &path);

    int width() const { return width_; }
    int height() const { return height_; }
    double frames_per_second() const { return fps_; }
    int bit_depth() const { return bit_depth_; }  // 8, 10, 12 or 16
    ChromaSubsampling chroma_subsampling() const { return chroma_; }
    ColorMatrix color_matrix() const { return matrix_; }

    // Decodes the next frame into `frame`. On Status::End there are no more
    // frames; on Status::Error the reason has been printed.
    Status next_frame(YuvFrame &frame);

private:
    struct FormatCloser { void operator()(AVFormatContext *p) const; };
    struct CodecFreer { void operator()(AVCodecContext *p) const; };
    struct PacketFreer { void operator()(AVPacket *p) const; };
    struct FrameFreer { void operator()(AVFrame *p) const; };

    VideoReader() = default;

    std::string path_;
    std::unique_ptr<AVFormatContext, FormatCloser> format_;
    std::unique_ptr<AVCodecContext, CodecFreer> codec_;
    std::unique_ptr<AVPacket, PacketFreer> packet_;
    std::unique_ptr<AVFrame, FrameFreer> frame_;  // the decoder writes here
    int stream_index_ = -1;
    int width_ = 0;
    int height_ = 0;
    double fps_ = 0.0;
    int bit_depth_ = 8;
    ChromaSubsampling chroma_ = ChromaSubsampling::Yuv420;
    ColorMatrix matrix_ = ColorMatrix::Bt709;
    bool flushing_ = false;  // input exhausted; draining the decoder
};
