// VideoReader: decodes a video file frame by frame with FFmpeg and exposes
// each frame as Halide buffers:
//   - Y'CbCr video: the Y, U and V planes, without converting them. The
//     conversion to RGB happens later (in Halide), the same way the official
//     ColorVideoVDP does it, so both see the same pixels.
//   - R'G'B' video (e.g. FFV1 or PNG-in-MKV with an RGB pixel format): one
//     interleaved RGB buffer, rgb24 (8-bit) or rgb48 (more than 8 bits),
//     converted by FFmpeg's swscale, as the official's --ffmpeg-cc reader
//     does (its default reader rejects RGB video).
//
// FrameSource is what the rest of the program reads frames from: a video
// (VideoReader) or an image sequence (ImageSequence, image_sequence.h).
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
struct SwsContext;

// How much the U and V planes are scaled down compared with Y.
enum class ChromaSubsampling {
    Yuv420,  // half width, half height
    Yuv422,  // half width, full height
    Yuv444,  // full size
};

// Which YCbCr -> RGB matrix the video uses: as marked in the file (BT.601:
// FFmpeg's bt470bg or smpte170m), and BT.709 if it isn't marked. (The
// official reads everything not marked BT.2020 as BT.709.) Other matrices
// are refused when the video is opened.
enum class ColorMatrix {
    Bt709,
    Bt2020,
    Bt601,
};

// One decoded frame: Y'CbCr planes, or interleaved R'G'B'. It holds its own
// reference to the frame's data (FFmpeg's, or the loaded image's), so it
// stays valid after more frames are decoded (needed to keep frames for
// padding). Moving it is cheap; the pixels are never copied.
class VideoFrame {
public:
    // True: the frame is `rgb`; false: it's `y`, `u` and `v`.
    bool is_rgb = false;

    // Y'CbCr: the planes as 2D (x, y) buffers pointing into FFmpeg's memory.
    // The element type is uint8 for 8-bit video and uint16 for 10/12/16-bit.
    // U and V are smaller than Y unless the video is 4:4:4.
    Halide::Runtime::Buffer<void, 2> y;
    Halide::Runtime::Buffer<void, 2> u;
    Halide::Runtime::Buffer<void, 2> v;

    // R'G'B': (x, y, channel), interleaved (channel stride 1, x stride 3),
    // uint8 or uint16, as the RGB colour pipeline takes it.
    Halide::Runtime::Buffer<void, 3> rgb;

    // Another VideoFrame for the same decoded frame, sharing its data (no
    // pixels copied), e.g. to use one frame twice (--temp-resample).
    VideoFrame share() const;

private:
    friend class VideoReader;
    struct FrameFreer { void operator()(AVFrame *p) const; };
    // FFmpeg's frame that owns the pixels (video); null when the buffers own
    // them (image sequences).
    std::unique_ptr<AVFrame, FrameFreer> frame_;
};

// Something frames are read from, in order: a video or an image sequence.
class FrameSource {
public:
    enum class Status { Frame, End, Error };

    virtual ~FrameSource() = default;

    virtual int width() const = 0;
    virtual int height() const = 0;
    virtual double frames_per_second() const = 0;
    // The frames' sample bits: 8, 10, 12 or 16. Frames hold uint8 samples
    // for 8, uint16 otherwise. (32 for float frames: see is_float.)
    virtual int bit_depth() const = 0;
    // True: frames hold float32 RGB samples (OpenEXR image sequences).
    virtual bool is_float() const { return false; }
    // True: frames are interleaved R'G'B' (VideoFrame::rgb); false: Y'CbCr
    // planes, described by chroma_subsampling() and color_matrix().
    virtual bool is_rgb() const = 0;
    virtual ChromaSubsampling chroma_subsampling() const = 0;
    virtual ColorMatrix color_matrix() const = 0;
    // Y'CbCr only: true for full-range samples (black 0, white 2^bits - 1),
    // false for limited range (black 16, white 235 at 8 bits).
    virtual bool full_range() const { return false; }

    // Reads the next frame into `frame`. On Status::End there are no more
    // frames; on Status::Error the reason has been printed.
    virtual Status next_frame(VideoFrame &frame) = 0;
};

class VideoReader : public FrameSource {
public:
    // Opens the best video stream in `path`. Returns nullopt (after printing
    // why) if the file can't be opened, has no decodable video stream, or
    // uses a pixel format that's neither planar YUV nor RGB.
    static std::optional<VideoReader> open(const std::string &path);

    int width() const override { return width_; }
    int height() const override { return height_; }
    double frames_per_second() const override { return fps_; }
    int bit_depth() const override { return bit_depth_; }
    bool is_rgb() const override { return rgb_; }
    ChromaSubsampling chroma_subsampling() const override { return chroma_; }
    ColorMatrix color_matrix() const override { return matrix_; }
    bool full_range() const override { return full_range_; }

    Status next_frame(VideoFrame &frame) override;

private:
    struct FormatCloser { void operator()(AVFormatContext *p) const; };
    struct CodecFreer { void operator()(AVCodecContext *p) const; };
    struct PacketFreer { void operator()(AVPacket *p) const; };
    struct FrameFreer { void operator()(AVFrame *p) const; };
    struct ScalerFreer { void operator()(SwsContext *p) const; };

    VideoReader() = default;

    // R'G'B' video: converts the decoded frame to interleaved RGB in `out`.
    Status convert_rgb(VideoFrame &out);

    std::string path_;
    std::unique_ptr<AVFormatContext, FormatCloser> format_;
    std::unique_ptr<AVCodecContext, CodecFreer> codec_;
    std::unique_ptr<AVPacket, PacketFreer> packet_;
    std::unique_ptr<AVFrame, FrameFreer> frame_;  // the decoder writes here
    std::unique_ptr<SwsContext, ScalerFreer> scaler_;  // R'G'B' video only
    int stream_index_ = -1;
    int width_ = 0;
    int height_ = 0;
    double fps_ = 0.0;
    int bit_depth_ = 8;
    bool rgb_ = false;
    int source_format_ = -1;  // the decoder's AVPixelFormat (checked every frame)
    ChromaSubsampling chroma_ = ChromaSubsampling::Yuv420;
    ColorMatrix matrix_ = ColorMatrix::Bt709;
    bool full_range_ = false;
    bool flushing_ = false;  // input exhausted; draining the decoder
};
