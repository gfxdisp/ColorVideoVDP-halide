// VideoWriter: encodes 8-bit RGB frames into an MPEG-4 video (the --heatmap
// video), converted as the official writer (pycvvdp/video_writer.py, SDR
// mode) does: RGB -> Y'CbCr 4:2:0 with the BT.709 matrix, limited range,
// tagged BT.709 primaries and sRGB transfer.
//
// The encoder is FFmpeg's own MPEG-4 Part 2 encoder ("mpeg4"), not H.264 with
// libx264 as the official uses: it's part of every FFmpeg build and LGPL like
// the rest of FFmpeg, whereas libx264 is GPL and makes the whole FFmpeg
// build GPL. It runs at a fixed quality (kQscale) high enough that the
// compression doesn't hide detail.
//
// 4:2:0 needs an even width and height: an odd-sized frame gets its last
// column and/or row repeated, so the video is 1 pixel wider/taller.
//
// FFmpeg types are only forward-declared, as in video_reader.h.

#pragma once

#include "HalideBuffer.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

struct AVFormatContext;
struct AVCodecContext;
struct AVFrame;
struct AVPacket;
struct AVStream;
struct SwsContext;

class VideoWriter {
public:
    // Creates `path` (the container from its extension, e.g. .mp4) for
    // width x height frames at `fps`. Returns nullopt (after printing why) if
    // it can't, e.g. FFmpeg was built without its mpeg4 encoder.
    static std::optional<VideoWriter> open(const std::string &path, int width, int height,
                                           double fps);

    // Adds a frame: (x, y, c) 8-bit RGB, width x height x 3, on the CPU (any
    // strides). Returns false (after printing why) on error.
    bool write_frame(const Halide::Runtime::Buffer<uint8_t, 3> &rgb);

    // Finishes the file (encodes the frames still buffered, writes the
    // index). Returns false (after printing why) on error. The destructor
    // calls it if it wasn't called.
    bool close();

    VideoWriter(VideoWriter &&) = default;
    VideoWriter &operator=(VideoWriter &&) = default;
    ~VideoWriter();

private:
    struct FormatCloser { void operator()(AVFormatContext *p) const; };
    struct CodecFreer { void operator()(AVCodecContext *p) const; };
    struct FrameFreer { void operator()(AVFrame *p) const; };
    struct PacketFreer { void operator()(AVPacket *p) const; };
    struct ScalerFreer { void operator()(SwsContext *p) const; };

    VideoWriter() = default;

    // Sends `frame` (nullptr: flush) to the encoder and writes every packet
    // it returns.
    bool encode(AVFrame *frame);

    std::string path_;
    std::unique_ptr<AVFormatContext, FormatCloser> format_;
    std::unique_ptr<AVCodecContext, CodecFreer> codec_;
    std::unique_ptr<AVFrame, FrameFreer> frame_;     // Y'CbCr, given to the encoder
    std::unique_ptr<AVPacket, PacketFreer> packet_;
    std::unique_ptr<SwsContext, ScalerFreer> scaler_;
    AVStream *stream_ = nullptr;  // owned by format_
    int width_ = 0;               // the frames'
    int height_ = 0;
    int coded_width_ = 0;         // rounded up to even
    int coded_height_ = 0;
    std::vector<uint8_t> rgb_;    // the frame as packed RGB at the coded size
    int64_t next_pts_ = 0;
    bool open_ = false;           // header written, not closed yet
};
