#include "video_reader.h"

#include <cstdio>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/pixdesc.h>
}

namespace {

std::string av_error_string(int err) {
    char buf[AV_ERROR_MAX_STRING_SIZE] = {};
    av_strerror(err, buf, sizeof(buf));
    return buf;
}

// What we need to know about a pixel format to read its planes.
struct PlanarYuvLayout {
    int bit_depth;  // 8..16
    ChromaSubsampling chroma;
};

// Checks that `format` is planar YUV that we can read directly: three
// separate planes (Y, U, V) in that order, one 8-bit or little-endian 16-bit
// sample per pixel, and 4:2:0, 4:2:2 or 4:4:4 subsampling. That covers
// yuv420p, yuv422p, yuv444p and their 10/12/16-bit versions (yuv420p10le,
// ...), which is what software decoders produce for almost all video.
// Prints why and returns nullopt for anything else.
std::optional<PlanarYuvLayout> planar_yuv_layout(AVPixelFormat format, const std::string &path) {
    const AVPixFmtDescriptor *desc = av_pix_fmt_desc_get(format);
    const char *name = desc != nullptr ? desc->name : "unknown";
    // The yuvj* formats are full-range ("JPEG") YUV. The official
    // ColorVideoVDP rejects them too, since it assumes limited range.
    const bool full_range = format == AV_PIX_FMT_YUVJ420P || format == AV_PIX_FMT_YUVJ422P ||
                            format == AV_PIX_FMT_YUVJ444P;
    const bool planar_yuv = desc != nullptr && !full_range && desc->nb_components == 3 &&
                            (desc->flags & AV_PIX_FMT_FLAG_PLANAR) &&
                            !(desc->flags & (AV_PIX_FMT_FLAG_RGB | AV_PIX_FMT_FLAG_PAL |
                                             AV_PIX_FMT_FLAG_HWACCEL | AV_PIX_FMT_FLAG_BE));
    if (planar_yuv) {
        const int depth = desc->comp[0].depth;
        const int bytes = depth > 8 ? 2 : 1;
        bool simple_planes = depth <= 16;
        for (int c = 0; c < 3; c++) {
            const AVComponentDescriptor &comp = desc->comp[c];
            simple_planes = simple_planes && comp.plane == c && comp.depth == depth &&
                            comp.step == bytes && comp.shift == 0 && comp.offset == 0;
        }
        if (simple_planes) {
            if (desc->log2_chroma_w == 1 && desc->log2_chroma_h == 1) {
                return PlanarYuvLayout{depth, ChromaSubsampling::Yuv420};
            }
            if (desc->log2_chroma_w == 1 && desc->log2_chroma_h == 0) {
                return PlanarYuvLayout{depth, ChromaSubsampling::Yuv422};
            }
            if (desc->log2_chroma_w == 0 && desc->log2_chroma_h == 0) {
                return PlanarYuvLayout{depth, ChromaSubsampling::Yuv444};
            }
        }
    }
    std::fprintf(stderr,
                 "error: '%s' uses pixel format %s; only limited-range planar YUV 4:2:0, 4:2:2 "
                 "or 4:4:4 (8 to 16 bits) is supported\n",
                 path.c_str(), name);
    return std::nullopt;
}

// Describes one plane of `frame` to Halide as a 2D (x, y) buffer. x is
// contiguous; rows are linesize bytes apart (FFmpeg pads rows for alignment).
Halide::Runtime::Buffer<void, 2> plane_buffer(AVFrame *frame, int plane, int width, int height,
                                              int bit_depth) {
    const int bytes_per_sample = bit_depth > 8 ? 2 : 1;
    const halide_type_t type = bit_depth > 8 ? halide_type_of<uint16_t>() : halide_type_of<uint8_t>();
    const halide_dimension_t shape[2] = {
        {0, width, 1},                                           // min, extent, stride
        {0, height, frame->linesize[plane] / bytes_per_sample},  // stride in samples
    };
    Halide::Runtime::Buffer<void, 2> buffer(type, frame->data[plane], 2, shape);
    // FFmpeg wrote these pixels directly, not through the Buffer, so tell
    // Halide the host copy is new. Otherwise a GPU pipeline would skip
    // uploading it and read stale device memory.
    buffer.set_host_dirty();
    return buffer;
}

}  // namespace

void YuvFrame::FrameFreer::operator()(AVFrame *p) const { av_frame_free(&p); }

YuvFrame YuvFrame::share() const {
    YuvFrame copy;
    // av_frame_clone: a new AVFrame referencing the same data (one more
    // reference); the planes' buffers are views, so copying them copies no
    // pixels either.
    copy.frame_.reset(av_frame_clone(frame_.get()));
    copy.y = y;
    copy.u = u;
    copy.v = v;
    return copy;
}

void VideoReader::FormatCloser::operator()(AVFormatContext *p) const { avformat_close_input(&p); }
void VideoReader::CodecFreer::operator()(AVCodecContext *p) const { avcodec_free_context(&p); }
void VideoReader::PacketFreer::operator()(AVPacket *p) const { av_packet_free(&p); }
void VideoReader::FrameFreer::operator()(AVFrame *p) const { av_frame_free(&p); }

std::optional<VideoReader> VideoReader::open(const std::string &path) {
    av_log_set_level(AV_LOG_ERROR);  // keep FFmpeg's info messages off the console

    VideoReader reader;
    reader.path_ = path;

    AVFormatContext *format = nullptr;
    if (int err = avformat_open_input(&format, path.c_str(), nullptr, nullptr); err < 0) {
        std::fprintf(stderr, "error: could not open '%s': %s\n", path.c_str(),
                     av_error_string(err).c_str());
        return std::nullopt;
    }
    reader.format_.reset(format);

    if (int err = avformat_find_stream_info(format, nullptr); err < 0) {
        std::fprintf(stderr, "error: could not read stream info from '%s': %s\n", path.c_str(),
                     av_error_string(err).c_str());
        return std::nullopt;
    }

    const AVCodec *decoder = nullptr;
    reader.stream_index_ = av_find_best_stream(format, AVMEDIA_TYPE_VIDEO, -1, -1, &decoder, 0);
    if (reader.stream_index_ < 0 || decoder == nullptr) {
        std::fprintf(stderr, "error: no decodable video stream in '%s'\n", path.c_str());
        return std::nullopt;
    }

    reader.codec_.reset(avcodec_alloc_context3(decoder));
    reader.packet_.reset(av_packet_alloc());
    reader.frame_.reset(av_frame_alloc());
    if (!reader.codec_ || !reader.packet_ || !reader.frame_) {
        std::fprintf(stderr, "error: out of memory opening '%s'\n", path.c_str());
        return std::nullopt;
    }

    AVCodecContext *codec = reader.codec_.get();
    const AVStream *stream = format->streams[reader.stream_index_];
    if (int err = avcodec_parameters_to_context(codec, stream->codecpar); err < 0) {
        std::fprintf(stderr, "error: bad codec parameters in '%s': %s\n", path.c_str(),
                     av_error_string(err).c_str());
        return std::nullopt;
    }

    codec->thread_count = 0;  // let FFmpeg pick the number of decoding threads
    if (int err = avcodec_open2(codec, decoder, nullptr); err < 0) {
        std::fprintf(stderr, "error: could not open %s decoder for '%s': %s\n", decoder->name,
                     path.c_str(), av_error_string(err).c_str());
        return std::nullopt;
    }

    // The official code uses the stream's r_frame_rate (as reported by
    // ffprobe), so use the same field here.
    if (stream->r_frame_rate.num <= 0 || stream->r_frame_rate.den <= 0) {
        std::fprintf(stderr, "error: '%s' has no frame rate\n", path.c_str());
        return std::nullopt;
    }
    reader.fps_ = av_q2d(stream->r_frame_rate);

    const std::optional<PlanarYuvLayout> layout = planar_yuv_layout(codec->pix_fmt, path);
    if (!layout) {
        return std::nullopt;
    }
    reader.bit_depth_ = layout->bit_depth;
    reader.chroma_ = layout->chroma;
    reader.matrix_ = codec->colorspace == AVCOL_SPC_BT2020_NCL ? ColorMatrix::Bt2020
                                                                : ColorMatrix::Bt709;
    reader.width_ = codec->width;
    reader.height_ = codec->height;
    return reader;
}

VideoReader::Status VideoReader::next_frame(YuvFrame &out) {
    AVCodecContext *codec = codec_.get();
    AVFrame *frame = frame_.get();

    // FFmpeg's decode loop: ask for a frame; if the decoder needs more input,
    // feed it the next packet of our stream and ask again.
    while (true) {
        const int got = avcodec_receive_frame(codec, frame);
        if (got == 0) { // won't return 0 until all threads are busy
            break;
        }
        if (got == AVERROR_EOF) {
            return Status::End;
        }
        if (got != AVERROR(EAGAIN)) {
            std::fprintf(stderr, "error: decoding '%s' failed: %s\n", path_.c_str(),
                         av_error_string(got).c_str());
            return Status::Error;
        }

        // got == EAGAIN: the decoder wants more packets before it can return
        // a frame.
        const int read = av_read_frame(format_.get(), packet_.get());
        if (read == AVERROR_EOF) {
            if (!flushing_) {
                avcodec_send_packet(codec, nullptr);  // signal end of input
                flushing_ = true;
            }
            continue;
        }
        if (read < 0) {
            std::fprintf(stderr, "error: reading '%s' failed: %s\n", path_.c_str(),
                         av_error_string(read).c_str());
            return Status::Error;
        }

        int sent = 0;
        if (packet_->stream_index == stream_index_) {  // skip audio and other streams
            sent = avcodec_send_packet(codec, packet_.get());
        }
        av_packet_unref(packet_.get());
        if (sent < 0) {
            std::fprintf(stderr, "error: decoding '%s' failed: %s\n", path_.c_str(),
                         av_error_string(sent).c_str());
            return Status::Error;
        }
    }

    // Every frame must match what open() reported, since the rest of the
    // program (buffer sizes, the YUV conversion) is set up from that.
    const std::optional<PlanarYuvLayout> layout =
        planar_yuv_layout(static_cast<AVPixelFormat>(frame->format), path_);
    if (!layout) {
        return Status::Error;
    }
    if (layout->bit_depth != bit_depth_ || layout->chroma != chroma_) {
        std::fprintf(stderr, "error: '%s' changes pixel format mid-stream\n", path_.c_str());
        return Status::Error;
    }
    if (frame->width != width_ || frame->height != height_) {
        std::fprintf(stderr, "error: '%s' changes resolution mid-stream (%dx%d -> %dx%d)\n",
                     path_.c_str(), width_, height_, frame->width, frame->height);
        return Status::Error;
    }
    for (int plane = 0; plane < 3; plane++) {
        if (frame->linesize[plane] <= 0) {
            std::fprintf(stderr, "error: '%s' has an unsupported (flipped) frame layout\n",
                         path_.c_str());
            return Status::Error;
        }
    }

    // Hand the decoded frame to `out`. av_frame_move_ref moves FFmpeg's
    // reference to the pixel data (no copy) and leaves frame_ empty, ready for
    // the decoder to fill next time. The data stays alive as long as `out`.
    if (!out.frame_) {
        out.frame_.reset(av_frame_alloc());
        if (!out.frame_) {
            std::fprintf(stderr, "error: out of memory decoding '%s'\n", path_.c_str());
            return Status::Error;
        }
    }
    av_frame_unref(out.frame_.get());  // release whatever `out` held before
    av_frame_move_ref(out.frame_.get(), frame);
    AVFrame *owned = out.frame_.get();

    const int chroma_width = chroma_ == ChromaSubsampling::Yuv444 ? width_ : (width_ + 1) / 2;
    const int chroma_height = chroma_ == ChromaSubsampling::Yuv420 ? (height_ + 1) / 2 : height_;
    out.y = plane_buffer(owned, 0, width_, height_, bit_depth_);
    out.u = plane_buffer(owned, 1, chroma_width, chroma_height, bit_depth_);
    out.v = plane_buffer(owned, 2, chroma_width, chroma_height, bit_depth_);
    return Status::Frame;
}
