#include "video_reader.h"

#include <cstdio>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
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
    bool full_range;  // the yuvj formats
};

// Checks that `format` is planar YUV that we can read directly: three
// separate planes (Y, U, V) in that order, one 8-bit or little-endian 16-bit
// sample per pixel, and 4:2:0, 4:2:2 or 4:4:4 subsampling. That covers
// yuv420p, yuv422p, yuv444p and their 10/12/16-bit versions (yuv420p10le,
// ...), which is what software decoders produce for almost all video, and
// the full-range ("JPEG") yuvj420p, yuvj422p and yuvj444p. Returns nullopt
// for anything else.
std::optional<PlanarYuvLayout> planar_yuv_layout(AVPixelFormat format) {
    const AVPixFmtDescriptor *desc = av_pix_fmt_desc_get(format);
    const bool full_range = format == AV_PIX_FMT_YUVJ420P || format == AV_PIX_FMT_YUVJ422P ||
                            format == AV_PIX_FMT_YUVJ444P;
    const bool planar_yuv = desc != nullptr && desc->nb_components == 3 &&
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
                return PlanarYuvLayout{depth, ChromaSubsampling::Yuv420, full_range};
            }
            if (desc->log2_chroma_w == 1 && desc->log2_chroma_h == 0) {
                return PlanarYuvLayout{depth, ChromaSubsampling::Yuv422, full_range};
            }
            if (desc->log2_chroma_w == 0 && desc->log2_chroma_h == 0) {
                return PlanarYuvLayout{depth, ChromaSubsampling::Yuv444, full_range};
            }
        }
    }
    return std::nullopt;
}

// Checks that `format` is an R'G'B' format swscale can convert to rgb24 or
// rgb48: RGB colour (any order, packed or planar, e.g. rgb24, bgr24, gbrp,
// gbrp10le, rgb48le; an alpha channel is dropped, as the official's ffmpeg
// conversion drops it), up to 16 bits, not palette-based or float. Returns
// the bits per sample, or nullopt for anything else.
std::optional<int> rgb_bit_depth(AVPixelFormat format) {
    const AVPixFmtDescriptor *desc = av_pix_fmt_desc_get(format);
    if (desc == nullptr || !(desc->flags & AV_PIX_FMT_FLAG_RGB) ||
        (desc->flags & (AV_PIX_FMT_FLAG_PAL | AV_PIX_FMT_FLAG_HWACCEL | AV_PIX_FMT_FLAG_FLOAT)) ||
        desc->nb_components < 3 || desc->comp[0].depth > 16 || !sws_isSupportedInput(format)) {
        return std::nullopt;
    }
    return desc->comp[0].depth;
}

// What the official's --ffmpeg-cc reader converts R'G'B' video to: rgb24
// for 8-bit, rgb48le for more.
AVPixelFormat rgb_output_format(int bit_depth) {
    return bit_depth > 8 ? AV_PIX_FMT_RGB48LE : AV_PIX_FMT_RGB24;
}

// A pixel format's name, for messages.
const char *pixel_format_name(int format) {
    const AVPixFmtDescriptor *desc = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(format));
    return desc != nullptr ? desc->name : "unknown";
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

void VideoFrame::FrameFreer::operator()(AVFrame *p) const { av_frame_free(&p); }

VideoFrame VideoFrame::share() const {
    VideoFrame copy;
    // av_frame_clone: a new AVFrame referencing the same data (one more
    // reference); the buffers are views (or, for image sequences, share their
    // own allocation), so copying them copies no pixels either.
    if (frame_) {
        copy.frame_.reset(av_frame_clone(frame_.get()));
    }
    copy.is_rgb = is_rgb;
    copy.y = y;
    copy.u = u;
    copy.v = v;
    copy.rgb = rgb;
    return copy;
}

void VideoReader::FormatCloser::operator()(AVFormatContext *p) const { avformat_close_input(&p); }
void VideoReader::CodecFreer::operator()(AVCodecContext *p) const { avcodec_free_context(&p); }
void VideoReader::PacketFreer::operator()(AVPacket *p) const { av_packet_free(&p); }
void VideoReader::FrameFreer::operator()(AVFrame *p) const { av_frame_free(&p); }
void VideoReader::ScalerFreer::operator()(SwsContext *p) const { sws_freeContext(p); }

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

    reader.width_ = codec->width;
    reader.height_ = codec->height;
    reader.source_format_ = codec->pix_fmt;
    if (const std::optional<PlanarYuvLayout> layout = planar_yuv_layout(codec->pix_fmt)) {
        reader.bit_depth_ = layout->bit_depth;
        reader.chroma_ = layout->chroma;
        reader.full_range_ = layout->full_range || codec->color_range == AVCOL_RANGE_JPEG;
        switch (codec->colorspace) {
        case AVCOL_SPC_BT709:
        case AVCOL_SPC_UNSPECIFIED:
            reader.matrix_ = ColorMatrix::Bt709;
            break;
        case AVCOL_SPC_BT2020_NCL:
            reader.matrix_ = ColorMatrix::Bt2020;
            break;
        case AVCOL_SPC_BT470BG:
        case AVCOL_SPC_SMPTE170M:
            reader.matrix_ = ColorMatrix::Bt601;
            break;
        default:
            std::fprintf(stderr, "error: '%s' uses the Y'CbCr matrix %s; only bt709, bt2020nc and "
                         "BT.601 (bt470bg, smpte170m) are supported\n", path.c_str(),
                         av_color_space_name(codec->colorspace));
            return std::nullopt;
        }
        return reader;
    }
    if (const std::optional<int> depth = rgb_bit_depth(codec->pix_fmt)) {
        // R'G'B': converted to rgb24/rgb48 by swscale (same size, so only the
        // sample layout and depth change).
        reader.rgb_ = true;
        reader.bit_depth_ = *depth;
        reader.scaler_.reset(sws_getContext(codec->width, codec->height, codec->pix_fmt,
                                            codec->width, codec->height,
                                            rgb_output_format(*depth), SWS_BICUBIC, nullptr,
                                            nullptr, nullptr));
        if (!reader.scaler_) {
            std::fprintf(stderr, "error: can't convert '%s' (pixel format %s) to RGB\n",
                         path.c_str(), pixel_format_name(codec->pix_fmt));
            return std::nullopt;
        }
        return reader;
    }
    std::fprintf(stderr,
                 "error: '%s' uses pixel format %s; only planar YUV 4:2:0, 4:2:2 "
                 "or 4:4:4, or RGB (8 to 16 bits) is supported\n",
                 path.c_str(), pixel_format_name(codec->pix_fmt));
    return std::nullopt;
}

VideoReader::Status VideoReader::next_frame(VideoFrame &out) {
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
    // program (buffer sizes, the colour conversion) is set up from that.
    if (frame->format != source_format_) {
        std::fprintf(stderr, "error: '%s' changes pixel format mid-stream (%s -> %s)\n",
                     path_.c_str(), pixel_format_name(source_format_),
                     pixel_format_name(frame->format));
        return Status::Error;
    }
    if (frame->width != width_ || frame->height != height_) {
        std::fprintf(stderr, "error: '%s' changes resolution mid-stream (%dx%d -> %dx%d)\n",
                     path_.c_str(), width_, height_, frame->width, frame->height);
        return Status::Error;
    }
    if (rgb_) {
        return convert_rgb(out);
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
    out.is_rgb = false;
    out.y = plane_buffer(owned, 0, width_, height_, bit_depth_);
    out.u = plane_buffer(owned, 1, chroma_width, chroma_height, bit_depth_);
    out.v = plane_buffer(owned, 2, chroma_width, chroma_height, bit_depth_);
    out.rgb = Halide::Runtime::Buffer<void, 3>();
    return Status::Frame;
}

VideoReader::Status VideoReader::convert_rgb(VideoFrame &out) {
    AVFrame *decoded = frame_.get();
    // A new frame for the converted pixels, rgb24 or rgb48, allocated by
    // FFmpeg (reference-counted, so share() works as for Y'CbCr frames).
    std::unique_ptr<AVFrame, VideoFrame::FrameFreer> converted(av_frame_alloc());
    if (!converted) {
        std::fprintf(stderr, "error: out of memory decoding '%s'\n", path_.c_str());
        return Status::Error;
    }
    converted->format = rgb_output_format(bit_depth_);
    converted->width = width_;
    converted->height = height_;
    if (int err = av_frame_get_buffer(converted.get(), 0); err < 0) {
        std::fprintf(stderr, "error: out of memory decoding '%s': %s\n", path_.c_str(),
                     av_error_string(err).c_str());
        return Status::Error;
    }
    sws_scale(scaler_.get(), decoded->data, decoded->linesize, 0, height_, converted->data,
              converted->linesize);
    av_frame_unref(decoded);  // ready for the decoder to fill next time

    // The pixels as an interleaved (x, y, channel) buffer: channel stride 1,
    // x stride 3, rows linesize bytes apart.
    const int bytes_per_sample = bit_depth_ > 8 ? 2 : 1;
    const halide_type_t type =
        bit_depth_ > 8 ? halide_type_of<uint16_t>() : halide_type_of<uint8_t>();
    const halide_dimension_t shape[3] = {
        {0, width_, 3},  // min, extent, stride (in samples)
        {0, height_, converted->linesize[0] / bytes_per_sample},
        {0, 3, 1},
    };
    out.is_rgb = true;
    out.rgb = Halide::Runtime::Buffer<void, 3>(type, converted->data[0], 3, shape);
    // swscale wrote these pixels, not Halide: the host copy is new (see
    // plane_buffer).
    out.rgb.set_host_dirty();
    out.y = Halide::Runtime::Buffer<void, 2>();
    out.u = Halide::Runtime::Buffer<void, 2>();
    out.v = Halide::Runtime::Buffer<void, 2>();
    out.frame_ = std::move(converted);
    return Status::Frame;
}
