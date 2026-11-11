#include "video_writer.h"

#include <algorithm>
#include <cstdio>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/opt.h>
#include <libswscale/swscale.h>
}

namespace {

std::string av_error_string(int err) {
    char buf[AV_ERROR_MAX_STRING_SIZE] = {};
    av_strerror(err, buf, sizeof(buf));
    return buf;
}

// The bitrate: 0.1 bits per pixel per frame (about 25 Mbit/s for 4K at
// 30 fps).
constexpr double kBitsPerPixel = 0.1;

}  // namespace

void VideoWriter::FormatCloser::operator()(AVFormatContext *p) const {
    if (p->pb != nullptr) {
        avio_closep(&p->pb);
    }
    avformat_free_context(p);
}
void VideoWriter::CodecFreer::operator()(AVCodecContext *p) const { avcodec_free_context(&p); }
void VideoWriter::FrameFreer::operator()(AVFrame *p) const { av_frame_free(&p); }
void VideoWriter::PacketFreer::operator()(AVPacket *p) const { av_packet_free(&p); }
void VideoWriter::ScalerFreer::operator()(SwsContext *p) const { sws_freeContext(p); }

std::optional<VideoWriter> VideoWriter::open(const std::string &path, int width, int height,
                                             double fps) {
    VideoWriter writer;
    writer.path_ = path;
    writer.width_ = width;
    writer.height_ = height;
    writer.coded_width_ = (width + 1) / 2 * 2;
    writer.coded_height_ = (height + 1) / 2 * 2;

    // The container, from the file name's extension.
    AVFormatContext *format = nullptr;
    int err = avformat_alloc_output_context2(&format, nullptr, nullptr, path.c_str());
    if (err < 0 || format == nullptr) {
        std::fprintf(stderr, "error: can't write a video named '%s': %s\n", path.c_str(),
                     av_error_string(err).c_str());
        return std::nullopt;
    }
    writer.format_.reset(format);

    // The encoder: H.264 with OpenH264 (what vcpkg's FFmpeg has, with its
    // openh264 feature), or else libx264 (what Linux distributions' FFmpeg
    // has, e.g. Ubuntu's, which has no OpenH264).
    const AVCodec *codec = avcodec_find_encoder_by_name("libopenh264");
    const bool openh264 = codec != nullptr;
    if (!openh264) {
        codec = avcodec_find_encoder_by_name("libx264");
    }
    if (codec == nullptr) {
        std::fprintf(stderr, "error: this FFmpeg has no H.264 encoder (OpenH264 or libx264; "
                     "vcpkg: install ffmpeg with the openh264 feature)\n");
        return std::nullopt;
    }
    writer.codec_.reset(avcodec_alloc_context3(codec));
    AVCodecContext *c = writer.codec_.get();
    c->width = writer.coded_width_;
    c->height = writer.coded_height_;
    c->pix_fmt = AV_PIX_FMT_YUV420P;
    // The frame rate as a fraction (e.g. 30000/1001), and one time unit per
    // frame.
    c->framerate = av_d2q(fps, 1000000);
    c->time_base = av_inv_q(c->framerate);
    c->bit_rate = static_cast<int64_t>(kBitsPerPixel * width * height * fps);
    // The official's tags: BT.709 primaries and matrix, sRGB transfer,
    // limited range.
    c->color_primaries = AVCOL_PRI_BT709;
    c->color_trc = AVCOL_TRC_IEC61966_2_1;
    c->colorspace = AVCOL_SPC_BT709;
    c->color_range = AVCOL_RANGE_MPEG;
    if (writer.format_->oformat->flags & AVFMT_GLOBALHEADER) {
        c->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    }
    // Never drop frames to meet the bitrate: every frame of the heatmap is
    // kept. (OpenH264 only; libx264 never drops frames.)
    if (openh264) {
        av_opt_set_int(c->priv_data, "allow_skip_frames", 0, 0);
    }
    err = avcodec_open2(c, codec, nullptr);
    if (err < 0) {
        std::fprintf(stderr, "error: can't start the H.264 encoder: %s\n",
                     av_error_string(err).c_str());
        return std::nullopt;
    }

    writer.stream_ = avformat_new_stream(format, nullptr);
    if (writer.stream_ == nullptr) {
        std::fprintf(stderr, "error: can't add a video stream to '%s'\n", path.c_str());
        return std::nullopt;
    }
    avcodec_parameters_from_context(writer.stream_->codecpar, c);
    writer.stream_->time_base = c->time_base;
    writer.stream_->avg_frame_rate = c->framerate;

    if (!(format->oformat->flags & AVFMT_NOFILE)) {
        err = avio_open(&format->pb, path.c_str(), AVIO_FLAG_WRITE);
        if (err < 0) {
            std::fprintf(stderr, "error: can't create '%s': %s\n", path.c_str(),
                         av_error_string(err).c_str());
            return std::nullopt;
        }
    }
    err = avformat_write_header(format, nullptr);
    if (err < 0) {
        std::fprintf(stderr, "error: can't write '%s': %s\n", path.c_str(),
                     av_error_string(err).c_str());
        return std::nullopt;
    }
    writer.open_ = true;

    // RGB (full range) -> Y'CbCr 4:2:0 (limited range) with the BT.709
    // matrix, as the official's ffmpeg scale filter (in_range=pc,
    // out_range=tv, out_color_matrix=bt709).
    writer.scaler_.reset(sws_getContext(writer.coded_width_, writer.coded_height_, AV_PIX_FMT_RGB24,
                                        writer.coded_width_, writer.coded_height_,
                                        AV_PIX_FMT_YUV420P, SWS_BICUBIC | SWS_ACCURATE_RND,
                                        nullptr, nullptr, nullptr));
    if (!writer.scaler_) {
        std::fprintf(stderr, "error: can't set up the RGB -> YUV conversion\n");
        return std::nullopt;
    }
    const int *bt709 = sws_getCoefficients(SWS_CS_ITU709);
    sws_setColorspaceDetails(writer.scaler_.get(), bt709, 1, bt709, 0, 0, 1 << 16, 1 << 16);

    writer.frame_.reset(av_frame_alloc());
    writer.frame_->format = AV_PIX_FMT_YUV420P;
    writer.frame_->width = writer.coded_width_;
    writer.frame_->height = writer.coded_height_;
    err = av_frame_get_buffer(writer.frame_.get(), 0);
    if (err < 0) {
        std::fprintf(stderr, "error: can't allocate a video frame: %s\n",
                     av_error_string(err).c_str());
        return std::nullopt;
    }
    writer.packet_.reset(av_packet_alloc());
    writer.rgb_.resize(static_cast<size_t>(writer.coded_width_) * writer.coded_height_ * 3);
    return writer;
}

bool VideoWriter::write_frame(const Halide::Runtime::Buffer<uint8_t, 3> &rgb) {
    // Pack the frame into rgb_, repeating the last column/row if the coded
    // size is larger.
    for (int y = 0; y < coded_height_; y++) {
        const int source_y = std::min(y, height_ - 1);
        uint8_t *row = rgb_.data() + static_cast<size_t>(y) * coded_width_ * 3;
        for (int x = 0; x < coded_width_; x++) {
            const int source_x = std::min(x, width_ - 1);
            for (int c = 0; c < 3; c++) {
                row[x * 3 + c] = rgb(source_x, source_y, c);
            }
        }
    }
    int err = av_frame_make_writable(frame_.get());
    if (err < 0) {
        std::fprintf(stderr, "error: video frame not writable: %s\n", av_error_string(err).c_str());
        return false;
    }
    const uint8_t *source[1] = {rgb_.data()};
    const int source_stride[1] = {coded_width_ * 3};
    sws_scale(scaler_.get(), source, source_stride, 0, coded_height_, frame_->data,
              frame_->linesize);
    frame_->pts = next_pts_++;
    return encode(frame_.get());
}

bool VideoWriter::encode(AVFrame *frame) {
    int err = avcodec_send_frame(codec_.get(), frame);
    if (err < 0) {
        std::fprintf(stderr, "error: encoding '%s': %s\n", path_.c_str(), av_error_string(err).c_str());
        return false;
    }
    while (true) {
        err = avcodec_receive_packet(codec_.get(), packet_.get());
        if (err == AVERROR(EAGAIN) || err == AVERROR_EOF) {
            return true;
        }
        if (err < 0) {
            std::fprintf(stderr, "error: encoding '%s': %s\n", path_.c_str(),
                         av_error_string(err).c_str());
            return false;
        }
        av_packet_rescale_ts(packet_.get(), codec_->time_base, stream_->time_base);
        packet_->stream_index = stream_->index;
        err = av_interleaved_write_frame(format_.get(), packet_.get());
        if (err < 0) {
            std::fprintf(stderr, "error: writing '%s': %s\n", path_.c_str(),
                         av_error_string(err).c_str());
            return false;
        }
    }
}

bool VideoWriter::close() {
    if (!open_ || !format_) {
        return true;
    }
    open_ = false;
    const bool flushed = encode(nullptr);
    const int err = av_write_trailer(format_.get());
    if (err < 0) {
        std::fprintf(stderr, "error: finishing '%s': %s\n", path_.c_str(), av_error_string(err).c_str());
        return false;
    }
    format_.reset();  // closes the file
    return flushed;
}

VideoWriter::~VideoWriter() { close(); }
