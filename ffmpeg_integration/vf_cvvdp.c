/*
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

/**
 * @file
 * Calculate the ColorVideoVDP quality (in JOD) of a video against a reference,
 * with the cvvdp library (ColorVideoVDP-halide).
 */

#include <math.h>
#include <stdio.h>
#include <string.h>

#include <cvvdp.h>

#include "libavutil/avstring.h"
#include "libavutil/file_open.h"
#include "libavutil/mem.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"
#include "avfilter.h"
#include "filters.h"
#include "formats.h"
#include "framesync.h"
#include "video.h"

typedef struct CVVDPContext {
    const AVClass *class;
    FFFrameSync fs;                 ///< pairs the test and reference frames

    char *display;                  ///< option: display model name
    char *version;                  ///< option: ColorVideoVDP version, NULL for the library's
    char *device;                   ///< option: where the metric runs
    char *config_paths;             ///< option: '|'-separated files and folders
    char *log_path;                 ///< option: CSV file for each frame's quality

    char *config_paths_buf;         ///< config_paths with each '|' replaced by '\0'
    const char **config_paths_list; ///< NULL-terminated pointers into config_paths_buf
    cvvdp_session *session;         ///< opened on the first frame pair
    double fps;                     ///< the inputs' frame rate
    unsigned frame_cnt;             ///< frame pairs scored so far
} CVVDPContext;

#define OFFSET(x) offsetof(CVVDPContext, x)
#define FLAGS AV_OPT_FLAG_FILTERING_PARAM|AV_OPT_FLAG_VIDEO_PARAM

static const AVOption cvvdp_options[] = {
    { "display",      "Set the display model, from the library's display_models.json or config_paths.", OFFSET(display),      AV_OPT_TYPE_STRING, {.str="standard_4k"}, 0, 0, FLAGS },
    { "version",      "Set the ColorVideoVDP version (0.5.8 or 0.6.0); default: the library's.",         OFFSET(version),      AV_OPT_TYPE_STRING, {.str=NULL},          0, 0, FLAGS },
    { "device",       "Set where it runs: auto, cpu, cuda, cuda:N, metal, vulkan, opencl or opencl:N.",  OFFSET(device),       AV_OPT_TYPE_STRING, {.str="auto"},        0, 0, FLAGS },
    { "config_paths", "Set '|'-separated files and folders to look for display and parameter files in.", OFFSET(config_paths), AV_OPT_TYPE_STRING, {.str=NULL},          0, 0, FLAGS },
    { "log_path",     "Set a file to write each frame's quality and the JOD to (CSV).",                  OFFSET(log_path),     AV_OPT_TYPE_STRING, {.str=NULL},          0, 0, FLAGS },
    { NULL }
};

FRAMESYNC_DEFINE_CLASS(cvvdp, CVVDPContext, fs);

/**
 * The formats the library takes: planar Y'CbCr (8 to 16 bits, limited or
 * full range) and interleaved R'G'B' (8 or 16 bits). Other formats (e.g.
 * nv12) are converted to one of these by FFmpeg.
 */
static const enum AVPixelFormat pix_fmts[] = {
    AV_PIX_FMT_YUV420P,   AV_PIX_FMT_YUV422P,   AV_PIX_FMT_YUV444P,
    AV_PIX_FMT_YUV420P10, AV_PIX_FMT_YUV422P10, AV_PIX_FMT_YUV444P10,
    AV_PIX_FMT_YUV420P12, AV_PIX_FMT_YUV422P12, AV_PIX_FMT_YUV444P12,
    AV_PIX_FMT_YUV420P16, AV_PIX_FMT_YUV422P16, AV_PIX_FMT_YUV444P16,
    AV_PIX_FMT_YUVJ420P,  AV_PIX_FMT_YUVJ422P,  AV_PIX_FMT_YUVJ444P,
    AV_PIX_FMT_RGB24,     AV_PIX_FMT_RGB48,
    AV_PIX_FMT_NONE
};

/**
 * Each input negotiates its formats on its own, so FFmpeg never converts one
 * input to match the other (e.g. a 10-bit reference to 8 bits, or BT.601 to
 * BT.709): the library takes test and reference in different formats,
 * ranges and matrices, and converts each exactly. The output, the main
 * input's frames, shares the main input's lists.
 */
static int query_formats(const AVFilterContext *ctx,
                         AVFilterFormatsConfig **cfg_in,
                         AVFilterFormatsConfig **cfg_out)
{
    int ret;

    for (int i = 0; i < 2; i++) {
        AVFilterFormats *formats = ff_make_pixel_format_list(pix_fmts);
        AVFilterFormats *spaces  = ff_all_color_spaces();
        AVFilterFormats *ranges  = ff_all_color_ranges();

        if ((ret = ff_formats_ref(formats, &cfg_in[i]->formats)) < 0 ||
            (ret = ff_formats_ref(spaces,  &cfg_in[i]->color_spaces)) < 0 ||
            (ret = ff_formats_ref(ranges,  &cfg_in[i]->color_ranges)) < 0)
            return ret;
        if (!i &&
            ((ret = ff_formats_ref(formats, &cfg_out[0]->formats)) < 0 ||
             (ret = ff_formats_ref(spaces,  &cfg_out[0]->color_spaces)) < 0 ||
             (ret = ff_formats_ref(ranges,  &cfg_out[0]->color_ranges)) < 0))
            return ret;
    }
    return 0;
}

static int is_rgb(enum AVPixelFormat format)
{
    return format == AV_PIX_FMT_RGB24 || format == AV_PIX_FMT_RGB48;
}

/**
 * Describe a frame's format for the library.
 *
 * @param which  the input's name, for the error message
 * @param fps    the inputs' frame rate
 * @param format set to the frame's size, layout, bit depth, range and matrix
 * @return 0, or AVERROR(EINVAL) for a Y'CbCr matrix other than BT.709,
 *         BT.2020 (non-constant luminance) and BT.601
 */
static int get_format(AVFilterContext *ctx, const AVFrame *frame, const char *which,
                      double fps, cvvdp_format *format)
{
    const AVPixFmtDescriptor *desc = av_pix_fmt_desc_get(frame->format);

    format->width       = frame->width;
    format->height      = frame->height;
    format->fps         = fps;
    format->bit_depth   = desc->comp[0].depth;
    format->sample_type = CVVDP_SAMPLES_UINT;
    format->range       = CVVDP_RANGE_LIMITED;

    if (is_rgb(frame->format)) {
        format->layout       = CVVDP_RGB;
        format->colour_space = CVVDP_BT709; /* unused for RGB */
        return 0;
    }

    /* Unspecified: limited, as almost all video is. */
    if (frame->format == AV_PIX_FMT_YUVJ420P || frame->format == AV_PIX_FMT_YUVJ422P ||
        frame->format == AV_PIX_FMT_YUVJ444P || frame->color_range == AVCOL_RANGE_JPEG)
        format->range = CVVDP_RANGE_FULL;

    switch (frame->colorspace) {
    case AVCOL_SPC_BT709:
    case AVCOL_SPC_UNSPECIFIED: /* as the program and pycvvdp: BT.709 */
        format->colour_space = CVVDP_BT709;
        break;
    case AVCOL_SPC_BT2020_NCL:
        format->colour_space = CVVDP_BT2020;
        break;
    case AVCOL_SPC_BT470BG:
    case AVCOL_SPC_SMPTE170M:
        format->colour_space = CVVDP_BT601;
        break;
    default:
        av_log(ctx, AV_LOG_ERROR, "The %s's Y'CbCr matrix is %s; only bt709, bt2020nc and "
               "BT.601 (bt470bg, smpte170m) are supported.\n",
               which, av_color_space_name(frame->colorspace));
        return AVERROR(EINVAL);
    }

    if (desc->log2_chroma_w == 1 && desc->log2_chroma_h == 1)
        format->layout = CVVDP_YUV420;
    else if (desc->log2_chroma_w == 1 && !desc->log2_chroma_h)
        format->layout = CVVDP_YUV422;
    else
        format->layout = CVVDP_YUV444;
    return 0;
}

/**
 * The library's view of a frame's pixels (planes and row strides), without
 * copying them.
 */
static cvvdp_frame get_frame(const AVFrame *frame)
{
    cvvdp_frame out = { 0 };

    for (int i = 0; i < 3; i++) {
        out.planes[i]      = frame->data[i];
        out.row_strides[i] = frame->linesize[i];
    }
    /* pixel_stride and channel_stride 0: interleaved RGB */
    return out;
}

/**
 * Open the library's session, on the first frame pair: only then are the
 * frames' formats, ranges and matrices known.
 *
 * @return 0, or a negative AVERROR code
 */
static int open_session(AVFilterContext *ctx, const AVFrame *test, const AVFrame *ref)
{
    CVVDPContext *s = ctx->priv;
    cvvdp_format test_format, ref_format;
    cvvdp_display_model display;
    cvvdp_config config;
    const char *info;
    size_t first_line;
    int ret;

    if ((ret = get_format(ctx, test, "main (test) input", s->fps, &test_format)) < 0 ||
        (ret = get_format(ctx, ref, "reference input", s->fps, &ref_format)) < 0)
        return ret;

    if (cvvdp_display_model_init(&display, s->display, s->config_paths_list) != CVVDP_OK) {
        av_log(ctx, AV_LOG_ERROR, "Display model '%s': %s\n", s->display, cvvdp_last_error());
        return AVERROR(EINVAL);
    }

    cvvdp_config_init(&config);
    config.device       = s->device;
    config.version      = s->version;
    config.config_paths = s->config_paths_list;
    config.display      = &display;

    s->session = cvvdp_session_open(&config, &test_format, &ref_format);
    if (!s->session) {
        av_log(ctx, AV_LOG_ERROR, "Opening the cvvdp session failed: %s\n", cvvdp_last_error());
        return AVERROR_EXTERNAL;
    }
    info = cvvdp_session_info(s->session);
    first_line = strcspn(info, "\n");
    /* e.g. "ColorVideoVDP v0.6.0, 75.4 [pix/deg], Lpeak=200, ... (standard_4k)" */
    av_log(ctx, AV_LOG_INFO, "%.*s\n", (int)first_line, info);
    av_log(ctx, AV_LOG_VERBOSE, "Device: %s\n%s\n", cvvdp_session_device(s->session),
           info[first_line] ? info + first_line + 1 : "");
    return 0;
}

/**
 * Score one frame pair and pass the test frame on.
 */
static int do_cvvdp(FFFrameSync *fs)
{
    AVFilterContext *ctx = fs->parent;
    CVVDPContext *s = ctx->priv;
    AVFrame *test, *ref;
    cvvdp_frame test_frame, ref_frame;
    int ret;

    ret = ff_framesync_dualinput_get(fs, &test, &ref);
    if (ret < 0)
        return ret;
    if (ctx->is_disabled || !ref)
        return ff_filter_frame(ctx->outputs[0], test);

    if (!s->session && (ret = open_session(ctx, test, ref)) < 0) {
        av_frame_free(&test);
        return ret;
    }

    test_frame = get_frame(test);
    ref_frame  = get_frame(ref);
    if (cvvdp_push_frame(s->session, &test_frame, &ref_frame) != CVVDP_OK) {
        av_log(ctx, AV_LOG_ERROR, "Frame %u: %s\n", s->frame_cnt, cvvdp_last_error());
        av_frame_free(&test);
        return AVERROR_EXTERNAL;
    }
    s->frame_cnt++;

    return ff_filter_frame(ctx->outputs[0], test);
}

static av_cold int init(AVFilterContext *ctx)
{
    CVVDPContext *s = ctx->priv;

    /* A different libcvvdp than the one this filter was built against (e.g.
     * an older copy found first on the library search path) may misbehave. */
    if (strcmp(cvvdp_library_version(), CVVDP_VERSION))
        av_log(ctx, AV_LOG_WARNING, "built with libcvvdp %s, but using libcvvdp %s from '%s'\n",
               CVVDP_VERSION, cvvdp_library_version(), cvvdp_library_path());

    if (s->config_paths) {
        int count = 1;
        char *p;

        s->config_paths_buf = av_strdup(s->config_paths);
        if (!s->config_paths_buf)
            return AVERROR(ENOMEM);
        for (p = s->config_paths_buf; *p; p++)
            count += *p == '|';
        s->config_paths_list = av_calloc(count + 1, sizeof(*s->config_paths_list));
        if (!s->config_paths_list)
            return AVERROR(ENOMEM);
        count = 0;
        s->config_paths_list[count++] = s->config_paths_buf;
        for (p = s->config_paths_buf; *p; p++) {
            if (*p == '|') {
                *p = '\0';
                s->config_paths_list[count++] = p + 1;
            }
        }
    }

    s->fs.on_event = do_cvvdp;
    return 0;
}

static int config_input_ref(AVFilterLink *inlink)
{
    AVFilterContext *ctx = inlink->dst;
    AVFilterLink *mainlink = ctx->inputs[0];

    if (mainlink->w != inlink->w || mainlink->h != inlink->h) {
        av_log(ctx, AV_LOG_ERROR, "The inputs have different sizes (%dx%d and %dx%d); scale "
               "one first, e.g. with the scale filter.\n",
               mainlink->w, mainlink->h, inlink->w, inlink->h);
        return AVERROR(EINVAL);
    }
    return 0;
}

static int config_output(AVFilterLink *outlink)
{
    AVFilterContext *ctx = outlink->src;
    CVVDPContext *s = ctx->priv;
    AVFilterLink *mainlink = ctx->inputs[0];
    FilterLink *main_l = ff_filter_link(mainlink);
    FilterLink *ref_l  = ff_filter_link(ctx->inputs[1]);
    FilterLink *out_l  = ff_filter_link(outlink);
    int ret;

    if (main_l->frame_rate.num <= 0 || main_l->frame_rate.den <= 0 ||
        av_cmp_q(main_l->frame_rate, ref_l->frame_rate)) {
        av_log(ctx, AV_LOG_ERROR, "The inputs' frame rates must be known and the same (%d/%d "
               "and %d/%d); set both with the fps filter, e.g. "
               "[0:v]fps=30[t];[1:v]fps=30[r];[t][r]cvvdp\n",
               main_l->frame_rate.num, main_l->frame_rate.den,
               ref_l->frame_rate.num, ref_l->frame_rate.den);
        return AVERROR(EINVAL);
    }
    s->fps = av_q2d(main_l->frame_rate);

    ret = ff_framesync_init_dualinput(&s->fs, ctx);
    if (ret < 0)
        return ret;
    outlink->w = mainlink->w;
    outlink->h = mainlink->h;
    outlink->time_base = mainlink->time_base;
    outlink->sample_aspect_ratio = mainlink->sample_aspect_ratio;
    out_l->frame_rate = main_l->frame_rate;
    return ff_framesync_configure(&s->fs);
}

static int activate(AVFilterContext *ctx)
{
    CVVDPContext *s = ctx->priv;
    return ff_framesync_activate(&s->fs);
}

/**
 * Write each frame's quality and the JOD to log_path, as CSV.
 */
static void write_log(AVFilterContext *ctx, double jod)
{
    CVVDPContext *s = ctx->priv;
    const float *q = NULL;
    int frames = 0;
    FILE *file;

    if (cvvdp_session_frame_q(s->session, &q, &frames) != CVVDP_OK) {
        av_log(ctx, AV_LOG_ERROR, "Reading the frames' quality failed: %s\n", cvvdp_last_error());
        return;
    }
    file = avpriv_fopen_utf8(s->log_path, "w");
    if (!file) {
        av_log(ctx, AV_LOG_ERROR, "Could not open log file '%s'\n", s->log_path);
        return;
    }
    fprintf(file, "frame,q\n");
    for (int i = 0; i < frames; i++)
        fprintf(file, "%d,%f\n", i, q[i]);
    fprintf(file, "jod,%f\n", jod);
    fclose(file);
}

static av_cold void uninit(AVFilterContext *ctx)
{
    CVVDPContext *s = ctx->priv;

    ff_framesync_uninit(&s->fs);

    if (s->session) {
        double jod = cvvdp_session_finish(s->session);

        if (isnan(jod)) {
            av_log(ctx, AV_LOG_ERROR, "Scoring failed: %s\n", cvvdp_last_error());
        } else {
            av_log(ctx, AV_LOG_INFO, "ColorVideoVDP JOD: %f (%u frames)\n", jod, s->frame_cnt);
            if (s->log_path)
                write_log(ctx, jod);
        }
        cvvdp_session_close(s->session);
        s->session = NULL;
    }

    av_freep(&s->config_paths_list);
    av_freep(&s->config_paths_buf);
}

static const AVFilterPad cvvdp_inputs[] = {
    {
        .name         = "main",
        .type         = AVMEDIA_TYPE_VIDEO,
    },
    {
        .name         = "reference",
        .type         = AVMEDIA_TYPE_VIDEO,
        .config_props = config_input_ref,
    },
};

static const AVFilterPad cvvdp_outputs[] = {
    {
        .name          = "default",
        .type          = AVMEDIA_TYPE_VIDEO,
        .config_props  = config_output,
    },
};

const FFFilter ff_vf_cvvdp = {
    .p.name        = "cvvdp",
    .p.description = NULL_IF_CONFIG_SMALL("Calculate the ColorVideoVDP quality (JOD) between two video streams."),
    .p.priv_class  = &cvvdp_class,
    .p.flags       = AVFILTER_FLAG_METADATA_ONLY,
    .preinit       = cvvdp_framesync_preinit,
    .init          = init,
    .uninit        = uninit,
    .activate      = activate,
    .priv_size     = sizeof(CVVDPContext),
    FILTER_INPUTS(cvvdp_inputs),
    FILTER_OUTPUTS(cvvdp_outputs),
    FILTER_QUERY_FUNC2(query_formats),
};
