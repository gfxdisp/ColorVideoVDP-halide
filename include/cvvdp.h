/*
 * cvvdp.h: the C interface of the cvvdp-halide library, cvvdp (cvvdp.dll on
 * Windows, libcvvdp.so on Linux, libcvvdp.dylib on macOS, or the static
 * library of the same name). The command-line program built on it is
 * cvvdp-halide.
 *
 * DRAFT for discussion: nothing implements this yet.
 *
 * cvvdp-halide computes ColorVideoVDP, a full-reference metric of image and
 * video quality: it predicts how visible the differences between a test and
 * a reference are, in JOD units (just-objectionable differences; 10 means no
 * visible difference). It gives the same JODs as the official PyTorch code
 * (https://github.com/gfxdisp/ColorVideoVDP), for its releases 0.5.7 and
 * 0.6.0, on the CPU or a GPU (CUDA, Metal or Vulkan).
 *
 * The library is written in C++ with Halide; this header is plain C, so it
 * can be used from C and C++, from Python through a thin wrapper, and later
 * from an FFmpeg filter. The library doesn't read or write files: the caller
 * decodes the videos (with FFmpeg, PyAV, OpenCV, ...) and pushes the frames
 * in memory. That keeps FFmpeg out of the library's dependencies.
 *
 * ---- Overview ---------------------------------------------------------------------
 *
 *   cvvdp_context  The device (CPU, CUDA GPU, Metal or Vulkan) and its
 *                  resources, e.g. the GPU memory pool. Created once at the
 *                  start, destroyed at the end.
 *
 *   cvvdp_config   How to score a comparison: the official release ("0.5.7",
 *                  which is model version 0.5.6, or "0.6.0"), the display
 *                  model, optional overrides, and the extra outputs wanted
 *                  (heatmap, distogram data). cvvdp_config_init() fills in
 *                  every default, so callers set only what they change. One
 *                  config can be used for many sessions.
 *
 *   cvvdp_format   A video's size, frame rate and pixel format (Y'CbCr
 *                  4:2:0, 4:2:2, 4:4:4 or RGB; 8-16 bit; BT.709 or BT.2020).
 *                  Test and reference each have one: the same size and
 *                  frame rate, but the pixel formats may differ.
 *
 *   cvvdp_session  One test-against-reference comparison. Frames are pushed
 *                  in one pair at a time (streaming: only the last few frames
 *                  are kept, so any length of video fits in memory) or many
 *                  at once (a whole video already in memory). Then
 *                  cvvdp_session_finish gives the JOD. A session with one
 *                  frame pushed is scored as an image, as in the official
 *                  code.
 *
 * Outputs:
 *   - the JOD: from cvvdp_session_finish.
 *   - each frame's quality Q (before pooling over frames): read after
 *     cvvdp_session_finish.
 *   - distogram data (each frame's quality per channel and spatial band, what
 *     the official distogram is drawn from): read after cvvdp_session_finish.
 *   - heatmap frames (per-pixel maps of the differences): received while the
 *     video is processed, with the send/receive pattern of FFmpeg's codecs. A
 *     whole video's heatmap is too big to keep until the end (over 1 GB for
 *     50 frames of 4K).
 *
 * Errors: cvvdp_context_create and cvvdp_session_open return the new object,
 * or NULL if they fail; cvvdp_session_finish returns the JOD, or NaN if it
 * fails (a JOD is never NaN); the other functions return a cvvdp_status,
 * CVVDP_OK (0) on success. After a failure, cvvdp_last_error() says what went
 * wrong, and cvvdp_last_status() gives its cvvdp_status. The library never
 * prints anything and never exits the program.
 *
 * ---- Example ------------------------------------------------------------------------
 *
 * One context, two sessions with different video formats: the first streams a
 * 4K HDR video frame by frame and saves its heatmap; the second scores a 1080p
 * RGB video that is already in memory, all at once, and reads its distogram
 * data.
 *
 *     #include "cvvdp.h"
 *
 *     cvvdp_context *ctx = cvvdp_context_create("cuda");
 *     if (ctx == NULL) {
 *         fprintf(stderr, "error: %s\n", cvvdp_last_error());
 *         return 1;
 *     }
 *
 *     // ---- Session 1: a 4K HDR video, streamed frame by frame, with a heatmap ----
 *
 *     cvvdp_config hdr_config;
 *     cvvdp_config_init(&hdr_config);                  // every default filled in
 *     hdr_config.version = "0.6.0";
 *     hdr_config.display = "standard_hdr_pq";
 *     hdr_config.heatmap = CVVDP_HEATMAP_THRESHOLD;
 *
 *     cvvdp_format hdr_format = { .width = 3840, .height = 2160, .fps = 60.0,
 *                                 .layout = CVVDP_YUV420, .bit_depth = 10,
 *                                 .colour_space = CVVDP_BT2020 };
 *
 *     // NULL reference format: the same as the test's
 *     cvvdp_session *session = cvvdp_session_open(ctx, &hdr_config, &hdr_format, NULL);
 *
 *     cvvdp_frame test, ref;
 *     cvvdp_heatmap_frame heatmap_frame;
 *     while (decode_next_pair(&test, &ref)) {           // the caller's decoder
 *         cvvdp_push_frame(session, &test, &ref);       // copied: buffers reusable now
 *         while (cvvdp_receive_heatmap_frame(session, &heatmap_frame) == CVVDP_OK)
 *             write_heatmap_frame(&heatmap_frame);      // whenever one is ready
 *     }
 *
 *     double jod = cvvdp_session_finish(session);
 *     while (cvvdp_receive_heatmap_frame(session, &heatmap_frame) == CVVDP_OK)
 *         write_heatmap_frame(&heatmap_frame);          // the last few frames
 *     printf("HDR video JOD: %.4f\n", jod);
 *     cvvdp_session_close(session);
 *
 *     // ---- Session 2: a 1080p RGB video in memory, all at once, with distogram data ----
 *
 *     cvvdp_config sdr_config;
 *     cvvdp_config_init(&sdr_config);                  // defaults: standard_4k display, ...
 *     sdr_config.version   = "0.5.7";                  // release 0.5.7 = model version 0.5.6
 *     sdr_config.distogram = 1;
 *
 *     cvvdp_format sdr_format = { .width = 1920, .height = 1080, .fps = 25.0,
 *                                 .layout = CVVDP_RGB, .bit_depth = 8,
 *                                 .colour_space = CVVDP_BT709 };
 *
 *     cvvdp_frame test_frames[50], ref_frames[50];      // filled in by the caller
 *     session = cvvdp_session_open(ctx, &sdr_config, &sdr_format, NULL);
 *     cvvdp_push_frames(session, test_frames, ref_frames, 50);
 *     jod = cvvdp_session_finish(session);
 *     printf("SDR video JOD: %.4f\n", jod);
 *
 *     cvvdp_distogram distogram;                        // owned by the session
 *     cvvdp_session_distogram(session, &distogram);
 *     save_distogram(&distogram);                       // read it before closing
 *     cvvdp_session_close(session);
 *
 *     cvvdp_context_destroy(ctx);                       // frees the GPU memory, releases the device
 */

#ifndef CVVDP_H
#define CVVDP_H

#include <stddef.h> /* ptrdiff_t, size_t */

/* CVVDP_API marks the functions the library exports: a Windows DLL exports
 * only these; on Linux and macOS the library is built with everything else
 * hidden, so its Halide runtime can't clash with another one in the same
 * program (e.g. Python's halide package). */
#if defined(_WIN32) && defined(CVVDP_BUILDING_SHARED)
#define CVVDP_API __declspec(dllexport)
#elif defined(_WIN32) && defined(CVVDP_USING_SHARED)
#define CVVDP_API __declspec(dllimport)
#elif defined(__GNUC__) && defined(CVVDP_BUILDING_SHARED)
#define CVVDP_API __attribute__((visibility("default")))
#else
#define CVVDP_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Errors ------------------------------------------------------------------------ */

typedef enum cvvdp_status {
    CVVDP_OK = 0,
    CVVDP_AGAIN,              /* receive: nothing ready yet; push more frames (or finish) */
    CVVDP_END,                /* receive: everything has been received */
    CVVDP_ERROR_ARGUMENT,     /* a bad argument: unknown display, null pointer, ... */
    CVVDP_ERROR_UNSUPPORTED,  /* not in this build, e.g. a heatmap when built without them */
    CVVDP_ERROR_DEVICE,       /* the device isn't available */
    CVVDP_ERROR_MEMORY,       /* out of CPU or GPU memory */
    CVVDP_ERROR_STATE,        /* called at the wrong time, e.g. push after finish */
    CVVDP_ERROR_PIPELINE      /* a computation failed (on the GPU, usually) */
} cvvdp_status;

/* The message for the last error in this thread, e.g. "unknown display model
 * 'standard_8k'". Valid until the next library call in the same thread; ""
 * if there was no error. */
CVVDP_API const char *cvvdp_last_error(void);

/* The status of the last error in this thread (CVVDP_OK if none): for
 * functions that return NULL or NaN on failure, which kind of failure it was,
 * e.g. CVVDP_ERROR_MEMORY. */
CVVDP_API cvvdp_status cvvdp_last_status(void);

/* ---- Lists (for help text and checking names) ---------------------------------------- */

/* Space-separated names, e.g. "0.5.7 0.6.0". Static strings: don't free them. */
CVVDP_API const char *cvvdp_versions(void);   /* the official releases */
CVVDP_API const char *cvvdp_displays(void);   /* the display models */

/* The devices this build can use on this machine, e.g. "cpu cuda:0 cuda:1".
 * Probes the GPUs the first time it's called. */
CVVDP_API const char *cvvdp_devices(void);

/* ---- The context --------------------------------------------------------------------- */

typedef struct cvvdp_context cvvdp_context; /* opaque */

/* Creates a context on a device:
 *   "auto"    a GPU if there is one (CUDA, then Metal, then Vulkan), else the CPU
 *   "cpu"     the CPU
 *   "cuda"    the first NVIDIA GPU (= "cuda:0"); "cuda:N" GPU number N, as
 *             nvidia-smi numbers them
 *   "metal"   the Mac's GPU
 *   "vulkan"  the first GPU with a Vulkan 1.3 driver
 * The same names as the program's --device. Videos run on this device;
 * images (one-frame sessions) always run on the CPU.
 * Returns the new context, or NULL if it fails (e.g. no such device). */
CVVDP_API cvvdp_context *cvvdp_context_create(const char *device);

/* The device the context actually uses, e.g. "cuda:0" when created with "auto". */
CVVDP_API const char *cvvdp_context_device(const cvvdp_context *ctx);

/* Frees the context: its GPU memory, and releases the device. Close its
 * sessions first. */
CVVDP_API void cvvdp_context_destroy(cvvdp_context *ctx);

/* ---- The config ---------------------------------------------------------------------- */

/* How the frames before the first are filled for the temporal filters. */
typedef enum cvvdp_temporal_padding {
    CVVDP_PADDING_DEFAULT = 0,   /* the release's: 0.5.7 replicate, 0.6.0 symmetric */
    CVVDP_PADDING_REPLICATE,
    CVVDP_PADDING_SYMMETRIC
} cvvdp_temporal_padding;

/* The heatmap's look (as the program's --heatmap). */
typedef enum cvvdp_heatmap_type {
    CVVDP_HEATMAP_NONE = 0,          /* no heatmap */
    CVVDP_HEATMAP_RAW,
    CVVDP_HEATMAP_THRESHOLD,         /* 0-1 JOD */
    CVVDP_HEATMAP_SUPRA_THRESHOLD    /* 0-3 JOD */
} cvvdp_heatmap_type;

/* Scaling the frames to the display's resolution before comparing (as the
 * program's --full-screen-resize), with this filter. */
typedef enum cvvdp_resize {
    CVVDP_RESIZE_NONE = 0,     /* compare at the video's own size */
    CVVDP_RESIZE_NEAREST,
    CVVDP_RESIZE_BILINEAR,
    CVVDP_RESIZE_BICUBIC,
    CVVDP_RESIZE_AREA
} cvvdp_resize;

/* How to score a comparison. Fill it with cvvdp_config_init, then change
 * only what's needed. The strings are copied when a session is opened, so
 * they only need to live until then. */
typedef struct cvvdp_config {
    /* The model. */
    const char *version;      /* official release: "0.5.7" (model 0.5.6) or "0.6.0";
                                 default "0.5.7" (as the program's --metric) */
    const char *display;      /* display model, e.g. "standard_4k" (default),
                                 "standard_hdr_pq"; cvvdp_displays() lists them */
    double pix_per_deg;       /* pixels per degree of visual angle instead of the
                                 display's (--pix-per-deg); 0 (default): the display's */
    cvvdp_temporal_padding temporal_padding;  /* --temp-padding; default: the release's */
    cvvdp_resize resize;      /* default CVVDP_RESIZE_NONE; otherwise frames whose
                                 size differs from the display's are scaled to it */

    /* Extra outputs (they don't change the JOD). */
    cvvdp_heatmap_type heatmap;  /* default CVVDP_HEATMAP_NONE; receive the frames
                                    with cvvdp_receive_heatmap_frame */
    int distogram;               /* 1: keep the distogram data, read it with
                                    cvvdp_session_distogram; default 0 */
} cvvdp_config;

/* Sets every field to its default. */
CVVDP_API void cvvdp_config_init(cvvdp_config *config);

/* ---- Frames -------------------------------------------------------------------------- */

/* How a frame's pixels are laid out. */
typedef enum cvvdp_layout {
    CVVDP_YUV420,  /* Y'CbCr, 3 planes; Cb and Cr half width and half height */
    CVVDP_YUV422,  /* Y'CbCr, 3 planes; Cb and Cr half width */
    CVVDP_YUV444,  /* Y'CbCr, 3 planes, all full size */
    CVVDP_RGB      /* R'G'B', 1 plane, interleaved (R, G, B, R, G, B, ...) */
} cvvdp_layout;

/* The colour space: the Y'CbCr matrix and the RGB primaries. */
typedef enum cvvdp_colour_space {
    CVVDP_BT709,
    CVVDP_BT2020
} cvvdp_colour_space;

/* A video's format. Test and reference must have the same width, height and
 * fps; their layout, bit depth and colour space may differ (e.g. a PNG
 * sequence against an H.264 video). To compare videos with different frame
 * rates, see cvvdp_get_resample_rate. */
typedef struct cvvdp_format {
    int width, height;                /* in pixels */
    double fps;                       /* frames per second; ignored for an image */
    cvvdp_layout layout;
    int bit_depth;                    /* Y'CbCr: 8 to 16; RGB: 8 or 16 */
    cvvdp_colour_space colour_space;
} cvvdp_format;

/* One frame in memory, as a decoder gives it: display-encoded values (not
 * linear), limited range for Y'CbCr, full range for RGB. Samples are 1 byte
 * (bit depth 8) or 2 bytes, in the machine's byte order: for Y'CbCr of 9-16
 * bits the value in the low bits (as FFmpeg's yuv420p10le etc.); 16-bit RGB
 * uses the full 0-65535 range (as FFmpeg's rgb48 and 16-bit PNGs).
 *   planes[0..2]   Y', Cb, Cr; for RGB only planes[0] is used
 *   strides[0..2]  bytes from one row of the plane to the next (may be more
 *                  than the row's width, for padding)
 * The library only reads the frame during the push call and keeps no
 * pointer to it. */
typedef struct cvvdp_frame {
    const void *planes[3];
    ptrdiff_t strides[3];
} cvvdp_frame;

/* ---- Sessions ------------------------------------------------------------------------ */

typedef struct cvvdp_session cvvdp_session; /* opaque */

/* Opens a session: one comparison of a test (in test_format) against a
 * reference (in ref_format; NULL: the same as test_format), scored as
 * `config` says (NULL: all defaults). Allocates its memory on the context's
 * device (at 4K, its ring buffers alone are about 850 MB).
 * Returns the new session, or NULL if it fails: e.g. an unknown display, out
 * of GPU memory, or (CVVDP_ERROR_UNSUPPORTED) a heatmap asked for when the
 * library was built without them. */
CVVDP_API cvvdp_session *cvvdp_session_open(cvvdp_context *ctx, const cvvdp_config *config,
                                            const cvvdp_format *test_format,
                                            const cvvdp_format *ref_format);

/* What the session compares, as text, e.g.
 *   ColorVideoVDP v0.6.0, 75.4 [pix/deg], Lpeak=200, Lblack=0.5979 [cd/m^2], (standard_4k)
 *   Compared at 3840x2160, 60 fps; temporal filter 17 frames, symmetric padding
 *   Spatial bands: 9; peaks (cycles/degree): ...
 * one item per line, for printing (after finish it also says if the session
 * was scored as an image). Belongs to the session; valid until the next call
 * on it. */
CVVDP_API const char *cvvdp_session_info(const cvvdp_session *session);

/* Adds the next test frame and its reference frame. The frames are copied
 * (to the GPU, on a GPU), so the caller can reuse them as soon as this
 * returns. The work may be done now or later: with symmetric padding the
 * first frame can only be scored once the next 8 have arrived. */
CVVDP_API cvvdp_status cvvdp_push_frame(cvvdp_session *session, const cvvdp_frame *test,
                                        const cvvdp_frame *ref);

/* Adds `count` frames at once: test[i] with ref[i], in order. The same as
 * calling cvvdp_push_frame for each; for a whole video already in memory.
 * With a heatmap, the heatmap frames can all be received after finish, but
 * until then the session keeps every one in memory (8-bit RGB: about 25 MB
 * per 4K frame, so 1.2 GB for 50). For long videos, push a few at a time and
 * receive in between. */
CVVDP_API cvvdp_status cvvdp_push_frames(cvvdp_session *session, const cvvdp_frame *test,
                                         const cvvdp_frame *ref, size_t count);

/* Scores the frames still waiting and returns the JOD of the whole video (or
 * of the image, if one frame was pushed), or NaN if it fails (check with
 * isnan() from <math.h>). After this no more frames can be pushed; the last
 * heatmap frames can still be received, and the distogram read. */
CVVDP_API double cvvdp_session_finish(cvvdp_session *session);

/* Frees the session (finished or not), and everything read from it. */
CVVDP_API void cvvdp_session_close(cvvdp_session *session);

/* Each frame's quality Q, before pooling over frames (the JOD comes from
 * these), after cvvdp_session_finish: *q points to *frames values (1 for an
 * image), owned by the session and valid until cvvdp_session_close. */
CVVDP_API cvvdp_status cvvdp_session_frame_q(cvvdp_session *session, const float **q,
                                             int *frames);

/* ---- Different frame rates ----------------------------------------------------------- */

/* The rate to compare a test at test_fps with a reference at ref_fps, as the
 * official --temp-resample chooses it: for whole-number rates the smallest
 * rate both divide into (test_fps * ref_fps / gcd), at most max_fps (the
 * official default is 166); otherwise max_fps. Returns 0 if either rate is
 * above max_fps.
 * The caller then pushes one pair per step i at that rate R, each side's
 * frame floor((i + 0.5) * fps / R) (the frame showing at the middle of the
 * step; frames repeat when R is higher than the video's rate), and sets both
 * formats' fps to R. */
CVVDP_API double cvvdp_get_resample_rate(double test_fps, double ref_fps, double max_fps);

/* ---- Heatmaps ------------------------------------------------------------------------ */

/* One heatmap frame: the frame's differences, coloured, over its tone-mapped
 * reference; 8-bit RGB, interleaved, the video's size. */
typedef struct cvvdp_heatmap_frame {
    int frame;                  /* which frame it belongs to, from 0 */
    int width, height;
    const unsigned char *rgb;   /* width x height pixels, 3 bytes each */
    ptrdiff_t stride;           /* bytes from one row to the next */
} cvvdp_heatmap_frame;

/* Gives the next heatmap frame, in frame order, if one is ready:
 *   CVVDP_OK     `heatmap_frame` is the next frame. It belongs to the session and
 *                stays valid until the next call on the session (receive,
 *                push, finish or close): copy or write it out before then.
 *   CVVDP_AGAIN  none ready yet: push more frames, or finish.
 *   CVVDP_END    every frame's heatmap has been received (after finish).
 * Only for sessions whose config asked for a heatmap. */
CVVDP_API cvvdp_status cvvdp_receive_heatmap_frame(cvvdp_session *session,
                                                   cvvdp_heatmap_frame *heatmap_frame);

/* ---- Distogram data ------------------------------------------------------------------ */

/* Each frame's quality (Q) per channel and spatial band: the data the official
 * distogram is drawn from (scripts/plot_distogram.py draws it), and what it
 * needs to turn Q into JODs. */
typedef struct cvvdp_distogram {
    int frames;                     /* 1 for an image */
    int channels;                   /* 4 (A-sust, RG, YV, A-trans); 3 for an image */
    int bands;                      /* spatial bands, the last the baseband */
    const double *band_frequencies; /* [bands], cycles per degree */
    const float *q;                 /* [frames][channels][bands]:
                                       q[(frame * channels + channel) * bands + band] */
    /* The model's weights and JOD conversion, for drawing it. */
    double baseband_weight[4];      /* per channel */
    double ch_chrom_w, ch_trans_w;  /* chromatic and transient channel weights */
    double jod_a, jod_exp;          /* the JOD regression */
} cvvdp_distogram;

/* Gives the distogram data, after cvvdp_session_finish. It belongs to the
 * session and stays valid until cvvdp_session_close. Only for sessions whose
 * config set distogram = 1. */
CVVDP_API cvvdp_status cvvdp_session_distogram(cvvdp_session *session,
                                               cvvdp_distogram *distogram);

/* ---- Threads ------------------------------------------------------------------------- *
 *
 * A context and its sessions are used by one thread at a time. For now only
 * one GPU can be used at once: Halide's CUDA runtime keeps one CUDA context
 * for the whole program, so creating a context on a second CUDA GPU while
 * one exists fails (CVVDP_ERROR_DEVICE).
 */

#ifdef __cplusplus
}
#endif

#endif /* CVVDP_H */
