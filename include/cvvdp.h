/*
 * cvvdp.h: the C interface of the cvvdp-halide library, cvvdp (cvvdp.dll on
 * Windows, libcvvdp.so on Linux, libcvvdp.dylib on macOS, or the static
 * library of the same name). The command-line program built on it is
 * cvvdp-halide.
 *
 * cvvdp-halide computes ColorVideoVDP, a full-reference metric of image and
 * video quality: it predicts how visible the differences between a test and
 * a reference are, in JOD units (just-objectionable differences; 10 means no
 * visible difference). It gives the same JODs as pycvvdp, the PyTorch code
 * (https://github.com/gfxdisp/ColorVideoVDP), for its versions 0.5.8 and
 * 0.6.0, on the CPU or a GPU (CUDA, Metal, Vulkan or OpenCL).
 *
 * The library is written in C++ with Halide; this header is plain C, so it
 * can be used from C and C++, from Python through a thin wrapper, and later
 * from an FFmpeg filter. The library doesn't read or write files: the caller
 * decodes the videos (with FFmpeg, PyAV, OpenCV, ...) and pushes the frames
 * in memory. That keeps FFmpeg out of the library's dependencies.
 *
 * ---- Overview ---------------------------------------------------------------------
 *
 *   cvvdp_display_model  The display the frames are seen on, and how far
 *                  away: its peak brightness, contrast, ambient light, EOTF,
 *                  primaries, resolution and size. cvvdp_display_model_init()
 *                  fills one in from a named display (e.g. "standard_4k",
 *                  "standard_hdr_pq"); any field can then be changed.
 *
 *   cvvdp_config   How to score a comparison: the device to run on (CPU,
 *                  CUDA GPU, Metal, Vulkan or OpenCL), the version ("0.5.8" or
 *                  "0.6.0"), where to look for parameter files, the display
 *                  model, optional overrides, and the extra outputs wanted
 *                  (heatmap, distogram data). cvvdp_config_init() fills in
 *                  every default, so callers set only what they change. One
 *                  config can be used for many sessions.
 *
 *   cvvdp_format   A video's size, frame rate and pixel format (Y'CbCr
 *                  4:2:0, 4:2:2, 4:4:4 or RGB; 8-16 bit integers, or for
 *                  RGB also 16 or 32-bit floats; BT.709 or BT.2020).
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
 * Devices: a session sets its GPU up when it opens (the first time: the GPU's
 * driver context and the pipelines' kernels, which takes a moment), and
 * that stays set up for the next sessions. When the last open session on a
 * GPU closes, the GPU memory the sessions used is given back (see
 * cvvdp_session_close).
 *
 * Errors: cvvdp_session_open returns the new session, or NULL if it fails; cvvdp_session_finish returns the JOD, or NaN if it
 * fails (a JOD is never NaN); the other functions return a cvvdp_status,
 * CVVDP_OK (0) on success. After a failure, cvvdp_last_error() says what went
 * wrong, and cvvdp_last_status() gives its cvvdp_status. The library never
 * prints anything and never exits the program.
 *
 * ---- Example ------------------------------------------------------------------------
 *
 * Two sessions with different video formats, on the same GPU: the first
 * streams a 4K HDR video frame by frame on a brighter HDR display than the
 * standard one, and saves its heatmap; the second scores a 1080p RGB video
 * that is already in memory, all at once, and reads its distogram data.
 *
 *     #include "cvvdp.h"
 *
 *     // ---- Session 1: a 4K HDR video, streamed frame by frame, with a heatmap ----
 *
 *     cvvdp_display_model hdr_display;
 *     cvvdp_display_model_init(&hdr_display, "standard_hdr_pq", NULL);
 *     hdr_display.max_luminance = 4000;                 // a brighter TV
 *     hdr_display.E_ambient = 50;                       // in a lit room
 *
 *     cvvdp_config hdr_config;
 *     cvvdp_config_init(&hdr_config);                  // every default filled in
 *     hdr_config.device = "cuda";
 *     hdr_config.version = "0.6.0";
 *     hdr_config.display = &hdr_display;
 *     hdr_config.heatmap = CVVDP_HEATMAP_THRESHOLD;
 *
 *     cvvdp_format hdr_format = { .width = 3840, .height = 2160, .fps = 60.0,
 *                                 .layout = CVVDP_YUV420, .bit_depth = 10,
 *                                 .colour_space = CVVDP_BT2020 };
 *
 *     // NULL reference format: the same as the test's
 *     cvvdp_session *session = cvvdp_session_open(&hdr_config, &hdr_format, NULL);
 *     if (session == NULL) {
 *         fprintf(stderr, "error: %s\n", cvvdp_last_error());
 *         return 1;
 *     }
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
 *     sdr_config.device    = "cuda";                   // already set up by session 1
 *     sdr_config.version   = "0.5.8";
 *     sdr_config.distogram = 1;
 *
 *     cvvdp_format sdr_format = { .width = 1920, .height = 1080, .fps = 25.0,
 *                                 .layout = CVVDP_RGB, .bit_depth = 8,
 *                                 .colour_space = CVVDP_BT709 };
 *
 *     cvvdp_frame test_frames[50], ref_frames[50];      // filled in by the caller
 *     session = cvvdp_session_open(&sdr_config, &sdr_format, NULL);
 *     cvvdp_push_frames(session, test_frames, ref_frames, 50);
 *     jod = cvvdp_session_finish(session);
 *     printf("SDR video JOD: %.4f\n", jod);
 *
 *     cvvdp_distogram distogram;                        // owned by the session
 *     cvvdp_session_distogram(session, &distogram);
 *     save_distogram(&distogram);                       // read it before closing
 *     cvvdp_session_close(session);                     // the last one: GPU memory given back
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

/* ---- Version ----------------------------------------------------------------------- */

/* The cvvdp-halide release this header belongs to. This is the one place the
 * version is set: CMakeLists.txt reads it from here (for the program, the
 * Python package check and cvvdp.pc). */
#define CVVDP_VERSION_MAJOR 0
#define CVVDP_VERSION_MINOR 6
#define CVVDP_VERSION_PATCH 0
#define CVVDP_VERSION_STR_(x) #x
#define CVVDP_VERSION_STR(x) CVVDP_VERSION_STR_(x)
/* "0.6.0" */
#define CVVDP_VERSION                                                                    \
    CVVDP_VERSION_STR(CVVDP_VERSION_MAJOR) "." CVVDP_VERSION_STR(CVVDP_VERSION_MINOR) "." \
        CVVDP_VERSION_STR(CVVDP_VERSION_PATCH)

/* The release of the library actually loaded: its CVVDP_VERSION when it was
 * built. A program built against this header can compare the two, e.g.
 * strcmp(cvvdp_library_version(), CVVDP_VERSION) != 0, to find out that it
 * runs with a different version of the library (an older copy found first on
 * the library search path, say), and warn. A static string: don't free it. */
CVVDP_API const char *cvvdp_library_version(void);

/* The path of the loaded library file, in UTF-8 (e.g.
 * "/usr/local/lib/libcvvdp.so"), for such a warning; "" if it can't be
 * found. A static string: don't free it. */
CVVDP_API const char *cvvdp_library_path(void);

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

/* The versions, space-separated: "0.5.8 0.6.0", the default first. A static
 * string: don't free it. */
CVVDP_API const char *cvvdp_versions(void);

/* The display models, space-separated: those in every display_models.json
 * found from config_paths and next to the library (see Display models
 * below; NULL: none). Valid until the next call of cvvdp_displays in
 * the same thread; "" if a file can't be read (cvvdp_last_error says why). */
CVVDP_API const char *cvvdp_displays(const char *const *config_paths);

/* The devices this build can use on this machine, e.g. "cpu cuda:0 cuda:1".
 * Probes the GPUs the first time it's called. */
CVVDP_API const char *cvvdp_devices(void);

/* ---- Display models ------------------------------------------------------------------ */

/* A video's colour space (cvvdp_format.colour_space): for Y'CbCr, the
 * matrix to R'G'B'. (A display's primaries are its rgb2xyz matrix.) */
typedef enum cvvdp_colour_space {
    CVVDP_BT709,   /* the same primaries as sRGB */
    CVVDP_BT2020,  /* non-constant luminance (FFmpeg's bt2020nc) */
    CVVDP_BT601    /* standard definition (FFmpeg's bt470bg and smpte170m). The
                      official reads these as BT.709, so its JOD differs */
} cvvdp_colour_space;

/* A Y'CbCr video's range (cvvdp_format.range); R'G'B' is always full range. */
typedef enum cvvdp_range {
    CVVDP_RANGE_LIMITED = 0,  /* black 16, white 235 at 8 bits (FFmpeg's "tv"
                                 range; almost all video; the default) */
    CVVDP_RANGE_FULL          /* black 0, white 255 at 8 bits (FFmpeg's "pc" range,
                                 and its yuvj formats). The official reads these as
                                 limited range, so its JOD differs */
} cvvdp_range;

/* How a display turns its pixel values into light (the official's EOTF). */
typedef enum cvvdp_eotf {
    CVVDP_EOTF_SRGB = 0,
    CVVDP_EOTF_PQ = 1,      /* HDR: absolute, values map to cd/m^2 */
    CVVDP_EOTF_HLG = 2,     /* HDR, with the HLG system gamma */
    CVVDP_EOTF_LINEAR = 3,  /* the values are already linear */
    CVVDP_EOTF_GAMMA = 4    /* value^gamma */
} cvvdp_eotf;

/* A display, and where the viewer sits. The fields are named as in the
 * official's display_models.json (pycvvdp/vvdp_data). Fill it with
 * cvvdp_display_model_init, then change what's needed; the session copies it
 * when it opens. */
typedef struct cvvdp_display_model {
    const char *name;               /* shown in cvvdp_session_info, e.g. "standard_4k" */

    /* Photometry: Eq. 1 of the ColorVideoVDP paper. */
    double max_luminance;           /* peak luminance, cd/m^2 */
    double contrast;                /* peak / black luminance (a display the official
                                       gives by min_luminance has max/min here) */
    double E_ambient;               /* ambient light, lux */
    double k_refl;                  /* screen reflectivity (the official default 0.005) */
    cvvdp_eotf EOTF;
    double gamma;                   /* the exponent, for CVVDP_EOTF_GAMMA only */
    double exposure;                /* the linear colour is multiplied by this before the
                                       display's limits (pycvvdp's exposure); 1: none */
    double rgb2xyz[3][3];           /* the display's primaries: linear RGB -> CIE XYZ,
                                       rows X, Y, Z (the colour space's RGB2X, RGB2Y and
                                       RGB2Z in color_spaces.json) */

    /* Geometry: gives the pixels per visual degree. */
    int resolution[2];              /* width, height in pixels */
    double viewing_distance_meters;
    double diagonal_size_inches;    /* the screen's diagonal; 0 if given by fov_diagonal */
    double fov_diagonal;            /* the diagonal field of view in degrees (headsets);
                                       0 if given by diagonal_size_inches */
    double pixels_per_degree;       /* > 0: used instead of the geometry above (the
                                       program's --pix-per-deg); 0: from it */
} cvvdp_display_model;

/* Fills `display` with a named display's values (NULL: "standard_4k").
 *
 * The displays are read from JSON files when this is called, as the
 * official reads them: display_models.json, with color_spaces.json for the
 * colour space names (both in the official's format; copies of the
 * official's are installed next to the library). config_paths is NULL, or a
 * NULL-terminated list of files and folders (pycvvdp's --config-paths). The
 * files are looked for as pycvvdp does: config_paths entries that are files
 * named like them (e.g. my_display_models.json starts with display_models
 * and ends with .json), then in config_paths' folders, then the CVVDP_PATH
 * environment variable (a file or a folder), then next to the library.
 * Unlike pycvvdp, which reads only the first file found, every file found is
 * read: a display or colour space comes from the first file that has it, so
 * your own file can add displays (or replace ones of the same name) and
 * still use the library's. An entry of config_paths that doesn't exist is
 * an error, as in pycvvdp.
 *
 * Returns CVVDP_ERROR_ARGUMENT, and leaves `display` as it was, if there is
 * no such display or a file can't be read (cvvdp_last_error says which).
 * display->name stays valid for the whole program. */
CVVDP_API cvvdp_status cvvdp_display_model_init(cvvdp_display_model *display, const char *name,
                                                const char *const *config_paths);

/* ---- The config ---------------------------------------------------------------------- */

/* How the frames before the first are filled for the temporal filters. */
typedef enum cvvdp_temp_padding {
    CVVDP_PADDING_DEFAULT = 0,   /* the version's parameter file's (temp_padding):
                                    0.5.8 replicate, 0.6.0 symmetric */
    CVVDP_PADDING_REPLICATE,
    CVVDP_PADDING_SYMMETRIC
} cvvdp_temp_padding;

/* The heatmap's look (as the program's --heatmap). */
typedef enum cvvdp_heatmap_type {
    CVVDP_HEATMAP_NONE = 0,          /* no heatmap */
    CVVDP_HEATMAP_RAW,
    CVVDP_HEATMAP_THRESHOLD,         /* 0-1 JOD */
    CVVDP_HEATMAP_SUPRA_THRESHOLD    /* 0-3 JOD */
} cvvdp_heatmap_type;

/* Scaling the frames to the display's resolution before comparing (as the
 * program's --full-screen-resize), with this filter. Test and reference can
 * then have different sizes: each is scaled if its own size differs. */
typedef enum cvvdp_resize {
    CVVDP_RESIZE_NONE = 0,     /* compare at the video's own size */
    CVVDP_RESIZE_NEAREST,
    CVVDP_RESIZE_BILINEAR,
    CVVDP_RESIZE_BICUBIC,
    CVVDP_RESIZE_AREA
} cvvdp_resize;

/* How to score a comparison. Fill it with cvvdp_config_init, then change
 * only what's needed. The strings and the display are copied when a session
 * is opened, so they only need to live until then. */
typedef struct cvvdp_config {
    /* Where it runs (as the program's --device):
     *   "auto"    a GPU if there is one (CUDA, then Metal, then Vulkan, then
     *             OpenCL), else the CPU (the default). A CUDA GPU older than
     *             compute capability 6.1 is skipped
     *   "cpu"     the CPU
     *   "cuda"    the first NVIDIA GPU (= "cuda:0"); "cuda:N" GPU number N, as
     *             nvidia-smi numbers them
     *   "metal"   the Mac's GPU
     *   "vulkan"  the first GPU with a Vulkan 1.3 driver
     *   "opencl"  the first OpenCL GPU (= "opencl:0"); "opencl:N" GPU number
     *             N of the first OpenCL platform (experimental; needs a GPU
     *             with float16, cl_khr_fp16)
     * Images (fps 0) always run on the CPU, and don't set a GPU up. */
    const char *device;

    /* The model. */
    const char *version;      /* "0.5.8" (default) or "0.6.0" (as the program's --metric).
                                 Its parameters are read when a session opens, as
                                 pycvvdp reads them: 0.6.0 from the first
                                 cvvdp_parameters.json found (config_paths, as for the
                                 display files, CVVDP_PATH, then next to the library);
                                 0.5.8 from cvvdp_parameters-0_5_8.json next to the
                                 library. A file with a setting the library can't
                                 follow (e.g. dclamp_type "hard") is refused. */
    const char *const *config_paths;  /* NULL (default), or a NULL-terminated list of
                                         files and folders to find the parameter file
                                         (and, with display NULL, the display files) in;
                                         see cvvdp_display_model_init */
    const cvvdp_display_model *display;  /* NULL (default): "standard_4k", read from the
                                            display files (see config_paths) */
    cvvdp_temp_padding temp_padding;  /* --temp-padding; default: the version's */
    cvvdp_resize full_screen_resize;  /* default CVVDP_RESIZE_NONE; otherwise frames whose
                                         size differs from the display's are scaled to it */

    /* Extra outputs (they don't change the JOD). */
    cvvdp_heatmap_type heatmap;  /* default CVVDP_HEATMAP_NONE; receive the frames
                                    with cvvdp_receive_heatmap_frame */
    int distogram;               /* 1: keep the distogram data, read it with
                                    cvvdp_session_distogram; default 0 */

    /* 1: a display-model preview instead of a comparison (as the program's
     * --metric dm-preview, and pycvvdp's): the session only runs the display
     * model on each frame pair, and gives the results back through
     * cvvdp_receive_preview_frame. No metric is computed, so
     * cvvdp_session_finish returns 0. Can't be combined with a heatmap or
     * the distogram. Default 0. */
    int display_preview;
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

/* What a frame's samples are. */
typedef enum cvvdp_sample_type {
    CVVDP_SAMPLES_UINT = 0,  /* unsigned integers (the default) */
    CVVDP_SAMPLES_FLOAT      /* IEEE floats: RGB only */
} cvvdp_sample_type;

/* A video's format. Test and reference must have the same fps, and the same
 * width and height unless the config's full_screen_resize is set; their
 * layout, sample type, bit depth and colour space may differ (e.g. a PNG
 * sequence against an H.264 video). To compare videos with different frame
 * rates, see cvvdp_get_resample_rate. */
typedef struct cvvdp_format {
    int width, height;                /* in pixels */
    double fps;                       /* frames per second; ignored for an image */
    cvvdp_layout layout;
    int bit_depth;                    /* bits per sample: Y'CbCr 8 to 16; RGB 8 or 16
                                         (unsigned), or 16 or 32 (float) */
    cvvdp_colour_space colour_space;  /* Y'CbCr: its matrix; unused for RGB (the
                                         display's primaries are used) */
    cvvdp_sample_type sample_type;    /* default (0) CVVDP_SAMPLES_UINT */
    cvvdp_range range;                /* Y'CbCr: its range, default (0)
                                         CVVDP_RANGE_LIMITED; unused for RGB */
} cvvdp_format;

/* One frame in memory, as a decoder gives it: display-encoded values (not
 * linear), in the format's range for Y'CbCr, full range for RGB; or, for a display
 * whose EOTF is CVVDP_EOTF_LINEAR, linear values in cd/m^2 (float RGB).
 * Samples are in the machine's byte order:
 *   unsigned 8-bit: 1 byte; 9-16 bits: 2 bytes, for Y'CbCr with the value in
 *     the low bits (as FFmpeg's yuv420p10le etc.); 16-bit RGB uses the full
 *     0-65535 range (as FFmpeg's rgb48 and 16-bit PNGs)
 *   float 16 (half) or 32 bits: 0 to 1 for display-encoded values, as the
 *     official takes float arrays
 *
 * Where the samples are:
 *   planes[0..2]       Y', Cb, Cr; for RGB only planes[0] is used
 *   row_strides[0..2]  bytes from one row of the plane to the next (may be
 *                      more than the row's width, for padding; for RGB, any
 *                      value: see below)
 *   pixel_stride       RGB only: bytes from one pixel to the next along a row
 *   channel_stride     RGB only: bytes from a pixel's R to its G, and G to B
 * Sample (x, y, channel) of an RGB frame is at
 *   planes[0] + y * row_strides[0] + x * pixel_stride + channel * channel_stride
 * bytes. pixel_stride and channel_stride 0 mean interleaved RGBRGB... (3
 * samples and 1 sample). Interleaved frames are read where they are; others
 * (e.g. planar R, G, B, as a C x H x W array) are first copied into
 * interleaved order by the library. Strides can be negative (a flipped view).
 *
 * The library only reads the frame during the push call and keeps no
 * pointer to it. */
typedef struct cvvdp_frame {
    const void *planes[3];
    ptrdiff_t row_strides[3];
    ptrdiff_t pixel_stride;
    ptrdiff_t channel_stride;
} cvvdp_frame;

/* ---- Sessions ------------------------------------------------------------------------ */

typedef struct cvvdp_session cvvdp_session; /* opaque */

/* Opens a session: one comparison of a test (in test_format) against a
 * reference (in ref_format; NULL: the same as test_format), scored as
 * `config` says (NULL: all defaults). Sets the config's device up if it
 * isn't already (see Devices at the top), and allocates the session's memory
 * there (at 4K, its ring buffers alone are about 850 MB).
 * Returns the new session, or NULL if it fails: e.g. an unknown display, no
 * such device (CVVDP_ERROR_DEVICE), out of GPU memory, or
 * (CVVDP_ERROR_UNSUPPORTED) a heatmap asked for when the library was built
 * without them. */
CVVDP_API cvvdp_session *cvvdp_session_open(const cvvdp_config *config,
                                            const cvvdp_format *test_format,
                                            const cvvdp_format *ref_format);

/* The device the session runs on, e.g. "cuda:0" when the config said "auto";
 * "cpu" for an image (fps 0). Belongs to the session. */
CVVDP_API const char *cvvdp_session_device(const cvvdp_session *session);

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

/* Frees the session (finished or not), and everything read from it. If it
 * was the last open session on its GPU, the GPU memory the sessions used
 * (which the library keeps for reuse while sessions run) is given back to
 * the driver; the GPU itself stays set up for the next session (for Vulkan
 * it's released too). */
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

/* ---- Display-model preview ----------------------------------------------------------- */

/* One frame pair after the display model (a config with display_preview 1):
 * the light the metric sees, emitted by the display plus the ambient light
 * it reflects, as linear RGB with BT.709 primaries in cd/m^2 (as pycvvdp's
 * dm-preview writes it), after full_screen_resize. The values come from the
 * metric's own colour stage, which keeps them as float16: about 3
 * significant digits. */
typedef struct cvvdp_preview_frame {
    int frame;                /* which frame it belongs to, from 0 */
    int width, height;        /* the size compared at (the display's, if resized) */
    const float *test;        /* width x height pixels, 3 floats (R, G, B) each */
    const float *ref;         /* the same for the reference */
    ptrdiff_t stride;         /* bytes from one row to the next, in both */
} cvvdp_preview_frame;

/* Gives the next frame pair's preview, in frame order, if one is ready:
 *   CVVDP_OK     `preview_frame` is the next frame. Its pixels belong to the
 *                session and stay valid until the next call on the session
 *                (receive, push, finish or close): copy or write them out
 *                before then.
 *   CVVDP_AGAIN  none ready yet: push more frames, or finish.
 *   CVVDP_END    every frame's preview has been received (after finish).
 * Each frame's preview is ready as soon as it's pushed. Only for sessions
 * whose config has display_preview 1. */
CVVDP_API cvvdp_status cvvdp_receive_preview_frame(cvvdp_session *session,
                                                   cvvdp_preview_frame *preview_frame);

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
 * A session is used by one thread at a time; different sessions can be used
 * by different threads. For now only one CUDA GPU can be used at once:
 * Halide's CUDA runtime keeps one CUDA context for the whole program, so
 * opening a session on another CUDA GPU while a session is open on one fails
 * (CVVDP_ERROR_DEVICE). Once those sessions are closed it can: the GPU in use
 * is released then, and the new one set up.
 */

#ifdef __cplusplus
}
#endif

#endif /* CVVDP_H */
