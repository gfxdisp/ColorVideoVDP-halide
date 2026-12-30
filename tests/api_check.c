/* api_check: checks the cvvdp library through its C interface
 * (include/cvvdp.h), from plain C.
 *
 * It makes a small video in memory (a moving pattern as the reference, the
 * same with deterministic noise as the test; 640x360, Y'CbCr 4:2:0, 8-bit, 12
 * frames at 25 fps: more than the 9-frame temporal filter, so both the kept
 * frames and the frames scored as pushed are used) and writes it as .y4m
 * files, which cvvdp-halide reads with FFmpeg. Then, for versions 0.5.8 and
 * 0.6.0:
 *   1. streamed frame by frame (with a heatmap, if the build has them): the
 *      JOD matches cvvdp-halide's on the .y4m files, and every frame's
 *      heatmap is received, in order;
 *   2. pushed all at once (with the distogram): the same JOD, and the frame Q
 *      and distogram have one entry per frame;
 *   3. one frame (fps 0, scored as an image): matches cvvdp-halide on a
 *      one-frame video.
 * Then the display model: a changed display (a brighter peak) gives a
 * different JOD and shows in the session info; and the errors: an unknown
 * display name, a display with bad values, an unknown device, and a push
 * after finish.
 *
 * Usage: api_check <cvvdp-halide> <work dir>
 * Prints each check; exits 0 if all pass, 1 otherwise. */

#define _CRT_SECURE_NO_WARNINGS /* fopen, _popen on Windows */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cvvdp.h"

#ifdef _WIN32
#define popen _popen
#define pclose _pclose
#endif

enum { WIDTH = 640, HEIGHT = 360, FRAMES = 12 };
static const double FPS = 25.0;
/* Library vs program: the same pipelines on the same device; only the order
 * of the float sums can differ. */
static const double JOD_TOLERANCE = 1e-4;

static int g_failures = 0;

static void check(int ok, const char *what) {
    printf("%s  %s\n", ok ? "ok    " : "FAILED", what);
    if (!ok) {
        g_failures++;
    }
}

/* ---- The video ------------------------------------------------------------- */

/* Frame f's planes, Y then U then V (4:2:0), WIDTH x HEIGHT luma. */
typedef struct {
    unsigned char y[WIDTH * HEIGHT];
    unsigned char u[(WIDTH / 2) * (HEIGHT / 2)];
    unsigned char v[(WIDTH / 2) * (HEIGHT / 2)];
} yuv_frame;

static yuv_frame g_ref[FRAMES], g_test[FRAMES];

/* A pseudo-random number 0..255 from a seed (an LCG step), so the noise is
 * the same on every run. */
static unsigned next_random(unsigned *state) {
    *state = *state * 1664525u + 1013904223u;
    return (*state >> 24) & 0xff;
}

static unsigned char clamp_limited(int value) {
    return (unsigned char)(value < 16 ? 16 : value > 235 ? 235 : value);
}

static void make_video(void) {
    unsigned state = 12345;
    for (int f = 0; f < FRAMES; f++) {
        for (int y = 0; y < HEIGHT; y++) {
            for (int x = 0; x < WIDTH; x++) {
                /* Moving stripes over a gradient. */
                const int stripes = ((x + 4 * f) / 16 + y / 24) % 2 ? 40 : 0;
                const int luma = 40 + (x * 120) / WIDTH + stripes;
                const int noise = (int)(next_random(&state) % 13) - 6;
                g_ref[f].y[y * WIDTH + x] = clamp_limited(luma);
                g_test[f].y[y * WIDTH + x] = clamp_limited(luma + noise);
            }
        }
        for (int i = 0; i < (WIDTH / 2) * (HEIGHT / 2); i++) {
            const int x = i % (WIDTH / 2);
            g_ref[f].u[i] = g_test[f].u[i] = (unsigned char)(128 + (x * 40) / (WIDTH / 2) - 20);
            g_ref[f].v[i] = (unsigned char)(128 + f);
            g_test[f].v[i] = (unsigned char)(128 + f + (int)(next_random(&state) % 5) - 2);
        }
    }
}

/* Writes frames [0, count) as a .y4m file. Returns 0 on error. */
static int write_y4m(const char *path, const yuv_frame *frames, int count) {
    FILE *file = fopen(path, "wb");
    if (file == NULL) {
        printf("can't write %s\n", path);
        return 0;
    }
    fprintf(file, "YUV4MPEG2 W%d H%d F25:1 Ip A1:1 C420jpeg\n", WIDTH, HEIGHT);
    for (int f = 0; f < count; f++) {
        fprintf(file, "FRAME\n");
        fwrite(&frames[f], sizeof(yuv_frame), 1, file);
    }
    return fclose(file) == 0;
}

/* Frame f as the library takes it. */
static cvvdp_frame as_frame(const yuv_frame *frame) {
    cvvdp_frame out = {0};
    out.planes[0] = frame->y;
    out.planes[1] = frame->u;
    out.planes[2] = frame->v;
    out.row_strides[0] = WIDTH;
    out.row_strides[1] = WIDTH / 2;
    out.row_strides[2] = WIDTH / 2;
    return out;
}

/* ---- The program ----------------------------------------------------------- */

/* cvvdp-halide's JOD for test vs ref with release `version`, or NaN. */
static double program_jod(const char *exe, const char *test, const char *ref, const char *version) {
    char command[2048];
    /* On Windows popen runs cmd /c, which drops the outer quotes. */
#ifdef _WIN32
    snprintf(command, sizeof(command), "\"\"%s\" -t \"%s\" -r \"%s\" --metric %s\"", exe, test, ref,
             version);
#else
    snprintf(command, sizeof(command), "\"%s\" -t \"%s\" -r \"%s\" --metric %s", exe, test, ref,
             version);
#endif
    FILE *output = popen(command, "r");
    if (output == NULL) {
        return NAN;
    }
    double jod = NAN;
    char line[512];
    while (fgets(line, sizeof(line), output) != NULL) {
        if (strncmp(line, "JOD:", 4) == 0) {
            jod = atof(line + 4);
        }
    }
    pclose(output);
    return jod;
}

/* ---- The checks ------------------------------------------------------------ */

static cvvdp_format video_format(double fps) {
    cvvdp_format format = {0};
    format.width = WIDTH;
    format.height = HEIGHT;
    format.fps = fps;
    format.layout = CVVDP_YUV420;
    format.bit_depth = 8;
    format.colour_space = CVVDP_BT709;
    format.sample_type = CVVDP_SAMPLES_UINT;
    return format;
}

/* Check 1: frame by frame, receiving the heatmap frames as they come.
 * Returns the JOD (NaN on error). */
static double streamed_jod(const char *version, int *heatmap_frames,
                           int *heatmap_in_order) {
    cvvdp_config config;
    cvvdp_config_init(&config);
    config.version = version;
    config.heatmap = CVVDP_HEATMAP_THRESHOLD;
    const cvvdp_format format = video_format(FPS);
    cvvdp_session *session = cvvdp_session_open(&config, &format, NULL);
    if (session == NULL && cvvdp_last_status() == CVVDP_ERROR_UNSUPPORTED) {
        config.heatmap = CVVDP_HEATMAP_NONE; /* built without heatmaps */
        session = cvvdp_session_open(&config, &format, NULL);
    }
    if (session == NULL) {
        printf("open failed: %s\n", cvvdp_last_error());
        return NAN;
    }
    printf("Device: %s\n", cvvdp_session_device(session));
    *heatmap_frames = config.heatmap == CVVDP_HEATMAP_NONE ? -1 : 0;
    *heatmap_in_order = 1;
    cvvdp_heatmap_frame heatmap_frame;
    for (int f = 0; f < FRAMES; f++) {
        const cvvdp_frame test = as_frame(&g_test[f]);
        const cvvdp_frame ref = as_frame(&g_ref[f]);
        if (cvvdp_push_frame(session, &test, &ref) != CVVDP_OK) {
            printf("push failed: %s\n", cvvdp_last_error());
            cvvdp_session_close(session);
            return NAN;
        }
        while (config.heatmap != CVVDP_HEATMAP_NONE &&
               cvvdp_receive_heatmap_frame(session, &heatmap_frame) == CVVDP_OK) {
            *heatmap_in_order &= heatmap_frame.frame == *heatmap_frames &&
                                 heatmap_frame.width == WIDTH && heatmap_frame.height == HEIGHT;
            (*heatmap_frames)++;
        }
    }
    const double jod = cvvdp_session_finish(session);
    if (isnan(jod)) {
        printf("finish failed: %s\n", cvvdp_last_error());
    }
    if (config.heatmap != CVVDP_HEATMAP_NONE) {
        cvvdp_status status;
        while ((status = cvvdp_receive_heatmap_frame(session, &heatmap_frame)) == CVVDP_OK) {
            *heatmap_in_order &= heatmap_frame.frame == *heatmap_frames;
            (*heatmap_frames)++;
        }
        *heatmap_in_order &= status == CVVDP_END;
    }
    cvvdp_session_close(session);
    return jod;
}

/* Check 2: all at once, with the distogram. Returns the JOD (NaN on error);
 * *sizes_ok says if the frame Q and distogram have FRAMES frames. */
static double all_at_once_jod(const char *version, int *sizes_ok) {
    cvvdp_config config;
    cvvdp_config_init(&config);
    config.version = version;
    config.distogram = 1;
    const cvvdp_format format = video_format(FPS);
    cvvdp_session *session = cvvdp_session_open(&config, &format, NULL);
    if (session == NULL) {
        printf("open failed: %s\n", cvvdp_last_error());
        return NAN;
    }
    static cvvdp_frame tests[FRAMES], refs[FRAMES];
    for (int f = 0; f < FRAMES; f++) {
        tests[f] = as_frame(&g_test[f]);
        refs[f] = as_frame(&g_ref[f]);
    }
    double jod = NAN;
    if (cvvdp_push_frames(session, tests, refs, FRAMES) == CVVDP_OK) {
        jod = cvvdp_session_finish(session);
    }
    if (isnan(jod)) {
        printf("failed: %s\n", cvvdp_last_error());
    }
    const float *q = NULL;
    int frames = 0;
    cvvdp_distogram distogram;
    *sizes_ok = cvvdp_session_frame_q(session, &q, &frames) == CVVDP_OK && frames == FRAMES &&
                cvvdp_session_distogram(session, &distogram) == CVVDP_OK &&
                distogram.frames == FRAMES && distogram.channels == 4 && distogram.bands > 0;

    /* And the error check: a push after finish. */
    const cvvdp_status late = cvvdp_push_frame(session, &tests[0], &refs[0]);
    check(late == CVVDP_ERROR_STATE && cvvdp_last_error()[0] != '\0',
          "a push after finish is CVVDP_ERROR_STATE, with a message");
    cvvdp_session_close(session);
    return jod;
}

/* Check 3: one frame, as an image. Returns the JOD (NaN on error). */
static double image_jod(const char *version) {
    cvvdp_config config;
    cvvdp_config_init(&config);
    config.version = version;
    const cvvdp_format format = video_format(0.0);
    cvvdp_session *session = cvvdp_session_open(&config, &format, NULL);
    if (session == NULL) {
        printf("open failed: %s\n", cvvdp_last_error());
        return NAN;
    }
    const cvvdp_frame test = as_frame(&g_test[0]);
    const cvvdp_frame ref = as_frame(&g_ref[0]);
    double jod = NAN;
    if (cvvdp_push_frame(session, &test, &ref) == CVVDP_OK) {
        jod = cvvdp_session_finish(session);
    }
    if (isnan(jod)) {
        printf("failed: %s\n", cvvdp_last_error());
    }
    cvvdp_session_close(session);
    return jod;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: api_check <cvvdp-halide> <work dir>\n");
        return 2;
    }
    const char *exe = argv[1];
    char test_path[1024], ref_path[1024], test1_path[1024], ref1_path[1024];
    snprintf(test_path, sizeof(test_path), "%s/test.y4m", argv[2]);
    snprintf(ref_path, sizeof(ref_path), "%s/ref.y4m", argv[2]);
    snprintf(test1_path, sizeof(test1_path), "%s/test_1frame.y4m", argv[2]);
    snprintf(ref1_path, sizeof(ref1_path), "%s/ref_1frame.y4m", argv[2]);
    make_video();
    if (!write_y4m(test_path, g_test, FRAMES) || !write_y4m(ref_path, g_ref, FRAMES) ||
        !write_y4m(test1_path, g_test, 1) || !write_y4m(ref1_path, g_ref, 1)) {
        return 1;
    }

    printf("Library: %s (%s)\nVersions: %s\nDevices: %s\n\n", cvvdp_library_version(),
           cvvdp_library_path(), cvvdp_versions(), cvvdp_devices());
    check(strcmp(cvvdp_library_version(), CVVDP_VERSION) == 0,
          "the library's release is the header's (cvvdp_library_version)");
    check(cvvdp_library_path()[0] != '\0', "the library knows its file (cvvdp_library_path)");

    const char *versions[2] = {"0.5.8", "0.6.0"};
    for (int v = 0; v < 2; v++) {
        const char *version = versions[v];
        char what[256];
        printf("Release %s\n", version);
        const double program = program_jod(exe, test_path, ref_path, version);
        int heatmap_frames = 0, heatmap_in_order = 0;
        const double streamed = streamed_jod(version, &heatmap_frames, &heatmap_in_order);
        snprintf(what, sizeof(what), "streamed: JOD %.6f, program %.6f", streamed, program);
        check(fabs(streamed - program) < JOD_TOLERANCE, what);
        if (heatmap_frames >= 0) {
            snprintf(what, sizeof(what), "heatmap: %d frames received, in order", heatmap_frames);
            check(heatmap_frames == FRAMES && heatmap_in_order, what);
        }

        int sizes_ok = 0;
        const double all = all_at_once_jod(version, &sizes_ok);
        snprintf(what, sizeof(what), "all at once: JOD %.6f", all);
        check(fabs(all - streamed) < JOD_TOLERANCE, what);
        check(sizes_ok, "frame Q and distogram: one entry per frame");

        const double image = image_jod(version);
        const double program_image = program_jod(exe, test1_path, ref1_path, version);
        snprintf(what, sizeof(what), "one frame (an image): JOD %.6f, program %.6f", image,
                 program_image);
        check(fabs(image - program_image) < JOD_TOLERANCE, what);
        printf("\n");
    }

    /* A changed display: standard_4k at 1000 cd/m^2 instead of 200. */
    printf("Display model\n");
    const cvvdp_format format = video_format(FPS);
    cvvdp_display_model display;
    check(cvvdp_display_model_init(&display, NULL, NULL) == CVVDP_OK &&
              strcmp(display.name, "standard_4k") == 0 && display.max_luminance == 200.0,
          "init with NULL: standard_4k, 200 cd/m^2");
    display.max_luminance = 1000.0;
    cvvdp_config config;
    cvvdp_config_init(&config);
    config.display = &display;
    cvvdp_session *session = cvvdp_session_open(&config, &format, NULL);
    double brighter = NAN;
    if (session != NULL) {
        check(strstr(cvvdp_session_info(session), "Lpeak=1000") != NULL,
              "the session info shows Lpeak=1000");
        static cvvdp_frame tests[FRAMES], refs[FRAMES];
        for (int f = 0; f < FRAMES; f++) {
            tests[f] = as_frame(&g_test[f]);
            refs[f] = as_frame(&g_ref[f]);
        }
        if (cvvdp_push_frames(session, tests, refs, FRAMES) == CVVDP_OK) {
            brighter = cvvdp_session_finish(session);
        }
        cvvdp_session_close(session);
    }
    int ignored = 0;
    const double standard = all_at_once_jod("0.5.8", &ignored);
    char what[256];
    snprintf(what, sizeof(what), "1000 cd/m^2: JOD %.6f, differs from 200 cd/m^2's %.6f",
             brighter, standard);
    check(!isnan(brighter) && fabs(brighter - standard) > 1e-3, what);

    /* The errors: NULL (or a status) with the status and a message. */
    printf("\nErrors\n");
    cvvdp_display_model unknown;
    check(cvvdp_display_model_init(&unknown, "no_such_display", NULL) == CVVDP_ERROR_ARGUMENT &&
              strstr(cvvdp_last_error(), "no_such_display") != NULL,
          "an unknown display: CVVDP_ERROR_ARGUMENT, a message naming it");
    display.contrast = 0.0;
    session = cvvdp_session_open(&config, &format, NULL);
    check(session == NULL && cvvdp_last_status() == CVVDP_ERROR_ARGUMENT &&
              strstr(cvvdp_last_error(), "contrast") != NULL,
          "a display with contrast 0: NULL, CVVDP_ERROR_ARGUMENT, a message about contrast");
    cvvdp_session_close(session);
    cvvdp_config_init(&config);
    config.device = "gpu7";
    session = cvvdp_session_open(&config, &format, NULL);
    check(session == NULL && cvvdp_last_status() == CVVDP_ERROR_ARGUMENT &&
              strstr(cvvdp_last_error(), "gpu7") != NULL,
          "an unknown device: NULL, CVVDP_ERROR_ARGUMENT, a message naming it");
    cvvdp_session_close(session);

    printf("\n%s (%d failed)\n", g_failures == 0 ? "All passed" : "Some FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
