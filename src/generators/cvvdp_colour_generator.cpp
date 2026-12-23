// The ColorVideoVDP colour pipelines: stages 1-3, one image or video frame
// in, its A, RG, YV out.
//
//   cvvdp_colour_yuv_*  A video frame as Y'CbCr planes (any FFmpeg 8-16 bit
//                       4:2:0, 4:2:2 or 4:4:4 format).
//   cvvdp_colour_rgb_*  An image, or a frame of an RGB video or an image
//                       sequence, as interleaved R'G'B' (RGBRGB...).
// Each is built for 8-bit (_u8) and 16-bit (_u16) samples, and the RGB one
// also for float16 (_f16) and float32 (_f32) samples, because the type of a
// Halide input is fixed when the pipeline is compiled.
//
// Stages: 1 input -> display-encoded R'G'B' (0..1); 1b the optional
// full-screen resize (--full-screen-resize); 2 the display model -> linear
// RGB in cd/m^2; 3 RGB -> A, RG, YV ("DKLd65").
//
// The result goes into the output buffer main passes: for a video frame, its
// slot in the ring buffer (ring.sliced(3, slot)), so the frame is written
// straight into the ring with no copy; for an image, a (width, height, 3)
// buffer. The metric pipelines (cvvdp_metric_generator.cpp) take it from
// there. Each call does one video (test or reference), so the two can be in
// different formats.
//
// How generator inputs and outputs work:
//   - Every Input/Output member becomes a parameter of the compiled function,
//     in declaration order: e.g. cvvdp_colour_yuv_u8(y, u, v, ..., dkl).
//   - Input<Buffer<T, D>> is an array the caller passes in; Input<T> is a
//     single value.
//   - Output buffers are allocated by the caller and filled by the pipeline.
//
// Stage names and numbers match the design diagram.

#include "Halide.h"

#include <cmath>
#include <functional>
#include <limits>
#include <string>
#include <type_traits>

#include "cvvdp_params.h"     // cvvdp::ResizeMode
#include "eotf.h"             // cvvdp::Eotf: the values of the eotf input
#include "halide_schedule.h"  // kTail, kRowsPerTask, kGpuTile, ...

namespace {

using namespace Halide;
using namespace cvvdp::schedule;

// ---- Stage 1: input -> display-encoded RGB (0..1) ------------------------------

// Video: Y'CbCr planes -> R'G'B', as the official does it
// (pycvvdp/video_source_file.py, video_reader_yuv_pytorch):
//   Y' = clamp(Y / y_div - y_sub, 0, 1)
//   Cb = clamp(U / c_div - c_sub, -0.5, 0.5)    (same for Cr)
//   chroma upsampled to full size with bilinear interpolation
//   R'G'B' = clamp(matrix * [Y' Cb Cr], 0, 1)
// The range (y_div, y_sub, c_div, c_sub) and the matrix (cr_r, cb_g, cr_g,
// cb_b) are inputs, worked out by the library for each format
// (src/lib/ycbcr.h): limited or full range, BT.709, BT.2020 or BT.601. The
// official reads every video as limited range with the BT.709 or BT.2020
// matrix.
//
// y_plane, u_plane, v_plane: the planes, 2D (x, y). U and V are half width
// when chroma_subsampling_x is true and half height when chroma_subsampling_y
// is true (4:2:0: both; 4:2:2: x only; 4:4:4: neither).
// clamp_result: false leaves out the final clamp of R'G'B' to 0..1, for
// full-screen resizing, which the official does before that clamp.
// The range and matrix inputs (see above), as expressions.
struct YcbcrExprs {
    Expr y_div, y_sub, c_div, c_sub;
    Expr cr_r, cb_g, cr_g, cb_b;
};

template<typename Plane>
Func yuv_to_rgb(const Plane &y_plane, const Plane &u_plane, const Plane &v_plane,
                const YcbcrExprs &k, Expr chroma_subsampling_x, Expr chroma_subsampling_y,
                const std::string &name, bool clamp_result = true) {
    Var x("x"), y("y"), c("c");

    Func luma(name + "_luma");
    luma(x, y) = clamp(cast<float>(y_plane(x, y)) / k.y_div - k.y_sub, 0.0f, 1.0f);

    // Chroma at its own (subsampled) size. repeat_edge: reads past the edge
    // return the edge value, as the official's bilinear upsampling does.
    Func u_edge = BoundaryConditions::repeat_edge(u_plane);
    Func v_edge = BoundaryConditions::repeat_edge(v_plane);
    Func chroma(name + "_chroma");
    Var ch("ch");  // 0: Cb, 1: Cr
    chroma(x, y, ch) =
        clamp(cast<float>(select(ch == 0, u_edge(x, y), v_edge(x, y))) / k.c_div - k.c_sub,
              -0.5f, 0.5f);

    // Bilinear 2x upsampling, matching torch's interpolate(scale_factor=2,
    // mode='bilinear') (align_corners=False): full-size pixel x takes
    //   0.75 * chroma(x/2) + 0.25 * chroma(x/2 - 1)  for even x,
    //   0.75 * chroma(x/2) + 0.25 * chroma(x/2 + 1)  for odd x.
    // Done separately in x and then y; skipped in a direction that isn't
    // subsampled.
    Expr near_x = x / 2;
    Expr far_x = select(x % 2 == 1, near_x + 1, near_x - 1);
    Func chroma_x(name + "_chroma_x");
    chroma_x(x, y, ch) = select(chroma_subsampling_x,
                                0.75f * chroma(near_x, y, ch) + 0.25f * chroma(far_x, y, ch),
                                chroma(x, y, ch));
    Expr near_y = y / 2;
    Expr far_y = select(y % 2 == 1, near_y + 1, near_y - 1);
    Func chroma_full(name + "_chroma_full");
    chroma_full(x, y, ch) = select(chroma_subsampling_y,
                                   0.75f * chroma_x(x, near_y, ch) + 0.25f * chroma_x(x, far_y, ch),
                                   chroma_x(x, y, ch));

    // Y'CbCr -> R'G'B'.
    Expr luma_v = luma(x, y);
    Expr cb = chroma_full(x, y, 0);
    Expr cr = chroma_full(x, y, 1);
    Expr r = luma_v + k.cr_r * cr;
    Expr g = luma_v - k.cb_g * cb - k.cr_g * cr;
    Expr b = luma_v + k.cb_b * cb;
    Func rgb(name + "_rgb");
    if (clamp_result) {
        rgb(x, y, c) = clamp(mux(c, {r, g, b}), 0.0f, 1.0f);
    } else {
        rgb(x, y, c) = mux(c, {r, g, b});
    }
    return rgb;
}

// ---- Stage 1b: full-screen resize (optional) ------------------------------------------
//
// The official --full-screen-resize, for videos: after Y'CbCr -> R'G'B' and
// before the clamp to 0..1, the frame is scaled to the display's resolution
// with torch.nn.functional.interpolate(size=..., mode, align_corners=False)
// (video_source_file.py, video_reader_yuv_pytorch). Each mode as torch's CPU
// code does it, along x first, then y:
//   nearest:  src = min(floor(o * in / out), in - 1)
//   bilinear: src = max((o + 0.5) * in / out - 0.5, 0); the two pixels around
//             it, weighted by distance
//   bicubic:  src = (o + 0.5) * in / out - 0.5; the 4 pixels around it
//             (edges repeated), cubic convolution with A = -0.75
//   area:     the mean of pixels floor(o * in / out) to ceil((o + 1) * in / out)
//             - 1 (adaptive_avg_pool2d)
// R'G'B' input (RGB videos, image sequences) is resized the same way. The
// official resizes those with ffmpeg's scaler instead (its --ffmpeg-cc
// reader), so for them the results won't match it exactly.

// One direction of the resize: output position o (0 .. out - 1) from an input
// of `in` pixels; read(i) gives input pixel i (0 .. in - 1). mode: a
// cvvdp::ResizeMode value other than None. Every mode's formula is here;
// the schedule specializes on the mode so each copy of the loop has one.
// name: a unique name for this direction's area sum (see below).
Expr resize_1d(const Expr &mode, const Expr &o, const Expr &in_size, const Expr &out_size,
               const std::function<Expr(Expr)> &read, const std::string &name) {
    // max(, 1): a frame is never empty, but the compiler can't know that, and
    // every integer division below would otherwise make it try to prove the
    // divisor isn't 0, in every place the expression is copied to (which made
    // the CUDA frame pipeline take hours to compile).
    Expr in = max(in_size, 1);
    Expr out = max(out_size, 1);
    Expr scale = cast<float>(in) / cast<float>(out);
    Expr last = in - 1;
    Expr centre = (cast<float>(o) + 0.5f) * scale - 0.5f;

    // Nearest (torch's special cases for the same size and 2x, then the formula).
    // (The outer min changes no value, as with i1 below: it keeps Halide's
    // estimate of the pixels read inside the input.)
    Expr nearest_index = min(select(out == in, o, out == 2 * in, o / 2,
                                    cast<int>(floor(cast<float>(o) * scale))),
                             last);
    Expr nearest = read(nearest_index);

    // Bilinear.
    Expr linear_src = max(centre, 0.0f);
    Expr i0 = min(cast<int>(linear_src), last);
    // The next pixel, or i0 itself at the last one. (min rather than a
    // select: Halide works out which input pixels are read from both branches
    // of a select, so i0 + 1 would make it ask for one past the edge.)
    Expr i1 = min(i0 + 1, last);
    Expr lambda1 = linear_src - cast<float>(i0);
    Expr bilinear = (1.0f - lambda1) * read(i0) + lambda1 * read(i1);

    // Bicubic: torch's get_cubic_upsample_coefficients with A = -0.75.
    const float a = -0.75f;
    Expr floor_src = floor(centre);
    Expr t = centre - floor_src;
    Expr base = cast<int>(floor_src);
    Expr near_1 = t;          // distance to pixel base
    Expr far_1 = t + 1.0f;    // to base - 1
    Expr near_2 = 1.0f - t;   // to base + 1
    Expr far_2 = 2.0f - t;    // to base + 2
    Expr w_far_1 = ((a * far_1 - 5.0f * a) * far_1 + 8.0f * a) * far_1 - 4.0f * a;
    Expr w_near_1 = ((a + 2.0f) * near_1 - (a + 3.0f)) * near_1 * near_1 + 1.0f;
    Expr w_near_2 = ((a + 2.0f) * near_2 - (a + 3.0f)) * near_2 * near_2 + 1.0f;
    Expr w_far_2 = ((a * far_2 - 5.0f * a) * far_2 + 8.0f * a) * far_2 - 4.0f * a;
    Expr bicubic = w_far_1 * read(clamp(base - 1, 0, last)) + w_near_1 * read(clamp(base, 0, last)) +
                   w_near_2 * read(clamp(base + 1, 0, last)) + w_far_2 * read(clamp(base + 2, 0, last));

    // Area: the mean over [start, end). The window is at most
    // ceil(in / out) + 1 pixels; positions past end are left out.
    // The sum is named (x and y differently) so the two are easy to tell apart
    // in Halide's error messages and generated code. (On the GPU the x pass
    // is inlined into the y pass, so the y sum contains the x sum.)
    Expr start = (o * in) / out;
    Expr end = ((o + 1) * in + out - 1) / out;
    RDom window(0, (in + out - 1) / out + 1);
    Expr area = sum(select(start + window < end, read(min(start + window, last)), 0.0f), name) /
                cast<float>(end - start);

    return select(mode == static_cast<int>(cvvdp::ResizeMode::Nearest), nearest,
                  mode == static_cast<int>(cvvdp::ResizeMode::Bilinear), bilinear,
                  mode == static_cast<int>(cvvdp::ResizeMode::Bicubic), bicubic, area);
}

// Images and RGB frames: integer RGB -> 0..1 (value / 255 for 8-bit, / 65535
// for 16-bit), as the official does for uint8/uint16 input; float RGB is
// used as it is (max_value 1), as the official does for float arrays.
template<typename Image>
Func image_to_rgb(const Image &image, float max_value, const std::string &name) {
    Var x("x"), y("y"), c("c");
    Func rgb(name + "_rgb");
    rgb(x, y, c) = cast<float>(image(x, y, c)) / max_value;
    return rgb;
}

// Stage 1 with the optional resize: R'G'B' (0..1) at out_width x out_height.
// With resize_mode None the frame isn't resized (out_width and out_height
// must then be the input's size). `resized` is returned for the schedule.
struct VideoRgb {
    Func rgb;      // the result, (x, y, c)
    Func resized;  // before the clamp, (x, y, c), at the output size
    Func along_x;  // the resize's first pass: output width x input height
};

// unclamped: stage 1's R'G'B' before its clamp to 0..1, at in_width x
// in_height (from yuv_to_rgb with clamp_result false, or image_to_rgb, whose
// integer values are already in 0..1).
// clamp_result: false leaves out the clamp to 0..1, for float input: linear
// values (cd/m^2) must reach the display model as they are, as in the
// official (which only clamps inside the display model, for the EOTFs that
// take 0..1).
VideoRgb resized_rgb(const Func &unclamped, const Expr &in_width, const Expr &in_height,
                     const Expr &resize_mode, const Expr &out_width, const Expr &out_height,
                     const std::string &name, bool clamp_result = true) {
    Var x("x"), y("y"), c("c");

    // Along x, then along y (the schedule decides where along_x is computed).
    VideoRgb out;
    out.along_x = Func(name + "_resize_x");
    out.along_x(x, y, c) = resize_1d(resize_mode, x, in_width, out_width,
                                     [&](Expr i) { return unclamped(i, y, c); },
                                     name + "_area_sum_x");
    Func along_x = out.along_x;
    Expr along_y = resize_1d(resize_mode, y, in_height, out_height,
                             [&](Expr i) { return along_x(x, i, c); }, name + "_area_sum_y");

    out.resized = Func(name + "_resized");
    out.resized(x, y, c) = select(resize_mode == static_cast<int>(cvvdp::ResizeMode::None),
                                  unclamped(x, y, c), along_y);
    out.rgb = Func(name + "_rgb_clamped");
    if (clamp_result) {
        out.rgb(x, y, c) = clamp(out.resized(x, y, c), 0.0f, 1.0f);
    } else {
        out.rgb(x, y, c) = out.resized(x, y, c);
    }
    return out;
}

// ---- Stage 2: display model (Eq. 1) -> linear RGB in cd/m^2 --------------------

// The display-model values, as pipeline inputs (see DisplayParams in
// display_model.h, which main fills in from --display).
struct DisplayExprs {
    Expr eotf;     // a cvvdp::Eotf value
    Expr y_peak;   // cd/m^2
    Expr y_black;  // cd/m^2
    Expr y_refl;   // cd/m^2
    Expr gamma;    // Gamma: exponent; HLG: system gamma
    Expr exposure; // the linear colour's multiplier (1: none)
};

Expr is_eotf(const Expr &eotf, cvvdp::Eotf which) {
    return eotf == static_cast<int>(which);
}

// ---- Schedule building blocks (CPU) ------------------------------------------------

// One specialized copy of f's loops per EOTF (see schedule_slot). Call after
// the rest of f's schedule, which every copy then shares.
void specialize_eotf(Func f, const Expr &eotf) {
    for (cvvdp::Eotf which : {cvvdp::Eotf::Srgb, cvvdp::Eotf::Pq, cvvdp::Eotf::Hlg,
                              cvvdp::Eotf::Linear}) {
        f.specialize(is_eotf(eotf, which));
    }
    // Anything else is Eotf::Gamma, the select()'s last case.
}

// Schedules the colour stage (or a ring slot output): channels innermost
// (all 3 come from the same RGB values), x in vectors, rows in parallel, and
// one specialized copy of the loop per EOTF. Without specialize(), every
// pixel would evaluate the select() over all five EOTF formulas; with it,
// each copy only has its own formula.
void schedule_slot(Func slot, const Expr &eotf, int vector_size) {
    Var x = slot.args()[0], y = slot.args()[1], c = slot.args()[2];
    slot.bound(c, 0, 3)
        .reorder(c, x, y)
        .unroll(c)
        .vectorize(x, vector_size, kTail)
        .parallel(y, kRowsPerTask, kTail);
    specialize_eotf(slot, eotf);
}

// One specialized copy of f's loops per resize mode, so each copy only has
// its own mode's formula (see resize_1d). Call after the rest of f's schedule.
void specialize_resize(Func f, const Expr &resize_mode) {
    for (cvvdp::ResizeMode mode : {cvvdp::ResizeMode::None, cvvdp::ResizeMode::Nearest,
                                   cvvdp::ResizeMode::Bilinear, cvvdp::ResizeMode::Bicubic}) {
        f.specialize(resize_mode == static_cast<int>(mode));
    }
    // Anything else is Area, resize_1d's last case.
}

// Stage 1b (resized_rgb): `resized` stored over the output frame, channels
// innermost, x in vectors, rows in parallel, one copy per resize mode. (It's
// stored even without a resize, where it's a plain copy of the converted
// frame: the mode is only known when the pipeline runs.) The x pass is
// computed per strip of output rows, for the input rows the strip needs;
// without a resize it isn't used, so it isn't computed. (Left inline, the y
// pass would contain the whole x pass once per tap of every mode, an
// expression too big for the CPU compiler.)
void schedule_resize(const VideoRgb &rgb, const Expr &resize_mode, int vector_size) {
    Func resized = rgb.resized;
    Func along_x = rgb.along_x;
    Var x = resized.args()[0], y = resized.args()[1], c = resized.args()[2];
    resized.compute_root()
        .bound(c, 0, 3)
        .reorder(c, x, y)
        .unroll(c)
        .vectorize(x, vector_size, kTail)
        .parallel(y, kRowsPerTask, kTail);
    along_x.compute_at(resized, y).reorder(along_x.args()[2], along_x.args()[0], along_x.args()[1])
        .vectorize(along_x.args()[0], vector_size, kTail);
    specialize_resize(resized, resize_mode);
}

// ---- GPU schedule building blocks ------------------------------------------------------

// The GPU version of schedule_slot: the colour stage (or a ring slot
// output), channels unrolled inside each thread, one kernel per EOTF.
void schedule_slot_gpu(Func slot, const Expr &eotf) {
    Var x = slot.args()[0], y = slot.args()[1], c = slot.args()[2];
    Var xi(slot.name() + "_xi"), yi(slot.name() + "_yi");
    slot.bound(c, 0, 3).reorder(c, x, y).unroll(c).gpu_tile(x, y, xi, yi, kGpuTile, kGpuTile, kTail);
    specialize_eotf(slot, eotf);
}

// The GPU version of schedule_resize: one kernel per resize mode, with the x
// pass inline (the GPU compiler handles the size).
// c is a plain loop inside each thread, not unrolled: unrolled, each of the
// three copies computes its own area x sum inside the same thread, and Halide
// 22 stops with an internal error ("allocations sharing the name
// frame_area_sum_x have overlapping lifetimes", FuseGPUThreadLoops.cpp).
void schedule_resize_gpu(const VideoRgb &rgb, const Expr &resize_mode) {
    Func resized = rgb.resized;
    Var x = resized.args()[0], y = resized.args()[1], c = resized.args()[2];
    Var xi(resized.name() + "_xi"), yi(resized.name() + "_yi");
    resized.compute_root().bound(c, 0, 3).reorder(c, x, y).gpu_tile(
        x, y, xi, yi, kGpuTile, kGpuTile, kTail);
    specialize_resize(resized, resize_mode);
}

// From pycvvdp/display_model.py (vvdp_display_photo_eotf.forward), e the
// exposure:
//   sRGB:   L = (Y_peak - Y_black) * clamp(srgb2lin(V) * e, 0, 1) + Y_black + Y_refl
//   PQ:     L = clamp(pq2lin(V) * e, 0.005, Y_peak) + Y_black + Y_refl
//   HLG:    L = (Y_peak - Y_black) * clamp(hlg2lin(V, gamma) * e, 0, 1) + Y_black + Y_refl
//   linear: L = clamp(V * e, max(0.005, Y_black), Y_peak) + Y_refl
//   gamma:  L = (Y_peak - Y_black) * clamp(V^gamma * e, 0, 1) + Y_black + Y_refl
// (pycvvdp leaves out the sRGB and HLG clamps when e is 1, where they change
// nothing.) V is clamped to 0..1 first, except for linear.
Func display_model(const Func &rgb, const DisplayExprs &dm, const std::string &name) {
    Var x("x"), y("y"), c("c");
    Expr v_raw = rgb(x, y, c);
    Expr v = clamp(v_raw, 0.0f, 1.0f);

    // sRGB
    Expr srgb = select(v > 0.04045f, pow((v + 0.055f) / 1.055f, 2.4f), v / 12.92f);

    // PQ (SMPTE ST 2084), absolute: 1.0 is 10000 cd/m^2.
    const float pq_n = 0.15930175781250000f;
    const float pq_m = 78.843750000000000f;
    const float pq_c1 = 0.83593750000000000f;
    const float pq_c2 = 18.851562500000000f;
    const float pq_c3 = 18.687500000000000f;
    Expr pq_t = pow(v, 1.0f / pq_m);
    Expr pq = 10000.0f * pow(max(pq_t - pq_c1, 0.0f) / (pq_c2 - pq_c3 * pq_t), 1.0f / pq_n);

    // HLG (BT.2100): inverse OETF per channel, then the OOTF, which scales
    // all three channels by Y_s^(gamma-1) using the BT.2020 luminance Y_s.
    const float hlg_a = 0.17883277f;
    const float hlg_b = 1.0f - 4.0f * hlg_a;
    const float hlg_c = 0.5f - hlg_a * std::log(4.0f * hlg_a);
    Func hlg_scene(name + "_hlg_scene");
    hlg_scene(x, y, c) = select(v <= 0.5f, v * v / 3.0f, (exp((v - hlg_c) / hlg_a) + hlg_b) / 12.0f);
    Expr hlg_luma = 0.2627f * hlg_scene(x, y, 0) + 0.6780f * hlg_scene(x, y, 1) +
                    0.0593f * hlg_scene(x, y, 2);
    Expr hlg = pow(hlg_luma, dm.gamma - 1.0f) * hlg_scene(x, y, c);

    Expr range = dm.y_peak - dm.y_black;
    Expr offset = dm.y_black + dm.y_refl;
    Expr e = dm.exposure;
    Expr light = select(
        is_eotf(dm.eotf, cvvdp::Eotf::Srgb), range * clamp(srgb * e, 0.0f, 1.0f) + offset,
        is_eotf(dm.eotf, cvvdp::Eotf::Pq), clamp(pq * e, 0.005f, dm.y_peak) + offset,
        is_eotf(dm.eotf, cvvdp::Eotf::Hlg), range * clamp(hlg * e, 0.0f, 1.0f) + offset,
        is_eotf(dm.eotf, cvvdp::Eotf::Linear),
        clamp(v_raw * e, max(0.005f, dm.y_black), dm.y_peak) + dm.y_refl,
        /* Gamma */ range * clamp(pow(v, dm.gamma) * e, 0.0f, 1.0f) + offset);

    Func linear(name + "_linear");
    linear(x, y, c) = light;
    return linear;
}

// ---- Stage 3: RGB -> LMS -> A, RG, YV ("DKLd65") ---------------------------------

// rgb2dkl: the 3x3 matrix as a buffer indexed (input channel, output channel),
// i.e. rgb2dkl(column, row). main computes it as
// LMS2006->DKL * XYZ->LMS2006 * RGB->XYZ (see display_model.cpp).
template<typename Matrix>
Func rgb_to_dkl(const Func &linear, const Matrix &rgb2dkl, const std::string &name) {
    Var x("x"), y("y"), c("c");
    Func dkl(name + "_dkl");
    dkl(x, y, c) = rgb2dkl(0, c) * linear(x, y, 0) + rgb2dkl(1, c) * linear(x, y, 1) +
                   rgb2dkl(2, c) * linear(x, y, 2);
    return dkl;
}

// ---- The pipelines' schedule ----------------------------------------------------------

// Both colour pipelines: stage 1b's `resized` stored (one copy per resize
// mode), then the output, A, RG, YV, computed from it in one loop with the
// display model and colour matrix inline (one copy per EOTF). On a GPU each
// is one kernel, and the output stays on the GPU (the ring buffers live
// there).
void schedule_colour(const VideoRgb &rgb, Func out, const Expr &eotf, const Expr &resize_mode,
                     const Target &target, int vector_size) {
    if (target.has_gpu_feature()) {
        schedule_resize_gpu(rgb, resize_mode);
        schedule_slot_gpu(out, eotf);
        return;
    }
    schedule_resize(rgb, resize_mode, vector_size);
    schedule_slot(out, eotf, vector_size);
}

// Note on syntax: the generators are class templates (for the sample type T),
// so the usual shorthand Input<...>/Output<...> isn't visible inside them (C++
// doesn't look names up in a base class that depends on a template
// parameter). The full names Halide::GeneratorInput / GeneratorOutput are the
// same thing.

// ---- Autoscheduling (CMake option CVVDP_AUTOSCHEDULE) -------------------------------------

// With an autoscheduler (see CMakeLists.txt), schedule() skips the
// hand-written schedule and only tells the autoscheduler how big the inputs
// and output usually are ("estimates"), as cvvdp_metric_generator.cpp does: a
// 1920x1080 frame, not resized, on an sRGB display (standard_4k).
constexpr int kEstimateWidth = 1920;
constexpr int kEstimateHeight = 1080;

// The display inputs and the output both colour pipelines have. `G` is the
// generator (CvvdpColourYuv or CvvdpColourRgb).
template<typename G>
void set_display_estimates(G &g) {
    g.resize_mode.set_estimate(static_cast<int>(cvvdp::ResizeMode::None));
    g.eotf.set_estimate(static_cast<int>(cvvdp::Eotf::Srgb));
    g.y_peak.set_estimate(200.0f);
    g.y_black.set_estimate(0.2f);
    g.y_refl.set_estimate(0.4f);
    g.gamma.set_estimate(2.2f);
    g.rgb2dkl.set_estimates({{0, 3}, {0, 3}});
    g.dkl.set_estimates({{0, kEstimateWidth}, {0, kEstimateHeight}, {0, 3}});
}

// ---- cvvdp_colour_yuv: Y'CbCr video frames ------------------------------------------------

template<typename T>
class CvvdpColourYuv : public Halide::Generator<CvvdpColourYuv<T>> {
public:
    // The frame: Y, U, V planes (x, y).
    Halide::GeneratorInput<Buffer<T, 2>> y_plane{"y_plane"};
    Halide::GeneratorInput<Buffer<T, 2>> u_plane{"u_plane"};
    Halide::GeneratorInput<Buffer<T, 2>> v_plane{"v_plane"};
    // How to read them.
    Halide::GeneratorInput<bool> chroma_subsampling_x{"chroma_subsampling_x"};  // U/V half width
    Halide::GeneratorInput<bool> chroma_subsampling_y{"chroma_subsampling_y"};  // U/V half height
    // The range and matrix (cvvdp::YcbcrCoefficients, src/lib/ycbcr.h).
    Halide::GeneratorInput<float> y_div{"y_div"};
    Halide::GeneratorInput<float> y_sub{"y_sub"};
    Halide::GeneratorInput<float> c_div{"c_div"};
    Halide::GeneratorInput<float> c_sub{"c_sub"};
    Halide::GeneratorInput<float> cr_r{"cr_r"};
    Halide::GeneratorInput<float> cb_g{"cb_g"};
    Halide::GeneratorInput<float> cr_g{"cr_g"};
    Halide::GeneratorInput<float> cb_b{"cb_b"};
    // A cvvdp::ResizeMode value: --full-screen-resize. The frame is scaled to
    // the output's size (main makes the ring buffers the display's size);
    // with None the output must be the planes' size.
    Halide::GeneratorInput<int> resize_mode{"resize_mode"};
    // The display model.
    Halide::GeneratorInput<int> eotf{"eotf"};
    Halide::GeneratorInput<float> y_peak{"y_peak"};
    Halide::GeneratorInput<float> y_black{"y_black"};
    Halide::GeneratorInput<float> y_refl{"y_refl"};
    Halide::GeneratorInput<float> gamma{"gamma"};
    Halide::GeneratorInput<float> exposure{"exposure"};
    Halide::GeneratorInput<Buffer<float, 2>> rgb2dkl{"rgb2dkl"};

    // A, RG, YV, (x, y, channel) with 3 channels: a ring slot
    // (ring.sliced(3, slot)) or, for a one-frame video, an image buffer. Its
    // type is set by the build (the generator parameter dkl.type, see
    // CMakeLists.txt): float32 for images, float16 for ring slots; the colour
    // maths is float32 either way.
    Halide::GeneratorOutput<Buffer<void, 3>> dkl{"dkl"};

    void generate() {
        const DisplayExprs dm{eotf, y_peak, y_black, y_refl, gamma, exposure};
        const YcbcrExprs k{y_div, y_sub, c_div, c_sub, cr_r, cb_g, cr_g, cb_b};
        Func unclamped = yuv_to_rgb(y_plane, u_plane, v_plane, k, chroma_subsampling_x,
                                    chroma_subsampling_y, "frame", false);
        frame_rgb = resized_rgb(unclamped, y_plane.dim(0).extent(), y_plane.dim(1).extent(),
                                resize_mode, dkl.dim(0).extent(), dkl.dim(1).extent(), "frame");
        Func colour = rgb_to_dkl(display_model(frame_rgb.rgb, dm, "frame"), rgb2dkl, "frame");
        dkl(x, y, c) = cast(dkl.type(), colour(x, y, c));
    }

    void schedule() {
        if (this->using_autoscheduler()) {
            // 4:2:0 (U and V half size), limited range, BT.709; 8-bit, or
            // 10-bit for u16 (cvvdp::ycbcr_coefficients' numbers).
            y_plane.set_estimates({{0, kEstimateWidth}, {0, kEstimateHeight}});
            u_plane.set_estimates({{0, kEstimateWidth / 2}, {0, kEstimateHeight / 2}});
            v_plane.set_estimates({{0, kEstimateWidth / 2}, {0, kEstimateHeight / 2}});
            chroma_subsampling_x.set_estimate(true);
            chroma_subsampling_y.set_estimate(true);
            y_div.set_estimate(sizeof(T) == 1 ? 219.0f : 876.0f);
            y_sub.set_estimate(16.0f / 219.0f);
            c_div.set_estimate(sizeof(T) == 1 ? 224.0f : 896.0f);
            c_sub.set_estimate(128.0f / 224.0f);
            cr_r.set_estimate(1.5748f);
            cb_g.set_estimate(0.1873f);
            cr_g.set_estimate(0.4681f);
            cb_b.set_estimate(1.8556f);
            set_display_estimates(*this);
            return;
        }
        schedule_colour(frame_rgb, dkl, eotf, resize_mode, this->get_target(),
                        this->template natural_vector_size<float>());
    }

private:
    Var x{"x"}, y{"y"}, c{"c"};
    VideoRgb frame_rgb;
};

// ---- cvvdp_colour_rgb: images and R'G'B' video frames -------------------------------------

template<typename T>
class CvvdpColourRgb : public Halide::Generator<CvvdpColourRgb<T>> {
public:
    // The image or frame, (x, y, channel), interleaved (RGBRGB...: channel
    // stride 1, x stride 3), as image files and FFmpeg's rgb24/rgb48 give it.
    Halide::GeneratorInput<Buffer<T, 3>> rgb{"rgb"};
    // As cvvdp_colour_yuv. Images have no --full-screen-resize (main passes
    // None, as the official doesn't resize images).
    Halide::GeneratorInput<int> resize_mode{"resize_mode"};
    Halide::GeneratorInput<int> eotf{"eotf"};
    Halide::GeneratorInput<float> y_peak{"y_peak"};
    Halide::GeneratorInput<float> y_black{"y_black"};
    Halide::GeneratorInput<float> y_refl{"y_refl"};
    Halide::GeneratorInput<float> gamma{"gamma"};
    Halide::GeneratorInput<float> exposure{"exposure"};
    Halide::GeneratorInput<Buffer<float, 2>> rgb2dkl{"rgb2dkl"};

    // As cvvdp_colour_yuv: a ring slot, or an image buffer; float32 or
    // float16 (dkl.type).
    Halide::GeneratorOutput<Buffer<void, 3>> dkl{"dkl"};

    void generate() {
        const DisplayExprs dm{eotf, y_peak, y_black, y_refl, gamma, exposure};
        // Integers are scaled to 0..1 and clamped; floats are used as they are.
        const bool is_float =
            std::is_same<T, float>::value || std::is_same<T, Halide::float16_t>::value;
        const float max_value =
            is_float ? 1.0f : static_cast<float>(std::numeric_limits<T>::max());
        Func unclamped = image_to_rgb(rgb, max_value, "frame");
        frame_rgb = resized_rgb(unclamped, rgb.dim(0).extent(), rgb.dim(1).extent(), resize_mode,
                                dkl.dim(0).extent(), dkl.dim(1).extent(), "frame", !is_float);
        Func colour = rgb_to_dkl(display_model(frame_rgb.rgb, dm, "frame"), rgb2dkl, "frame");
        dkl(x, y, c) = cast(dkl.type(), colour(x, y, c));
    }

    void schedule() {
        // The input's interleaved layout, so its reads are known to be dense.
        rgb.dim(0).set_stride(3);
        rgb.dim(2).set_stride(1).set_bounds(0, 3);
        if (this->using_autoscheduler()) {
            rgb.set_estimates({{0, kEstimateWidth}, {0, kEstimateHeight}, {0, 3}});
            set_display_estimates(*this);
            return;
        }
        schedule_colour(frame_rgb, dkl, eotf, resize_mode, this->get_target(),
                        this->template natural_vector_size<float>());
    }

private:
    Var x{"x"}, y{"y"}, c{"c"};
    VideoRgb frame_rgb;
};

// The 8- and 16-bit versions, and RGB's float16 and float32 ones. (Type
// aliases, because the registration macro can't take a name containing < >.)
using CvvdpColourYuvU8 = CvvdpColourYuv<uint8_t>;
using CvvdpColourYuvU16 = CvvdpColourYuv<uint16_t>;
using CvvdpColourRgbU8 = CvvdpColourRgb<uint8_t>;
using CvvdpColourRgbU16 = CvvdpColourRgb<uint16_t>;
using CvvdpColourRgbF16 = CvvdpColourRgb<Halide::float16_t>;
using CvvdpColourRgbF32 = CvvdpColourRgb<float>;

}  // namespace

HALIDE_REGISTER_GENERATOR(CvvdpColourYuvU8, cvvdp_colour_yuv_u8)
HALIDE_REGISTER_GENERATOR(CvvdpColourYuvU16, cvvdp_colour_yuv_u16)
HALIDE_REGISTER_GENERATOR(CvvdpColourRgbU8, cvvdp_colour_rgb_u8)
HALIDE_REGISTER_GENERATOR(CvvdpColourRgbU16, cvvdp_colour_rgb_u16)
HALIDE_REGISTER_GENERATOR(CvvdpColourRgbF16, cvvdp_colour_rgb_f16)
HALIDE_REGISTER_GENERATOR(CvvdpColourRgbF32, cvvdp_colour_rgb_f32)
