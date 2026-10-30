// The ColorVideoVDP Halide pipelines.
//
// Three generators, sharing the stage functions below:
//   cvvdp_pad_*    Padding frames: colour-transform one test and one reference
//                  frame into their ring buffer slots, nothing else.
//   cvvdp_frame_*  Real video frames: the same, then the rest of the metric
//                  using the ring buffers; outputs Q and the heatmap.
//   cvvdp_image_*  Images: no ring buffers or temporal channels.
//   cvvdp_temporal_debug_*  Tests only: stages 1-4, outputting stage 4's
//                  result so it can be checked against the official code.
//   cvvdp_pyramid_debug_*   Tests only: stages 1-5, outputting stage 5's.
// Each is built for 8-bit (_u8) and 16-bit (_u16) input samples, because the
// type of a Halide input is fixed when the pipeline is compiled.
//
// How generator inputs and outputs work:
//   - Every Input/Output member becomes a parameter of the compiled function,
//     in declaration order: e.g.
//     cvvdp_pad_u8(test_y, ..., test_ring_write_slot, ref_ring_write_slot).
//   - Input<Buffer<T, D>> is an array the caller passes in; Input<T> is a
//     single value.
//   - Output buffers are allocated by the caller and filled by the pipeline.
//     That lets main pass one slot of a ring buffer (a slice) as an output,
//     so the new frame is written straight into the ring with no copy.
//   - Every output is computed on every call; a pipeline can't stop early.
//     That's why padding frames use a separate pipeline (cvvdp_pad).
//
// Stage names and numbers match the design diagram.

#include "Halide.h"

#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "cvvdp_params.h"  // cvvdp::kMaxBands
#include "eotf.h"          // cvvdp::Eotf: the values of the eotf input

namespace {

using namespace Halide;

// ---- Stage 1: input -> display-encoded RGB (0..1) ------------------------------

// Video: limited-range Y'CbCr planes -> R'G'B', as the official does it
// (pycvvdp/video_source_file.py, video_reader_yuv_pytorch):
//   Y' = clamp(Y / (2^(bits-8) * 219) - 16/219, 0, 1)
//   Cb = clamp(U / (2^(bits-8) * 224) - 128/224, -0.5, 0.5)    (same for Cr)
//   chroma upsampled to full size with bilinear interpolation
//   R'G'B' = clamp(matrix * [Y' Cb Cr], 0, 1)  with the BT.709 or BT.2020 matrix
//
// y_plane, u_plane, v_plane: the planes, 2D (x, y). U and V are half width
// when chroma_subsampling_x is true and half height when chroma_subsampling_y
// is true (4:2:0: both; 4:2:2: x only; 4:4:4: neither).
template<typename Plane>
Func yuv_to_rgb(const Plane &y_plane, const Plane &u_plane, const Plane &v_plane,
                Expr bit_depth, Expr chroma_subsampling_x, Expr chroma_subsampling_y, Expr bt2020,
                const std::string &name) {
    Var x("x"), y("y"), c("c");

    // 8-bit: 1; 10-bit: 4; ... (the samples are scaled down to 8-bit range).
    Expr scale = cast<float>(Expr(1) << (bit_depth - 8));

    Func luma(name + "_luma");
    luma(x, y) = clamp(cast<float>(y_plane(x, y)) / (scale * 219.0f) - 16.0f / 219.0f, 0.0f, 1.0f);

    // Chroma at its own (subsampled) size. repeat_edge: reads past the edge
    // return the edge value, as the official's bilinear upsampling does.
    Func u_edge = BoundaryConditions::repeat_edge(u_plane);
    Func v_edge = BoundaryConditions::repeat_edge(v_plane);
    Func chroma(name + "_chroma");
    Var ch("ch");  // 0: Cb, 1: Cr
    chroma(x, y, ch) =
        clamp(cast<float>(select(ch == 0, u_edge(x, y), v_edge(x, y))) / (scale * 224.0f) -
                  128.0f / 224.0f,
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
    Expr r = luma_v + select(bt2020, 1.47460f, 1.5748f) * cr;
    Expr g = luma_v - select(bt2020, 0.16455f, 0.1873f) * cb - select(bt2020, 0.57135f, 0.4681f) * cr;
    Expr b = luma_v + select(bt2020, 1.88140f, 1.8556f) * cb;
    Func rgb(name + "_rgb");
    rgb(x, y, c) = clamp(mux(c, {r, g, b}), 0.0f, 1.0f);
    return rgb;
}

// Images: integer RGB -> 0..1 (value / 255 for 8-bit, / 65535 for 16-bit),
// as the official does for uint8/uint16 input.
template<typename Image>
Func image_to_rgb(const Image &image, float max_value, const std::string &name) {
    Var x("x"), y("y"), c("c");
    Func rgb(name + "_rgb");
    rgb(x, y, c) = cast<float>(image(x, y, c)) / max_value;
    return rgb;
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
};

Expr is_eotf(const Expr &eotf, cvvdp::Eotf which) {
    return eotf == static_cast<int>(which);
}

// Schedules a ring slot output: channels innermost (all 3 come from the same
// RGB values), rows in parallel, and one specialized copy of the loop per
// EOTF. Without specialize(), every pixel would evaluate the select() over
// all five EOTF formulas; with it, each copy only has its own formula.
// A simple CPU schedule for now; tuned (and GPU) schedules come once the
// whole metric is in place.
void schedule_slot(Func slot, const Expr &eotf) {
    Var x = slot.args()[0], y = slot.args()[1], c = slot.args()[2];
    slot.bound(c, 0, 3).reorder(c, x, y).unroll(c).parallel(y);
    for (cvvdp::Eotf which : {cvvdp::Eotf::Srgb, cvvdp::Eotf::Pq, cvvdp::Eotf::Hlg,
                              cvvdp::Eotf::Linear}) {
        slot.specialize(is_eotf(eotf, which));
    }
    // Anything else is Eotf::Gamma, the select()'s last case.
}

// From pycvvdp/display_model.py (vvdp_display_photo_eotf.forward):
//   sRGB:   L = (Y_peak - Y_black) * srgb2lin(V) + Y_black + Y_refl
//   PQ:     L = clamp(pq2lin(V), 0.005, Y_peak) + Y_black + Y_refl
//   HLG:    L = (Y_peak - Y_black) * hlg2lin(V, gamma) + Y_black + Y_refl
//   linear: L = clamp(V, max(0.005, Y_black), Y_peak) + Y_refl
//   gamma:  L = (Y_peak - Y_black) * clamp(V^gamma, 0, 1) + Y_black + Y_refl
// V is clamped to 0..1 first, except for linear.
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
    Expr light = select(
        is_eotf(dm.eotf, cvvdp::Eotf::Srgb), range * srgb + offset,
        is_eotf(dm.eotf, cvvdp::Eotf::Pq), clamp(pq, 0.005f, dm.y_peak) + offset,
        is_eotf(dm.eotf, cvvdp::Eotf::Hlg), range * hlg + offset,
        is_eotf(dm.eotf, cvvdp::Eotf::Linear),
        clamp(v_raw, max(0.005f, dm.y_black), dm.y_peak) + dm.y_refl,
        /* Gamma */ range * clamp(pow(v, dm.gamma), 0.0f, 1.0f) + offset);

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

// ---- Stage 4: temporal filtering -> 4 channels -------------------------------------

// As the official read_block_of_frames: each channel is filtered over the
// last fl frames,
//   out(t) = sum_{j=0}^{fl-1} filters(j, ch) * frame(t - j)
// where j = 0 is the newest frame (newest_dkl, computed in this call) and
// frame t - j (j >= 1) is in ring slot (write_ring_index - j) mod fl. The
// write slot itself is never read. Output channels:
//   0 sustained A, 1 sustained RG, 2 sustained YV  (each from its own channel)
//   3 transient A                                  (from the A channel again)
// fl is the ring's number of slots; filters is (fl, 4), built by main
// (temporal_filters() in src/temporal.cpp).
template<typename Ring, typename Filters>
Func temporal_channels(const Func &newest_dkl, const Ring &ring, const Expr &write_ring_index,
                       const Filters &filters, const std::string &name) {
    Var x("x"), y("y"), ch("ch");
    Expr fl = ring.dim(3).extent();
    // The colour channel each output channel filters: the transient channel
    // (3) filters A (0). min(ch, 2) changes nothing (ch == 3 takes the other
    // branch), but Halide works out which channels might be read from both
    // branches over all of ch = 0..3, so without it it would think channel 3
    // is read and reject the 3-channel ring.
    Expr source = select(ch == 3, 0, min(ch, 2));

    Func temporal(name + "_temporal");
    temporal(x, y, ch) = filters(0, ch) * newest_dkl(x, y, source);
    // Halide's % never returns a negative result (unlike C++'s), so slots
    // before 0 wrap round to the end of the ring.
    RDom j(1, fl - 1, name + "_j");
    temporal(x, y, ch) += filters(j, ch) * ring(x, y, source, (write_ring_index - j) % fl);
    return temporal;
}

// ---- Stage 5: spatial decomposition (Laplacian pyramid, weber_g1 contrast) ---------

// The official pyramid's 5-tap blur kernel (pycvvdp/lpyr_dec.py, get_kernels
// with kernel_a = 0.4): [0.25 - a/2, 0.25, a, 0.25, 0.25 - a/2].
const float kPyramidKernel[5] = {0.05f, 0.25f, 0.4f, 0.25f, 0.05f};

// A reduce step: the result and its first (vertical) pass, kept so the
// schedule can decide where each is computed.
struct ReduceFuncs {
    Func vertical;
    Func result;
};

// gausspyr_reduce: blur the level, then keep every second pixel, so a w x h
// level becomes ceil(w/2) x ceil(h/2):
//   out(x, y) = sum_i sum_j K[i] K[j] in(2x + i - 2, 2y + j - 2)
// Pixels past the edges are mirrored with the edge pixel repeated
// (in(-1) = in(0), in(-2) = in(1), in(w) = in(w - 1)), which is what the
// official "symmetric" padding gives. (The official horizontal pass checks
// the number of rows where it means columns when fixing up the right edge,
// so its last column is wrong when the two differ in parity; we don't copy
// that.) Two 1D passes, rows (y) first, like the official.
// in: (x, y, c) with level size width x height; channels pass straight through.
ReduceFuncs gauss_reduce(const Func &in, const Expr &width, const Expr &height,
                         const std::string &name) {
    Var x("x"), y("y"), c("c");
    Func mirrored = BoundaryConditions::mirror_image(in, {Range(0, width), Range(0, height)});

    ReduceFuncs funcs;
    funcs.vertical = Func(name + "_reduce_y");
    funcs.vertical(x, y, c) = kPyramidKernel[0] * mirrored(x, 2 * y - 2, c) +
                              kPyramidKernel[1] * mirrored(x, 2 * y - 1, c) +
                              kPyramidKernel[2] * mirrored(x, 2 * y, c) +
                              kPyramidKernel[3] * mirrored(x, 2 * y + 1, c) +
                              kPyramidKernel[4] * mirrored(x, 2 * y + 2, c);
    // The vertical pass is computed for every x, including mirrored ones past
    // the edges, so the horizontal pass can read it without a boundary
    // condition of its own.
    funcs.result = Func(name + "_reduce");
    funcs.result(x, y, c) = kPyramidKernel[0] * funcs.vertical(2 * x - 2, y, c) +
                            kPyramidKernel[1] * funcs.vertical(2 * x - 1, y, c) +
                            kPyramidKernel[2] * funcs.vertical(2 * x, y, c) +
                            kPyramidKernel[3] * funcs.vertical(2 * x + 1, y, c) +
                            kPyramidKernel[4] * funcs.vertical(2 * x + 2, y, c);
    return funcs;
}

// An expand step: the result and its first (vertical) pass.
struct ExpandFuncs {
    Func vertical;
    Func result;
};

// gausspyr_expand: upsample a coarse level (width x height) 2x in each
// direction, to the size of the level above it. The official puts zeros
// between the coarse pixels and blurs with 2K; only the non-zero taps
// matter, which works out to
//   even fine pixel 2m:     0.1 c(m-1) + 0.8 c(m) + 0.1 c(m+1)
//   odd fine pixel 2m + 1:  0.5 c(m)   + 0.5 c(m+1)
// with the coarse level mirrored at its edges like reduce. Rows first, then
// columns, like the official. The result is defined everywhere; the caller
// reads it at the fine level's size (2 * width or 2 * width - 1).
ExpandFuncs gauss_expand(const Func &coarse, const Expr &width, const Expr &height,
                         const std::string &name) {
    Var x("x"), y("y"), c("c");
    Func mirrored = BoundaryConditions::mirror_image(coarse, {Range(0, width), Range(0, height)});
    const float even_side = 2.0f * kPyramidKernel[0];    // 0.1
    const float even_centre = 2.0f * kPyramidKernel[2];  // 0.8
    const float odd_tap = 2.0f * kPyramidKernel[1];      // 0.5

    ExpandFuncs funcs;
    Expr m_y = y / 2;
    funcs.vertical = Func(name + "_expand_y");
    funcs.vertical(x, y, c) =
        select(y % 2 == 0,
               even_side * mirrored(x, m_y - 1, c) + even_centre * mirrored(x, m_y, c) +
                   even_side * mirrored(x, m_y + 1, c),
               odd_tap * mirrored(x, m_y, c) + odd_tap * mirrored(x, m_y + 1, c));

    Expr m_x = x / 2;
    funcs.result = Func(name + "_expand");
    funcs.result(x, y, c) =
        select(x % 2 == 0,
               even_side * funcs.vertical(m_x - 1, y, c) + even_centre * funcs.vertical(m_x, y, c) +
                   even_side * funcs.vertical(m_x + 1, y, c),
               odd_tap * funcs.vertical(m_x, y, c) + odd_tap * funcs.vertical(m_x + 1, y, c));
    return funcs;
}

// Stage 5's result for one image (test or reference), level b = 0 (finest)
// to kMaxBands - 1. Every vector has kMaxBands entries, but only the first
// band_count levels are used; the rest are 0 and Halide skips computing them.
struct SpatialPyramid {
    // Level b's size: width[0] x height[0] is the frame; each next level is
    // ceil(w/2) x ceil(h/2).
    std::vector<Expr> width, height;
    // Gaussian pyramid g[b](x, y, c): g[0] is the input, g[b] = reduce(g[b-1]).
    // reduce_vertical[b] is g[b]'s first pass (undefined for b = 0).
    std::vector<Func> gaussian, reduce_vertical;
    // expand(g[b+1]) at level b's size, and its first pass (undefined for the
    // last level, which has nothing below it).
    std::vector<Func> expanded, expand_vertical;
    // The baseband's background: the mean over the level of max(g[b] channel
    // 0, 0.01). A single value (no arguments); only used at the baseband level.
    std::vector<Func> baseband_mean;
    // The band as weber contrast, (x, y, c), multiplied by 2 for the middle
    // bands as the official get_band does.
    std::vector<Func> contrast;
    // log10 of the background luminance the contrast was divided by, (x, y).
    std::vector<Func> log_background;
};

// Stage 5, weber_contrast_pyr.decompose with contrast "weber_g1" (both
// versions). channels: (x, y, c) at width x height, channel 0 the sustained A
// channel (the background luminance comes from it); any number of channels.
// band_count: from band_frequencies() (bands.h), 1 to kMaxBands; the last
// band (band_count - 1) is the baseband.
//
// Per band b, with g the Gaussian pyramid:
//   b < band_count - 1 (Laplacian band):
//     e = expand(g[b+1])                       blurred level, at level b's size
//     L_bkg = max(e channel 0, 0.01)           local background luminance
//     contrast = min((g[b] - e) / L_bkg, 1000), times 2 unless b == 0
//   b == band_count - 1 (baseband):
//     L_bkg = mean over the level of max(g[b] channel 0, 0.01)
//     contrast = min(g[b] / L_bkg, 1000)
//   log_background = log10(L_bkg)
// For video the official runs the test and reference together, but each is
// divided by its own background, so calling this once for each gives the
// same result.
SpatialPyramid spatial_decomposition(const Func &channels, const Expr &width, const Expr &height,
                                     const Expr &band_count, const std::string &name) {
    Var x("x"), y("y"), c("c");
    SpatialPyramid pyr;

    // Level sizes and the Gaussian pyramid. These are C++ loops, run once
    // when the pipeline is compiled, building kMaxBands Funcs; the sizes are
    // Exprs because the frame size is only known when the pipeline runs.
    for (int b = 0; b < cvvdp::kMaxBands; b++) {
        const std::string level = name + "_l" + std::to_string(b);
        if (b == 0) {
            pyr.width.push_back(width);
            pyr.height.push_back(height);
            pyr.gaussian.push_back(channels);
            pyr.reduce_vertical.push_back(Func());
        } else {
            pyr.width.push_back((pyr.width[b - 1] + 1) / 2);
            pyr.height.push_back((pyr.height[b - 1] + 1) / 2);
            const ReduceFuncs reduced =
                gauss_reduce(pyr.gaussian[b - 1], pyr.width[b - 1], pyr.height[b - 1], level);
            pyr.gaussian.push_back(reduced.result);
            pyr.reduce_vertical.push_back(reduced.vertical);
        }
    }

    // The bands.
    for (int b = 0; b < cvvdp::kMaxBands; b++) {
        const std::string level = name + "_l" + std::to_string(b);
        const Func &g = pyr.gaussian[b];

        // Baseband version (used if b == band_count - 1).
        Func mean(level + "_baseband_mean");
        RDom r(0, pyr.width[b], 0, pyr.height[b], level + "_r");
        mean() = 0.0f;
        mean() += max(g(r.x, r.y, 0), 0.01f);
        Func mean_of_level(level + "_baseband_bkg");
        mean_of_level() = mean() / cast<float>(pyr.width[b] * pyr.height[b]);
        pyr.baseband_mean.push_back(mean_of_level);
        Expr baseband_contrast = min(g(x, y, c) / mean_of_level(), 1000.0f);
        Expr baseband_log_bkg = log(mean_of_level()) / std::log(10.0f);
        Expr is_baseband = b == band_count - 1;

        Func contrast(level + "_contrast");
        Func log_background(level + "_log_bkg");
        if (b + 1 < cvvdp::kMaxBands) {
            // Laplacian version (used if b < band_count - 1).
            const ExpandFuncs expanded = gauss_expand(pyr.gaussian[b + 1], pyr.width[b + 1],
                                                      pyr.height[b + 1], level);
            pyr.expanded.push_back(expanded.result);
            pyr.expand_vertical.push_back(expanded.vertical);
            Expr background = max(expanded.result(x, y, 0), 0.01f);
            const float band_mul = (b == 0) ? 1.0f : 2.0f;
            Expr band_contrast =
                min((g(x, y, c) - expanded.result(x, y, c)) / background, 1000.0f) * band_mul;
            Expr band_log_bkg = log(background) / std::log(10.0f);
            Expr is_band = b < band_count - 1;

            contrast(x, y, c) = select(is_band, band_contrast, is_baseband, baseband_contrast, 0.0f);
            log_background(x, y) = select(is_band, band_log_bkg, is_baseband, baseband_log_bkg, 0.0f);
        } else {
            // The last possible level can only be the baseband.
            pyr.expanded.push_back(Func());
            pyr.expand_vertical.push_back(Func());
            contrast(x, y, c) = select(is_baseband, baseband_contrast, 0.0f);
            log_background(x, y) = select(is_baseband, baseband_log_bkg, 0.0f);
        }
        pyr.contrast.push_back(contrast);
        pyr.log_background.push_back(log_background);
    }
    return pyr;
}

// A simple CPU schedule for a pyramid: every Gaussian level, every expanded
// level and the first pass of each are computed once over their whole level
// and stored, rows in parallel. (Left inline, Halide would recompute each
// level inside every read of the next, which grows exponentially with the
// number of levels.) contrast and log_background stay inline: they are
// computed where they're read.
void schedule_pyramid(const SpatialPyramid &pyr) {
    for (int b = 0; b < cvvdp::kMaxBands; b++) {
        // g[0] is the input: its producer schedules it.
        std::vector<Func> funcs = {pyr.baseband_mean[b]};
        if (b > 0) {
            funcs.push_back(pyr.gaussian[b]);
            funcs.push_back(pyr.reduce_vertical[b]);
        }
        if (pyr.expanded[b].defined()) {
            funcs.push_back(pyr.expanded[b]);
            funcs.push_back(pyr.expand_vertical[b]);
        }
        for (Func f : funcs) {
            f.compute_root();
            if (f.dimensions() >= 2) {
                f.parallel(f.args()[1]);
            }
        }
    }
}

// Note on syntax: the generators are class templates (for the sample type T),
// so the usual shorthand Input<...>/Output<...> isn't visible inside them (C++
// doesn't look names up in a base class that depends on a template
// parameter). The full names Halide::GeneratorInput / GeneratorOutput are the
// same thing.

// ---- cvvdp_pad: padding frames ----------------------------------------------------

template<typename T>
class CvvdpPad : public Halide::Generator<CvvdpPad<T>> {
public:
    // The newest test and reference frames: Y, U, V planes (x, y).
    Halide::GeneratorInput<Buffer<T, 2>> test_y{"test_y"};
    Halide::GeneratorInput<Buffer<T, 2>> test_u{"test_u"};
    Halide::GeneratorInput<Buffer<T, 2>> test_v{"test_v"};
    Halide::GeneratorInput<Buffer<T, 2>> ref_y{"ref_y"};
    Halide::GeneratorInput<Buffer<T, 2>> ref_u{"ref_u"};
    Halide::GeneratorInput<Buffer<T, 2>> ref_v{"ref_v"};
    // How to read them.
    Halide::GeneratorInput<int> bit_depth{"bit_depth"};            // 8, 10, 12 or 16
    Halide::GeneratorInput<bool> chroma_subsampling_x{"chroma_subsampling_x"};  // U/V half width
    Halide::GeneratorInput<bool> chroma_subsampling_y{"chroma_subsampling_y"};  // U/V half height
    Halide::GeneratorInput<bool> bt2020{"bt2020"};                 // else BT.709
    // The display model.
    Halide::GeneratorInput<int> eotf{"eotf"};
    Halide::GeneratorInput<float> y_peak{"y_peak"};
    Halide::GeneratorInput<float> y_black{"y_black"};
    Halide::GeneratorInput<float> y_refl{"y_refl"};
    Halide::GeneratorInput<float> gamma{"gamma"};
    Halide::GeneratorInput<Buffer<float, 2>> rgb2dkl{"rgb2dkl"};

    // The ring buffer slots to write: main passes ring.sliced(3, slot), a 3D
    // (x, y, channel) view of one slot, with 3 channels (A, RG, YV).
    Halide::GeneratorOutput<Buffer<float, 3>> test_ring_write_slot{"test_ring_write_slot"};
    Halide::GeneratorOutput<Buffer<float, 3>> ref_ring_write_slot{"ref_ring_write_slot"};

    void generate() {
        const DisplayExprs dm{eotf, y_peak, y_black, y_refl, gamma};
        // Stages 1-3 for each frame.
        Func test_rgb = yuv_to_rgb(test_y, test_u, test_v, bit_depth, chroma_subsampling_x,
                                   chroma_subsampling_y, bt2020, "test");
        Func ref_rgb = yuv_to_rgb(ref_y, ref_u, ref_v, bit_depth, chroma_subsampling_x,
                                  chroma_subsampling_y, bt2020, "ref");
        test_dkl = rgb_to_dkl(display_model(test_rgb, dm, "test"), rgb2dkl, "test");
        ref_dkl = rgb_to_dkl(display_model(ref_rgb, dm, "ref"), rgb2dkl, "ref");

        // Write them into the slots (views into the ring buffers).
        test_ring_write_slot(x, y, c) = test_dkl(x, y, c);
        ref_ring_write_slot(x, y, c) = ref_dkl(x, y, c);
    }

    void schedule() {
        schedule_slot(test_ring_write_slot, eotf);
        schedule_slot(ref_ring_write_slot, eotf);
    }

private:
    Var x{"x"}, y{"y"}, c{"c"};
    Func test_dkl, ref_dkl;
};

// ---- cvvdp_frame: real video frames -------------------------------------------------

template<typename T>
class CvvdpFrame : public Halide::Generator<CvvdpFrame<T>> {
public:
    // The newest frames and display model: the same inputs as cvvdp_pad.
    Halide::GeneratorInput<Buffer<T, 2>> test_y{"test_y"};
    Halide::GeneratorInput<Buffer<T, 2>> test_u{"test_u"};
    Halide::GeneratorInput<Buffer<T, 2>> test_v{"test_v"};
    Halide::GeneratorInput<Buffer<T, 2>> ref_y{"ref_y"};
    Halide::GeneratorInput<Buffer<T, 2>> ref_u{"ref_u"};
    Halide::GeneratorInput<Buffer<T, 2>> ref_v{"ref_v"};
    Halide::GeneratorInput<int> bit_depth{"bit_depth"};
    Halide::GeneratorInput<bool> chroma_subsampling_x{"chroma_subsampling_x"};
    Halide::GeneratorInput<bool> chroma_subsampling_y{"chroma_subsampling_y"};
    Halide::GeneratorInput<bool> bt2020{"bt2020"};
    Halide::GeneratorInput<int> eotf{"eotf"};
    Halide::GeneratorInput<float> y_peak{"y_peak"};
    Halide::GeneratorInput<float> y_black{"y_black"};
    Halide::GeneratorInput<float> y_refl{"y_refl"};
    Halide::GeneratorInput<float> gamma{"gamma"};
    Halide::GeneratorInput<Buffer<float, 2>> rgb2dkl{"rgb2dkl"};

    // The whole ring buffers (x, y, channel, slot), read-only. The pipeline
    // only reads the fl-1 slots other than write_ring_index; the newest frame
    // comes from this call's own stages 1-3, never from memory.
    Halide::GeneratorInput<Buffer<float, 4>> test_ring{"test_ring"};
    Halide::GeneratorInput<Buffer<float, 4>> ref_ring{"ref_ring"};
    Halide::GeneratorInput<int> write_ring_index{"write_ring_index"};  // the slot this frame goes in
    // The 4 temporal filters, (fl, 4): see temporal_channels().
    Halide::GeneratorInput<Buffer<float, 2>> temporal_filters{"temporal_filters"};
    // How many spatial frequency bands to use, from band_frequencies()
    // (bands.h). Default 1, allowed 1 to kMaxBands.
    Halide::GeneratorInput<int> band_count{"band_count", 1, 1, cvvdp::kMaxBands};

    // = ring.sliced(3, write_ring_index)
    Halide::GeneratorOutput<Buffer<float, 3>> test_ring_write_slot{"test_ring_write_slot"};
    Halide::GeneratorOutput<Buffer<float, 3>> ref_ring_write_slot{"ref_ring_write_slot"};
    Halide::GeneratorOutput<float> q{"q"};  // this frame's quality value
    Halide::GeneratorOutput<Buffer<float, 2>> heatmap{"heatmap"};  // per-pixel difference (x, y)

    void generate() {
        const DisplayExprs dm{eotf, y_peak, y_black, y_refl, gamma};

        // ---- 1. Input -> display-encoded R'G'B' (0..1) ----
        Func test_rgb = yuv_to_rgb(test_y, test_u, test_v, bit_depth, chroma_subsampling_x,
                                   chroma_subsampling_y, bt2020, "test");
        Func ref_rgb = yuv_to_rgb(ref_y, ref_u, ref_v, bit_depth, chroma_subsampling_x,
                                  chroma_subsampling_y, bt2020, "ref");

        // ---- 2. Display model (Eq. 1) -> linear RGB, cd/m^2 ----
        Func test_linear = display_model(test_rgb, dm, "test");
        Func ref_linear = display_model(ref_rgb, dm, "ref");

        // ---- 3. RGB -> LMS -> A, RG, YV ----
        test_dkl = rgb_to_dkl(test_linear, rgb2dkl, "test");
        ref_dkl = rgb_to_dkl(ref_linear, rgb2dkl, "ref");

        // Write the new frame into its ring slot.
        test_ring_write_slot(x, y, c) = test_dkl(x, y, c);
        ref_ring_write_slot(x, y, c) = ref_dkl(x, y, c);

        // ==== A padding frame stops here (that is all cvvdp_pad does). ====

        // ---- 4. Temporal filtering -> 4 channels ----
        // Sustained A, RG, YV and transient A, from the new frame and the
        // previous fl-1 frames in the ring. (tests/compare_temporal.py
        // checks them through the cvvdp_temporal_debug pipeline.)
        Func test_temporal = temporal_channels(test_dkl, test_ring, write_ring_index,
                                               temporal_filters, "test");
        Func ref_temporal = temporal_channels(ref_dkl, ref_ring, write_ring_index,
                                              temporal_filters, "ref");

        // ---- 5. Spatial decomposition (weber_g1 contrast) ----
        // Laplacian pyramid of each channel -> frequency bands, as contrast:
        // band / L_bkg, where L_bkg is the blurred sustained A channel of the
        // same image (expand(g[b+1])), or its mean for the baseband (the last
        // band). See spatial_decomposition(). (Unused until stage 6 exists,
        // so Halide leaves stages 4 and 5 out for now;
        // tests/compare_pyramid.py checks them through the
        // cvvdp_pyramid_debug pipeline.)
        Expr width = test_y.dim(0).extent();
        Expr height = test_y.dim(1).extent();
        const SpatialPyramid test_pyr =
            spatial_decomposition(test_temporal, width, height, band_count, "test");
        const SpatialPyramid ref_pyr =
            spatial_decomposition(ref_temporal, width, height, band_count, "ref");
        (void)test_pyr;
        (void)ref_pyr;

        // ---- 6. Contrast sensitivity (castleCSF, "weber_fixed_size") ----
        // Sensitivity S per band and channel from the band's frequency, the
        // temporal frequency (0 Hz sustained, 5 Hz transient) and log L_bkg,
        // times 10^(sensitivity_correction/20).
        //   0.5.6 (lum_adapt_reference = true): S from the reference's L_bkg,
        //         used for both test and reference.
        //   0.6.0 (false): S_test from the test's L_bkg, S_ref from the
        //         reference's.

        // ---- 7. Masking ("mult-mutual") -> per-pixel differences D ----
        // Bands: contrasts times S; mutual masking signal from min(|T|,|R|),
        // blurred (pu_dilate) and mixed across channels (xcm_weights); masked
        // difference using mask_p, mask_q, mask_c; soft clamp to d_max.
        // Baseband: D = |T * S_test - R * S_ref| (no masking).

        // ---- 8. Spatial pooling per band ----
        // Q_band[channel] = mean over pixels of D^beta, then ^(1/beta).

        // ---- 9. Pool bands, then channels -> this frame's Q ----
        // Over bands (beta_sch), weighting the baseband by baseband_weight and
        // channels by ch_chrom_w / ch_trans_w; then over the 4 channels
        // (beta_tch). (main then pools Q over frames with beta_t and turns it
        // into a JOD score with jod_a, jod_exp.)

        // ---- 10. Heatmap ----
        // Per-pixel D combined over channels (beta_tch) and bands, mapped
        // through the JOD formula.

        // Placeholders until stages 5-10 exist.
        q() = 0.0f;
        heatmap(x, y) = 0.0f;
    }

    void schedule() {
        schedule_slot(test_ring_write_slot, eotf);
        schedule_slot(ref_ring_write_slot, eotf);
    }

private:
    Var x{"x"}, y{"y"}, c{"c"};
    Func test_dkl, ref_dkl;
};

// ---- cvvdp_temporal_debug: stages 1-4 only, for tests -----------------------------

// The same inputs as cvvdp_frame, but outputs the result of stage 4 so
// tests/compare_temporal.py can check it against the official code. Built
// for the tests only; the program doesn't use it.
template<typename T>
class CvvdpTemporalDebug : public Halide::Generator<CvvdpTemporalDebug<T>> {
public:
    Halide::GeneratorInput<Buffer<T, 2>> test_y{"test_y"};
    Halide::GeneratorInput<Buffer<T, 2>> test_u{"test_u"};
    Halide::GeneratorInput<Buffer<T, 2>> test_v{"test_v"};
    Halide::GeneratorInput<Buffer<T, 2>> ref_y{"ref_y"};
    Halide::GeneratorInput<Buffer<T, 2>> ref_u{"ref_u"};
    Halide::GeneratorInput<Buffer<T, 2>> ref_v{"ref_v"};
    Halide::GeneratorInput<int> bit_depth{"bit_depth"};
    Halide::GeneratorInput<bool> chroma_subsampling_x{"chroma_subsampling_x"};
    Halide::GeneratorInput<bool> chroma_subsampling_y{"chroma_subsampling_y"};
    Halide::GeneratorInput<bool> bt2020{"bt2020"};
    Halide::GeneratorInput<int> eotf{"eotf"};
    Halide::GeneratorInput<float> y_peak{"y_peak"};
    Halide::GeneratorInput<float> y_black{"y_black"};
    Halide::GeneratorInput<float> y_refl{"y_refl"};
    Halide::GeneratorInput<float> gamma{"gamma"};
    Halide::GeneratorInput<Buffer<float, 2>> rgb2dkl{"rgb2dkl"};
    Halide::GeneratorInput<Buffer<float, 4>> test_ring{"test_ring"};
    Halide::GeneratorInput<Buffer<float, 4>> ref_ring{"ref_ring"};
    Halide::GeneratorInput<int> write_ring_index{"write_ring_index"};
    Halide::GeneratorInput<Buffer<float, 2>> temporal_filters{"temporal_filters"};

    Halide::GeneratorOutput<Buffer<float, 3>> test_ring_write_slot{"test_ring_write_slot"};
    Halide::GeneratorOutput<Buffer<float, 3>> ref_ring_write_slot{"ref_ring_write_slot"};
    // Stage 4's result: (x, y, channel, which) with 4 channels (sustained A,
    // RG, YV, transient A) and which = 0 for test, 1 for reference.
    Halide::GeneratorOutput<Buffer<float, 4>> temporal{"temporal"};

    void generate() {
        const DisplayExprs dm{eotf, y_peak, y_black, y_refl, gamma};
        Func test_rgb = yuv_to_rgb(test_y, test_u, test_v, bit_depth, chroma_subsampling_x,
                                   chroma_subsampling_y, bt2020, "test");
        Func ref_rgb = yuv_to_rgb(ref_y, ref_u, ref_v, bit_depth, chroma_subsampling_x,
                                  chroma_subsampling_y, bt2020, "ref");
        test_dkl = rgb_to_dkl(display_model(test_rgb, dm, "test"), rgb2dkl, "test");
        ref_dkl = rgb_to_dkl(display_model(ref_rgb, dm, "ref"), rgb2dkl, "ref");
        test_ring_write_slot(x, y, c) = test_dkl(x, y, c);
        ref_ring_write_slot(x, y, c) = ref_dkl(x, y, c);

        test_temporal = temporal_channels(test_dkl, test_ring, write_ring_index,
                                          temporal_filters, "test");
        ref_temporal = temporal_channels(ref_dkl, ref_ring, write_ring_index,
                                         temporal_filters, "ref");
        temporal(x, y, c, which) = select(which == 0, test_temporal(x, y, c), ref_temporal(x, y, c));
    }

    void schedule() {
        // Simple, not fast: compute each stage over the whole frame once. The
        // new frame's A, RG, YV are used by both the ring slot and the
        // filters, so they're computed once and stored.
        for (Func f : {test_dkl, ref_dkl, test_temporal, ref_temporal}) {
            f.compute_root().parallel(f.args()[1]);
        }
        temporal.bound(c, 0, 4).bound(which, 0, 2).parallel(y);
    }

private:
    Var x{"x"}, y{"y"}, c{"c"}, which{"which"};
    Func test_dkl, ref_dkl, test_temporal, ref_temporal;
};

// ---- cvvdp_pyramid_debug: stages 1-5 only, for tests ------------------------------

// The same inputs as cvvdp_frame, but outputs the result of stage 5 so
// tests/compare_pyramid.py can check it against the official code. Built for
// the tests only; the program doesn't use it.
template<typename T>
class CvvdpPyramidDebug : public Halide::Generator<CvvdpPyramidDebug<T>> {
public:
    Halide::GeneratorInput<Buffer<T, 2>> test_y{"test_y"};
    Halide::GeneratorInput<Buffer<T, 2>> test_u{"test_u"};
    Halide::GeneratorInput<Buffer<T, 2>> test_v{"test_v"};
    Halide::GeneratorInput<Buffer<T, 2>> ref_y{"ref_y"};
    Halide::GeneratorInput<Buffer<T, 2>> ref_u{"ref_u"};
    Halide::GeneratorInput<Buffer<T, 2>> ref_v{"ref_v"};
    Halide::GeneratorInput<int> bit_depth{"bit_depth"};
    Halide::GeneratorInput<bool> chroma_subsampling_x{"chroma_subsampling_x"};
    Halide::GeneratorInput<bool> chroma_subsampling_y{"chroma_subsampling_y"};
    Halide::GeneratorInput<bool> bt2020{"bt2020"};
    Halide::GeneratorInput<int> eotf{"eotf"};
    Halide::GeneratorInput<float> y_peak{"y_peak"};
    Halide::GeneratorInput<float> y_black{"y_black"};
    Halide::GeneratorInput<float> y_refl{"y_refl"};
    Halide::GeneratorInput<float> gamma{"gamma"};
    Halide::GeneratorInput<Buffer<float, 2>> rgb2dkl{"rgb2dkl"};
    Halide::GeneratorInput<Buffer<float, 4>> test_ring{"test_ring"};
    Halide::GeneratorInput<Buffer<float, 4>> ref_ring{"ref_ring"};
    Halide::GeneratorInput<int> write_ring_index{"write_ring_index"};
    Halide::GeneratorInput<Buffer<float, 2>> temporal_filters{"temporal_filters"};
    Halide::GeneratorInput<int> band_count{"band_count", 1, 1, cvvdp::kMaxBands};

    Halide::GeneratorOutput<Buffer<float, 3>> test_ring_write_slot{"test_ring_write_slot"};
    Halide::GeneratorOutput<Buffer<float, 3>> ref_ring_write_slot{"ref_ring_write_slot"};
    // Stage 5's result, one output per level b (pyramid_0 ... pyramid_13 in
    // the compiled function), each (x, y, channel) at level b's size with 10
    // channels:
    //   0-3  test contrast: sustained A, RG, YV, transient A
    //   4-7  reference contrast, the same channels
    //   8    test log10 L_bkg
    //   9    reference log10 L_bkg
    // Levels from band_count on aren't used; pass any size (e.g. 1x1x10) and
    // they're filled with 0.
    Halide::GeneratorOutput<Buffer<float, 3>[cvvdp::kMaxBands]> pyramid{"pyramid"};

    void generate() {
        const DisplayExprs dm{eotf, y_peak, y_black, y_refl, gamma};
        Func test_rgb = yuv_to_rgb(test_y, test_u, test_v, bit_depth, chroma_subsampling_x,
                                   chroma_subsampling_y, bt2020, "test");
        Func ref_rgb = yuv_to_rgb(ref_y, ref_u, ref_v, bit_depth, chroma_subsampling_x,
                                  chroma_subsampling_y, bt2020, "ref");
        test_dkl = rgb_to_dkl(display_model(test_rgb, dm, "test"), rgb2dkl, "test");
        ref_dkl = rgb_to_dkl(display_model(ref_rgb, dm, "ref"), rgb2dkl, "ref");
        test_ring_write_slot(x, y, c) = test_dkl(x, y, c);
        ref_ring_write_slot(x, y, c) = ref_dkl(x, y, c);

        test_temporal = temporal_channels(test_dkl, test_ring, write_ring_index,
                                          temporal_filters, "test");
        ref_temporal = temporal_channels(ref_dkl, ref_ring, write_ring_index,
                                         temporal_filters, "ref");

        Expr width = test_y.dim(0).extent();
        Expr height = test_y.dim(1).extent();
        test_pyr = spatial_decomposition(test_temporal, width, height, band_count, "test");
        ref_pyr = spatial_decomposition(ref_temporal, width, height, band_count, "ref");

        for (int b = 0; b < cvvdp::kMaxBands; b++) {
            // The clamps change nothing for the channels each branch is used
            // for; they stop Halide thinking contrast channels 4-9 are read
            // (the same reason as min(ch, 2) in temporal_channels).
            pyramid[b](x, y, c) = select(c < 4, test_pyr.contrast[b](x, y, clamp(c, 0, 3)),
                                         c < 8, ref_pyr.contrast[b](x, y, clamp(c - 4, 0, 3)),
                                         c == 8, test_pyr.log_background[b](x, y),
                                         ref_pyr.log_background[b](x, y));
        }
    }

    void schedule() {
        for (Func f : {test_dkl, ref_dkl, test_temporal, ref_temporal}) {
            f.compute_root().parallel(f.args()[1]);
        }
        schedule_pyramid(test_pyr);
        schedule_pyramid(ref_pyr);
        for (int b = 0; b < cvvdp::kMaxBands; b++) {
            pyramid[b].bound(c, 0, 10).parallel(y);
        }
    }

private:
    Var x{"x"}, y{"y"}, c{"c"};
    Func test_dkl, ref_dkl, test_temporal, ref_temporal;
    SpatialPyramid test_pyr, ref_pyr;
};

// ---- cvvdp_image: images ------------------------------------------------------------

template<typename T>
class CvvdpImage : public Halide::Generator<CvvdpImage<T>> {
public:
    // Test and reference images, RGB (x, y, channel).
    Halide::GeneratorInput<Buffer<T, 3>> test{"test"};
    Halide::GeneratorInput<Buffer<T, 3>> ref{"ref"};
    Halide::GeneratorInput<int> eotf{"eotf"};
    Halide::GeneratorInput<float> y_peak{"y_peak"};
    Halide::GeneratorInput<float> y_black{"y_black"};
    Halide::GeneratorInput<float> y_refl{"y_refl"};
    Halide::GeneratorInput<float> gamma{"gamma"};
    Halide::GeneratorInput<Buffer<float, 2>> rgb2dkl{"rgb2dkl"};

    Halide::GeneratorOutput<float> q{"q"};
    Halide::GeneratorOutput<Buffer<float, 2>> heatmap{"heatmap"};

    void generate() {
        const DisplayExprs dm{eotf, y_peak, y_black, y_refl, gamma};

        // ---- 1. Input -> RGB (0..1) ----
        const float max_value = static_cast<float>(std::numeric_limits<T>::max());
        Func test_rgb = image_to_rgb(test, max_value, "test");
        Func ref_rgb = image_to_rgb(ref, max_value, "ref");

        // ---- 2. Display model ----   ---- 3. RGB -> A, RG, YV ----
        Func test_dkl = rgb_to_dkl(display_model(test_rgb, dm, "test"), rgb2dkl, "test");
        Func ref_dkl = rgb_to_dkl(display_model(ref_rgb, dm, "ref"), rgb2dkl, "ref");

        // ---- 4. No temporal filtering: the 3 channels are used as they are
        //         (sustained A, RG, YV; no transient channel). ----
        // ---- 5-8. As for video frames, with 3 channels. ----
        // ---- 9. As for video, then Q *= image_int. ----
        // ---- 10. Heatmap as for video. ----

        // Placeholders until stages 4-10 exist. (test_dkl and ref_dkl are
        // unused until then, so Halide leaves them out.)
        (void)test_dkl;
        (void)ref_dkl;
        q() = 0.0f;
        heatmap(x, y) = 0.0f;
    }

private:
    Var x{"x"}, y{"y"};
};

// The 8- and 16-bit versions. (Type aliases, because the registration macro
// can't take a name containing < >.)
using CvvdpPadU8 = CvvdpPad<uint8_t>;
using CvvdpPadU16 = CvvdpPad<uint16_t>;
using CvvdpFrameU8 = CvvdpFrame<uint8_t>;
using CvvdpFrameU16 = CvvdpFrame<uint16_t>;
using CvvdpImageU8 = CvvdpImage<uint8_t>;
using CvvdpImageU16 = CvvdpImage<uint16_t>;
using CvvdpTemporalDebugU8 = CvvdpTemporalDebug<uint8_t>;
using CvvdpTemporalDebugU16 = CvvdpTemporalDebug<uint16_t>;
using CvvdpPyramidDebugU8 = CvvdpPyramidDebug<uint8_t>;
using CvvdpPyramidDebugU16 = CvvdpPyramidDebug<uint16_t>;

}  // namespace

HALIDE_REGISTER_GENERATOR(CvvdpPadU8, cvvdp_pad_u8)
HALIDE_REGISTER_GENERATOR(CvvdpPadU16, cvvdp_pad_u16)
HALIDE_REGISTER_GENERATOR(CvvdpFrameU8, cvvdp_frame_u8)
HALIDE_REGISTER_GENERATOR(CvvdpFrameU16, cvvdp_frame_u16)
HALIDE_REGISTER_GENERATOR(CvvdpImageU8, cvvdp_image_u8)
HALIDE_REGISTER_GENERATOR(CvvdpImageU16, cvvdp_image_u16)
HALIDE_REGISTER_GENERATOR(CvvdpTemporalDebugU8, cvvdp_temporal_debug_u8)
HALIDE_REGISTER_GENERATOR(CvvdpTemporalDebugU16, cvvdp_temporal_debug_u16)
HALIDE_REGISTER_GENERATOR(CvvdpPyramidDebugU8, cvvdp_pyramid_debug_u8)
HALIDE_REGISTER_GENERATOR(CvvdpPyramidDebugU16, cvvdp_pyramid_debug_u16)
