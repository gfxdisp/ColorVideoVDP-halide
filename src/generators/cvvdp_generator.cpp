// The ColorVideoVDP Halide pipelines.
//
// Three generators, sharing the stage functions below:
//   cvvdp_pad_*    Padding frames: colour-transform one test and one reference
//                  frame into their ring buffer slots, nothing else.
//   cvvdp_frame_*  Real video frames: the same, then the rest of the metric
//                  using the ring buffers; outputs Q. (The heatmap output
//                  is commented out for now: it will be optional.)
//   cvvdp_image_*  Images: no ring buffers or temporal channels.
//   cvvdp_temporal_debug_*  Tests only: stages 1-4, outputting stage 4's
//                  result so it can be checked against the official code.
//   cvvdp_levels_debug_*    Tests only: stages 1-5, 1-6 or 1-7, outputting
//                  that stage's result per pyramid level.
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
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

#include "csf_lut.h"       // cvvdp::kCsfLutLuminance (generated from data/)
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

// ---- Schedule building blocks ------------------------------------------------------

// How many rows each parallel task computes. One row per task (plain
// parallel(y)) spends a lot of time handing out tasks and waiting for them;
// a strip of rows per task amortises that.
constexpr int kRowsPerTask = 8;

// How every split below handles a last vector or strip that's only partly
// needed (a width that isn't a multiple of the vector size, a height that
// isn't a multiple of kRowsPerTask): compute only the points that are
// needed. Halide's default for internal Funcs rounds the computed region up
// instead, which grows what each Func asks of the Funcs it reads, and at
// level 0 that reaches the input ring buffers past their edge.
constexpr TailStrategy kTail = TailStrategy::GuardWithIf;

// The basic CPU schedule for a stored Func whose first two arguments are x
// and y: computed once over everything that's read of it (compute_root), x
// in vectors of `vector_size` floats (one SIMD instruction per operation:
// the target's natural vector size, e.g. 8 with AVX2), rows in parallel in
// strips of kRowsPerTask.
void store_vectorized(Func f, int vector_size) {
    Var x = f.args()[0], y = f.args()[1];
    f.compute_root().vectorize(x, vector_size, kTail).parallel(y, kRowsPerTask, kTail);
}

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

// ---- GPU schedule building blocks (CUDA, Vulkan) -------------------------------------
//
// On a GPU every stored (compute_root) Func, or each stage of one, becomes
// its own kernel. gpu_tile splits the image into tiles of kGpuTile x
// kGpuTile pixels: each tile is a block, each pixel in it a thread. A simple
// first schedule, the same structure as the CPU one; tuning comes later.

constexpr int kGpuTile = 16;
// Threads per block for 1D work (one thread per row, e.g. the row sums).
constexpr int kGpuThreads1d = 64;
// How many partial sums each row of a reduction is split into on the GPU,
// one per thread (as the CPU's vector lanes, but wider).
constexpr int kGpuLanes = 32;

// A stored Func with arguments (x, y[, c]) as one GPU kernel: a thread per
// pixel in 16x16 tiles, looping over the channels inside the thread.
void gpu_store(Func f) {
    Var x = f.args()[0], y = f.args()[1];
    Var xi(f.name() + "_xi"), yi(f.name() + "_yi");
    f.compute_root();
    if (f.dimensions() >= 3) {
        f.reorder(f.args()[2], x, y);
    }
    f.gpu_tile(x, y, xi, yi, kGpuTile, kGpuTile, kTail);
}

// The GPU version of schedule_slot: the colour stage (or a ring slot
// output), channels unrolled inside each thread, one kernel per EOTF.
void schedule_slot_gpu(Func slot, const Expr &eotf) {
    Var x = slot.args()[0], y = slot.args()[1], c = slot.args()[2];
    Var xi(slot.name() + "_xi"), yi(slot.name() + "_yi");
    slot.bound(c, 0, 3).reorder(c, x, y).unroll(c).gpu_tile(x, y, xi, yi, kGpuTile, kGpuTile, kTail);
    specialize_eotf(slot, eotf);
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
    // baseband_sum is the sum it divides, kept with the domain it sums over
    // (baseband_pixels) so the GPU schedule can split it by rows.
    std::vector<Func> baseband_mean, baseband_sum;
    std::vector<RDom> baseband_pixels;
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
        pyr.baseband_sum.push_back(mean);
        pyr.baseband_pixels.push_back(r);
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
// and stored, x in vectors and rows in parallel (store_vectorized). (Left
// inline, Halide would recompute each level inside every read of the next,
// which grows exponentially with the number of levels.) contrast and
// log_background stay inline: they are computed where they're read. The
// baseband mean (a single value) is summed on one thread.
void schedule_pyramid(const SpatialPyramid &pyr, int vector_size) {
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
            if (f.dimensions() >= 2) {
                store_vectorized(f, vector_size);
            } else {
                f.compute_root();
            }
        }
    }
}

// Sums a whole level on the GPU: split into one sum per row (rfactor), a
// thread per row, then the row sums added by a single GPU thread. (A single
// thread summing the whole level would take milliseconds at level 0.)
// sum: a Func with one update that sums over `pixels` (x, then y).
void schedule_level_sum_gpu(Func sum, const RDom &pixels) {
    // gpu_tile(v, v_thread, n): v now numbers the blocks, v_thread the n
    // threads in each.
    Var row(sum.name() + "_row"), row_thread(sum.name() + "_row_thread");
    Func rows = sum.update().rfactor(pixels.y, row);
    rows.compute_root().gpu_tile(row, row_thread, kGpuThreads1d, kTail);
    rows.update().gpu_tile(row, row_thread, kGpuThreads1d, kTail);
    sum.compute_root().gpu_single_thread();
    sum.update().gpu_single_thread();
}

// The GPU version of schedule_pyramid: the same Funcs stored, each as a GPU
// kernel (gpu_store). The baseband mean's sum is split by rows; the mean
// itself (the sum divided by the pixel count) stays inline.
void schedule_pyramid_gpu(const SpatialPyramid &pyr) {
    for (int b = 0; b < cvvdp::kMaxBands; b++) {
        if (b > 0) {
            gpu_store(pyr.gaussian[b]);
            gpu_store(pyr.reduce_vertical[b]);
        }
        if (pyr.expanded[b].defined()) {
            gpu_store(pyr.expanded[b]);
            gpu_store(pyr.expand_vertical[b]);
        }
        schedule_level_sum_gpu(pyr.baseband_sum[b], pyr.baseband_pixels[b]);
    }
}

// ---- Stage 6: contrast sensitivity (castleCSF, csf "weber_fixed_size") ----------

// S at one level for one image, (x, y, ch), from the level's log10 L_bkg:
// castleCSF.sensitivity's second step, the lookup at the background
// luminance. (Its first step, at the band's frequency, is done by main:
// csf_curves() in src/csf.cpp gives curves(i, ch, band) = log10 S at the
// table's i-th luminance, with the sensitivity correction included.)
//
// The table's luminances are evenly spaced in log10, so the position of
// log L_bkg on it is
//   pos = (log L_bkg - log L[0]) / (log L[31] - log L[0]) * 31
// and log S is the straight line between the two rows either side of pos:
//   extrapolate false (0.5.6, interp1q): pos clamped to 0..31 first, so
//       outside the table it holds the end value;
//   extrapolate true (0.6.0, interp1d_equally_spaced): only the row is
//       clamped (0..30) and the weight isn't, so it continues the end
//       segment. Blended with torch.lerp's formula.
// S = 10^(log S).
template<typename Curves>
Func sensitivity(const Func &log_background, const Curves &curves, int band,
                 const Expr &extrapolate, const std::string &name) {
    Var x("x"), y("y"), ch("ch");
    const int last = cvvdp::kCsfLutSize - 1;
    // In float32, like the official (torch.log10 of the float32 table).
    const float start = std::log10(static_cast<float>(cvvdp::kCsfLutLuminance[0]));
    const float end = std::log10(static_cast<float>(cvvdp::kCsfLutLuminance[last]));
    Expr pos = (log_background(x, y) - start) / (end - start) * static_cast<float>(last);

    // 0.5.6: interp1q (get_interpolants_quick). pos >= 0 after the clamp,
    // so the cast to int rounds down.
    Expr held_pos = clamp(pos, 0.0f, static_cast<float>(last));
    Expr held_row = cast<int>(held_pos);
    Expr held_frac = held_pos - cast<float>(held_row);
    Expr held_next = min(held_row + 1, last);
    Expr held = curves(held_row, ch, band) * (1.0f - held_frac) +
                curves(held_next, ch, band) * held_frac;

    // 0.6.0: interp1d_equally_spaced, finishing with torch.lerp(y0, y1, w).
    Expr row = clamp(cast<int>(floor(pos)), 0, last - 1);
    Expr weight = pos - cast<float>(row);
    Expr y0 = curves(row, ch, band);
    Expr y1 = curves(row + 1, ch, band);
    Expr extrapolated = select(abs(weight) < 0.5f, y0 + weight * (y1 - y0),
                               y1 - (y1 - y0) * (1.0f - weight));

    Func s(name + "_sensitivity");
    s(x, y, ch) = pow(10.0f, select(extrapolate, extrapolated, held));
    return s;
}

// Stage 6's result: S_test[b] and S_ref[b] (x, y, ch) per level, ch the 4
// temporal channels. Levels from band_count on are unused (curves is 0 there).
struct Sensitivities {
    std::vector<Func> test, ref;
};

// compute_CSF: the sensitivities of every level for both images.
//   lum_adapt_reference true (0.5.6): both use the reference's L_bkg;
//   false (0.6.0): each uses its own.
template<typename Curves>
Sensitivities contrast_sensitivity(const SpatialPyramid &test_pyr, const SpatialPyramid &ref_pyr,
                                   const Curves &curves, const Expr &lum_adapt_reference,
                                   const Expr &extrapolate) {
    Var x("x"), y("y");
    Sensitivities s;
    for (int b = 0; b < cvvdp::kMaxBands; b++) {
        const std::string level = "_l" + std::to_string(b);
        Func test_adapt("test" + level + "_adapt_log_bkg");
        test_adapt(x, y) = select(lum_adapt_reference, ref_pyr.log_background[b](x, y),
                                  test_pyr.log_background[b](x, y));
        s.test.push_back(sensitivity(test_adapt, curves, b, extrapolate, "test" + level));
        s.ref.push_back(
            sensitivity(ref_pyr.log_background[b], curves, b, extrapolate, "ref" + level));
    }
    return s;
}

// ---- Stage 7: masking ("mult-mutual") -> per-pixel differences D ----------------

// The phase-uncertainty blur's 1D kernel, as the official builds it
// (torchvision's GaussianBlur in 0.5.6, SeparableGaussianBlur in 0.6.0; the
// same kernel): size = int(4 * pu_dilate) + 1 taps at -half..half, Gaussian
// with sigma = pu_dilate, normalised to sum 1, in float32.
std::vector<float> phase_uncertainty_kernel() {
    const float sigma = static_cast<float>(cvvdp::kPuDilate);
    const int size = 4 * cvvdp::kPuDilate + 1;
    const float half = (size - 1) * 0.5f;
    std::vector<float> kernel(size);
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        const float t = (static_cast<float>(i) - half) / sigma;
        kernel[i] = std::exp(-0.5f * t * t);
        sum += kernel[i];
    }
    for (float &k : kernel) {
        k /= sum;
    }
    return kernel;
}

// Stage 7's Funcs for one level: the result D and the intermediate steps, kept
// so the schedule can decide where each is computed.
struct MaskingLevel {
    Func masker;          // min(|T'|, |R'|), (x, y, c)
    Func blur_vertical;   // the blur's first pass
    Func masker_power;    // safe_pow(phase-uncertain masker, q), (x, y, c)
    Func difference;      // D, (x, y, c)
};

// apply_masking_model with "mult-mutual" (both versions), and the baseband's
// unmasked difference, for every level. channels: 4 for video (3 for images).
//
// Per Laplacian band, channel c and pixel, with T, R the stage 5 contrasts
// and S_test, S_ref the stage 6 sensitivities:
//   T' = T * S_test * g_c,  R' = R * S_ref * g_c      g = [1, 1.45, 1, 1]
//   m  = min(|T'|, |R'|)                              the mutual masker
//   m  = blur(m) * 10^mask_c                          phase uncertainty: a
//        13-tap Gaussian, sigma pu_dilate, edges mirrored without repeating
//        the edge pixel (torch "reflect"); not blurred if the level is 6
//        pixels or smaller either way
//   m_q[k] = safe_pow(m[k], q[k])                     safe_pow(x, p) = (x + 1e-5)^p - 1e-5^p
//   M[c] = sum over k of m_q[k] * 2^xcm[k][c]         cross-channel masking
//   D_u = safe_pow(|T' - R'|, p) / (1 + M[c])
//   D   = D_max * D_u / (D_max + D_u)                 soft clamp, D_max = 10^d_max
// Baseband (no masking): lum_adapt_reference true (0.5.6): |T - R| * S_ref
// (S_test is S_ref then); false (0.6.0): |T * S_test - R * S_ref|.
// Levels from band_count on are 0.
template<typename MaskQ, typename XcmPow>
std::vector<MaskingLevel> masked_differences(const SpatialPyramid &test_pyr,
                                             const SpatialPyramid &ref_pyr,
                                             const Sensitivities &s, const Expr &band_count,
                                             const Expr &lum_adapt_reference, const Expr &mask_p,
                                             const MaskQ &mask_q, const XcmPow &xcm_pow,
                                             const Expr &d_max_pow, int channels) {
    Var x("x"), y("y"), c("c");
    const std::vector<float> kernel = phase_uncertainty_kernel();
    const int radius = static_cast<int>(kernel.size()) / 2;
    const float mask_c_pow = std::pow(10.0f, cvvdp::kMaskC);
    const float epsilon = 0.00001f;  // safe_pow's

    std::vector<MaskingLevel> levels;
    for (int b = 0; b < cvvdp::kMaxBands; b++) {
        const std::string name = "l" + std::to_string(b);
        MaskingLevel level;
        Expr T = test_pyr.contrast[b](x, y, c);
        Expr R = ref_pyr.contrast[b](x, y, c);
        Expr S_test = s.test[b](x, y, c);
        Expr S_ref = s.ref[b](x, y, c);

        // Baseband version (used if b == band_count - 1).
        Expr baseband = select(lum_adapt_reference, abs(T - R) * S_ref, abs(T * S_test - R * S_ref));
        Expr is_baseband = b == band_count - 1;

        if (b + 1 == cvvdp::kMaxBands) {
            // The last possible level can only be the baseband.
            level.difference = Func(name + "_difference");
            level.difference(x, y, c) = select(is_baseband, baseband, 0.0f);
            levels.push_back(level);
            continue;
        }

        // Laplacian band version (used if b < band_count - 1).
        Expr gain = select(c == 1, 1.45f, 1.0f);
        Expr T_p = T * S_test * gain;
        Expr R_p = R * S_ref * gain;

        level.masker = Func(name + "_masker");
        level.masker(x, y, c) = min(abs(T_p), abs(R_p));

        // Phase uncertainty. mirror_interior is torch's "reflect" padding.
        Expr w = test_pyr.width[b];
        Expr h = test_pyr.height[b];
        Func mirrored = BoundaryConditions::mirror_interior(level.masker, {Range(0, w), Range(0, h)});
        Expr vertical = 0.0f;
        for (int i = 0; i < static_cast<int>(kernel.size()); i++) {
            vertical += kernel[i] * mirrored(x, y + i - radius, c);
        }
        level.blur_vertical = Func(name + "_masker_blur_y");
        level.blur_vertical(x, y, c) = vertical;
        Expr blurred = 0.0f;
        for (int i = 0; i < static_cast<int>(kernel.size()); i++) {
            blurred += kernel[i] * level.blur_vertical(x + i - radius, y, c);
        }
        Expr big_enough = w > 2 * cvvdp::kPuDilate && h > 2 * cvvdp::kPuDilate;
        Expr masker = select(big_enough, blurred, level.masker(x, y, c)) * mask_c_pow;

        Expr q = mask_q(c);
        level.masker_power = Func(name + "_masker_power");
        level.masker_power(x, y, c) = pow(masker + epsilon, q) - pow(epsilon, q);

        // Cross-channel masking: every channel's masker, weighted.
        Expr M = 0.0f;
        for (int k = 0; k < channels; k++) {
            M += level.masker_power(x, y, k) * xcm_pow(k, c);
        }
        Expr D_u = (pow(abs(T_p - R_p) + epsilon, mask_p) - pow(epsilon, mask_p)) / (1.0f + M);
        Expr band = d_max_pow * D_u / (d_max_pow + D_u);
        Expr is_band = b < band_count - 1;

        level.difference = Func(name + "_difference");
        level.difference(x, y, c) = select(is_band, band, is_baseband, baseband, 0.0f);
        levels.push_back(level);
    }
    return levels;
}

// ---- Stages 8-9: pooling -> this frame's Q -----------------------------------------

// The official safe_pow: x^p with a small offset so it has a derivative at 0,
//   safe_pow(x, p) = (x + 1e-5)^p - 1e-5^p.
// All the official pooling (lp_norm) goes through it.
Expr safe_pow(const Expr &x, float p) {
    const float epsilon = 0.00001f;
    return pow(x + epsilon, p) - std::pow(epsilon, p);
}

// Stage 8's sums, kept with their reduction domains for the schedule.
struct PoolingFuncs {
    std::vector<Func> band_sum;   // per level: sum over pixels of safe_pow(D, beta), (c)
    std::vector<RDom> pixels;     // the domain each sum runs over
    Func q;                       // the frame's Q, ()
};

// Stages 8 and 9: the frame's Q from stage 7's differences, as the official
// process_block_of_frames (spatial pooling) and do_pooling_and_jods (without
// the frame pooling and JOD mapping, which main does). With
// lp_norm(x, p) = safe_pow(sum of safe_pow(x, p) [/ N], 1/p):
//   Stage 8, per band b and channel c, averaged over the level's pixels:
//     Q[b][c] = lp_norm over pixels of D, beta (2), normalised
//   Stage 9, over bands, then channels (summed, not averaged):
//     Q_sc[c] = lp_norm over b of Q[b][c] * w_c * bw[b][c], beta_sch (4)
//       w = [1, ch_chrom_w, ch_chrom_w, ch_trans_w]
//       bw = baseband_weight[c] for the baseband, 1 for the other bands
//     Q = lp_norm over c of Q_sc[c], beta_tch (4)
// Only the band_count bands in use are pooled.
template<typename BasebandWeight>
PoolingFuncs pool_frame(const std::vector<MaskingLevel> &differences, const SpatialPyramid &pyr,
                        const Expr &band_count, const Expr &ch_trans_w,
                        const BasebandWeight &baseband_weight, int channels) {
    Var c("c");
    PoolingFuncs pooling;
    std::vector<Expr> band_terms(channels, Expr(0.0f));
    for (int b = 0; b < cvvdp::kMaxBands; b++) {
        const std::string name = "l" + std::to_string(b);
        // Stage 8.
        RDom r(0, pyr.width[b], 0, pyr.height[b], name + "_pixels");
        Func sum(name + "_band_sum");
        sum(c) = 0.0f;
        sum(c) += safe_pow(differences[b].difference(r.x, r.y, c), cvvdp::kBeta);
        pooling.band_sum.push_back(sum);
        pooling.pixels.push_back(r);

        // Stage 9's sum over bands, one term per band in use.
        for (int ch = 0; ch < channels; ch++) {
            Expr pixel_count = cast<float>(pyr.width[b] * pyr.height[b]);
            Expr band_q = safe_pow(sum(ch) / pixel_count, 1.0f / cvvdp::kBeta);
            Expr channel_weight = (ch == 0) ? Expr(1.0f)
                                  : (ch < 3) ? Expr(cvvdp::kChChromW)
                                             : ch_trans_w;
            Expr band_weight = select(b == band_count - 1, baseband_weight(ch), 1.0f);
            band_terms[ch] += select(b < band_count,
                                     safe_pow(band_q * channel_weight * band_weight, cvvdp::kBetaSch),
                                     0.0f);
        }
    }
    Expr channel_sum = 0.0f;
    for (int ch = 0; ch < channels; ch++) {
        Expr q_channel = safe_pow(band_terms[ch], 1.0f / cvvdp::kBetaSch);
        channel_sum += safe_pow(q_channel, cvvdp::kBetaTch);
    }
    pooling.q = Func("frame_q");
    pooling.q() = safe_pow(channel_sum, 1.0f / cvvdp::kBetaTch);
    return pooling;
}

// The schedule for stage 8's sums, in two splits (Halide's rfactor):
//   1. each level's sum becomes one sum per row, rows(row, c), computed in
//      parallel strips of rows; then the row sums are added;
//   2. each row's sum is split into vector_size running sums, one per SIMD
//      lane, lanes(lane, row, c): pixel x goes to lane x % vector_size, so
//      a whole vector of consecutive pixels is added at once. The lanes are
//      added at the end of the row.
// A sum can't be vectorised directly, because every lane would add into the
// same total; the lane sums fix that. This loop is where D (and everything
// inline before it: contrast, S, the second blur pass) is evaluated, so it
// is the one that most needs vectors. Besides the speed, the splits keep
// float32 rounding small: no running total covers more than 1/vector_size
// of a row, or one column of row totals.
void schedule_pooling(const PoolingFuncs &pooling, int vector_size) {
    for (int b = 0; b < cvvdp::kMaxBands; b++) {
        Func sum = pooling.band_sum[b];
        const RDom &pixels = pooling.pixels[b];
        Var row("row"), lane("lane");
        RVar x_vector("x_vector"), x_lane("x_lane");
        Func rows = sum.update().rfactor(pixels.y, row);
        Func lanes = rows.update().split(pixels.x, x_vector, x_lane, vector_size).rfactor(x_lane, lane);
        sum.compute_root();
        rows.compute_root().update().parallel(row, kRowsPerTask, kTail);
        lanes.compute_at(rows, row).vectorize(lane);
        lanes.update().vectorize(lane);
    }
}

// A simple CPU schedule for stage 7: the masker (read by every tap of the
// blur), the blur's first pass and the masker powers (read by every channel's
// cross-channel sum) are each computed once over their level and stored, x
// in vectors and rows in parallel (store_vectorized).
void schedule_masking(const std::vector<MaskingLevel> &levels, int vector_size) {
    for (const MaskingLevel &level : levels) {
        for (Func f : {level.masker, level.blur_vertical, level.masker_power}) {
            if (f.defined()) {
                store_vectorized(f, vector_size);
            }
        }
    }
}

// The GPU version of schedule_masking: the same three Funcs stored, each as
// a GPU kernel.
void schedule_masking_gpu(const std::vector<MaskingLevel> &levels) {
    for (const MaskingLevel &level : levels) {
        for (Func f : {level.masker, level.blur_vertical, level.masker_power}) {
            if (f.defined()) {
                gpu_store(f);
            }
        }
    }
}

// The GPU version of schedule_pooling, the same two splits:
//   1. each level's sum into one sum per row, rows(row, c);
//   2. each row's sum into kGpuLanes partial sums, lanes(lane, row, c):
//      pixel x goes to lane x % kGpuLanes.
// lanes is one kernel with a thread per (lane, row), in 32 x 8 blocks, each
// summing every kGpuLanes-th pixel of its row (this is where D and everything
// inline before it is evaluated); rows adds the lanes, a thread per row; a
// single thread adds the rows. q, the frame's value from all the sums, is
// computed by a single thread too, so nothing is copied back to the CPU but
// that one float.
void schedule_pooling_gpu(const PoolingFuncs &pooling) {
    for (int b = 0; b < cvvdp::kMaxBands; b++) {
        Func sum = pooling.band_sum[b];
        const RDom &pixels = pooling.pixels[b];
        // In gpu_tile, the original variables number the blocks and the
        // *_thread ones the threads in each block.
        Var row("row"), lane("lane"), row_thread("row_thread"), lane_thread("lane_thread");
        RVar x_group("x_group"), x_lane("x_lane");
        Func rows = sum.update().rfactor(pixels.y, row);
        Func lanes = rows.update().split(pixels.x, x_group, x_lane, kGpuLanes).rfactor(x_lane, lane);
        sum.compute_root().gpu_single_thread();
        sum.update().gpu_single_thread();
        rows.compute_root().gpu_tile(row, row_thread, kGpuThreads1d, kTail);
        rows.update().gpu_tile(row, row_thread, kGpuThreads1d, kTail);
        lanes.compute_root().gpu_tile(lane, row, lane_thread, row_thread, kGpuLanes, 8, kTail);
        lanes.update().gpu_tile(lane, row, lane_thread, row_thread, kGpuLanes, 8, kTail);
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
        if (this->get_target().has_gpu_feature()) {
            // GPU build (CUDA or Vulkan): the slots are on the GPU too.
            schedule_slot_gpu(test_ring_write_slot, eotf);
            schedule_slot_gpu(ref_ring_write_slot, eotf);
            return;
        }
        const int vector_size = this->template natural_vector_size<float>();
        schedule_slot(test_ring_write_slot, eotf, vector_size);
        schedule_slot(ref_ring_write_slot, eotf, vector_size);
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
    // Stage 6: the CSF curves, (32, 4, kMaxBands), from csf_curves() (csf.h),
    // and the version's lum_adapt_reference and csf_extrapolate.
    Halide::GeneratorInput<Buffer<float, 3>> csf_curves{"csf_curves"};
    Halide::GeneratorInput<bool> lum_adapt_reference{"lum_adapt_reference"};
    Halide::GeneratorInput<bool> csf_extrapolate{"csf_extrapolate"};
    // Stage 7: the version's masking values, from masking_params() (masking.h).
    Halide::GeneratorInput<float> mask_p{"mask_p"};
    Halide::GeneratorInput<Buffer<float, 1>> mask_q{"mask_q"};      // (4)
    Halide::GeneratorInput<Buffer<float, 2>> xcm_pow{"xcm_pow"};    // (4, 4): 2^xcm_weights
    Halide::GeneratorInput<float> d_max_pow{"d_max_pow"};           // 10^d_max
    // Stage 9: the version's transient channel weight and baseband weights (4).
    Halide::GeneratorInput<float> ch_trans_w{"ch_trans_w"};
    Halide::GeneratorInput<Buffer<float, 1>> baseband_weight{"baseband_weight"};

    // = ring.sliced(3, write_ring_index)
    Halide::GeneratorOutput<Buffer<float, 3>> test_ring_write_slot{"test_ring_write_slot"};
    Halide::GeneratorOutput<Buffer<float, 3>> ref_ring_write_slot{"ref_ring_write_slot"};
    Halide::GeneratorOutput<float> q{"q"};  // this frame's quality value
    // Commented out for now: the heatmap will be an optional, separate pipeline.
    // Halide::GeneratorOutput<Buffer<float, 2>> heatmap{"heatmap"};  // per-pixel difference (x, y)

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
        test_temporal = temporal_channels(test_dkl, test_ring, write_ring_index,
                                          temporal_filters, "test");
        ref_temporal = temporal_channels(ref_dkl, ref_ring, write_ring_index,
                                         temporal_filters, "ref");

        // ---- 5. Spatial decomposition (weber_g1 contrast) ----
        // Laplacian pyramid of each channel -> frequency bands, as contrast:
        // band / L_bkg, where L_bkg is the blurred sustained A channel of the
        // same image (expand(g[b+1])), or its mean for the baseband (the last
        // band). See spatial_decomposition(). (tests/compare_pyramid.py
        // checks it through the cvvdp_pyramid_debug pipeline.)
        Expr width = test_y.dim(0).extent();
        Expr height = test_y.dim(1).extent();
        test_pyr = spatial_decomposition(test_temporal, width, height, band_count, "test");
        ref_pyr = spatial_decomposition(ref_temporal, width, height, band_count, "ref");

        // ---- 6. Contrast sensitivity (castleCSF, "weber_fixed_size") ----
        // Sensitivity S per band and channel from the band's frequency, the
        // temporal frequency (0 Hz sustained, 5 Hz transient) and log L_bkg,
        // times 10^(sensitivity_correction/20): main interpolates the CSF
        // table at each band's frequency (csf_curves), and this looks the
        // result up at each pixel's L_bkg. See contrast_sensitivity().
        //   0.5.6 (lum_adapt_reference = true): S from the reference's L_bkg,
        //         used for both test and reference.
        //   0.6.0 (false): S_test from the test's L_bkg, S_ref from the
        //         reference's.
        // (tests/compare_csf.py checks it through cvvdp_csf_debug.)
        const Sensitivities sensitivities = contrast_sensitivity(
            test_pyr, ref_pyr, csf_curves, lum_adapt_reference, csf_extrapolate);

        // ---- 7. Masking ("mult-mutual") -> per-pixel differences D ----
        // Bands: contrasts times S; mutual masking signal from min(|T|,|R|),
        // blurred (pu_dilate) and mixed across channels (xcm_weights); masked
        // difference using mask_p, mask_q, mask_c; soft clamp to d_max.
        // Baseband: |T - R| * S (0.5.6) or |T * S_test - R * S_ref| (0.6.0),
        // no masking. See masked_differences(). (tests/compare_masking.py
        // checks it through cvvdp_masking_debug.)
        differences = masked_differences(test_pyr, ref_pyr, sensitivities, band_count,
                                         lum_adapt_reference, mask_p, mask_q, xcm_pow, d_max_pow, 4);

        // ---- 8. Spatial pooling per band ----
        // Q_band[channel] = mean over pixels of D^beta, then ^(1/beta).
        // ---- 9. Pool bands, then channels -> this frame's Q ----
        // Over bands (beta_sch), weighting the baseband by baseband_weight and
        // channels by ch_chrom_w / ch_trans_w; then over the 4 channels
        // (beta_tch). See pool_frame(). (main then pools Q over frames with
        // beta_t and turns it into a JOD score with jod_a, jod_exp;
        // tests/compare_jod.py checks the per-frame Q and the JOD.)
        pooling = pool_frame(differences, test_pyr, band_count, ch_trans_w, baseband_weight, 4);
        q() = pooling.q();

        // ---- 10. Heatmap ----
        // Per-pixel D combined over channels (beta_tch) and bands, mapped
        // through the JOD formula. (Commented out for now; see the output.)
        // heatmap(x, y) = 0.0f;
    }

    void schedule() {
        if (this->get_target().has_gpu_feature()) {
            schedule_gpu();
            return;
        }
        // A simple CPU schedule: every stage is computed over its whole
        // frame or level once and stored, x in vectors of the target's
        // natural size (8 floats with AVX2), rows in parallel strips.
        const int vector_size = this->template natural_vector_size<float>();
        //
        // The new frame's A, RG, YV are used by both the ring slot and the
        // temporal filters, so they're stored; one copy of their loop per
        // EOTF (see schedule_slot).
        for (Func f : {test_dkl, ref_dkl}) {
            f.compute_root();
            schedule_slot(f, eotf, vector_size);
        }
        // The ring slots just copy dkl.
        test_ring_write_slot.bound(c, 0, 3)
            .reorder(c, x, y)
            .unroll(c)
            .vectorize(x, vector_size, kTail)
            .parallel(y, kRowsPerTask, kTail);
        ref_ring_write_slot.bound(c, 0, 3)
            .reorder(c, x, y)
            .unroll(c)
            .vectorize(x, vector_size, kTail)
            .parallel(y, kRowsPerTask, kTail);
        // Temporal filtering: the first frame's term (the pure definition),
        // then the sum over the older frames (the update), each with x in
        // vectors and rows in parallel; the frame loop runs inside.
        for (Func f : {test_temporal, ref_temporal}) {
            store_vectorized(f, vector_size);
            f.update()
                .vectorize(f.args()[0], vector_size, kTail)
                .parallel(f.args()[1], kRowsPerTask, kTail);
        }
        schedule_pyramid(test_pyr, vector_size);
        schedule_pyramid(ref_pyr, vector_size);
        schedule_masking(differences, vector_size);
        schedule_pooling(pooling, vector_size);
    }

    // A simple GPU schedule (CUDA or Vulkan), the same structure as the CPU
    // one: every stored stage is one GPU kernel over its whole frame or
    // level. The inputs (YUV planes, ring buffers) are read on the GPU and
    // the ring slots written there, so the ring buffers never leave the GPU;
    // only q comes back.
    void schedule_gpu() {
        for (Func f : {test_dkl, ref_dkl}) {
            f.compute_root();
            schedule_slot_gpu(f, eotf);
        }
        // The ring slots just copy dkl.
        Var xi("slot_xi"), yi("slot_yi");
        test_ring_write_slot.bound(c, 0, 3).reorder(c, x, y).unroll(c).gpu_tile(x, y, xi, yi, kGpuTile, kGpuTile, kTail);
        ref_ring_write_slot.bound(c, 0, 3).reorder(c, x, y).unroll(c).gpu_tile(x, y, xi, yi, kGpuTile, kGpuTile, kTail);
        // Temporal filtering: the first frame's term, then the sum over the
        // older frames, each a kernel with a thread per pixel.
        for (Func f : {test_temporal, ref_temporal}) {
            gpu_store(f);
            Var txi(f.name() + "_update_xi"), tyi(f.name() + "_update_yi");
            f.update()
                .reorder(f.args()[2], f.args()[0], f.args()[1])
                .gpu_tile(f.args()[0], f.args()[1], txi, tyi, kGpuTile, kGpuTile, kTail);
        }
        schedule_pyramid_gpu(test_pyr);
        schedule_pyramid_gpu(ref_pyr);
        schedule_masking_gpu(differences);
        schedule_pooling_gpu(pooling);
        q.gpu_single_thread();
        // Var hxi("heatmap_xi"), hyi("heatmap_yi");
        // heatmap.gpu_tile(x, y, hxi, hyi, kGpuTile, kGpuTile, kTail);
    }

private:
    Var x{"x"}, y{"y"}, c{"c"};
    Func test_dkl, ref_dkl, test_temporal, ref_temporal;
    SpatialPyramid test_pyr, ref_pyr;
    std::vector<MaskingLevel> differences;
    PoolingFuncs pooling;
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

// ---- cvvdp_levels_debug: stages 1-5, 1-6 or 1-7, for tests ------------------------

// The same inputs as cvvdp_frame, but outputs one stage's result per pyramid
// level so a test can check it against the official code. Built for the
// tests only; the program doesn't use it. CMake builds it twice, with the
// generator parameter `stage`:
//   cvvdp_pyramid_debug_*  stage=5, for tests/compare_pyramid.py, 10 channels:
//       0-3  test contrast: sustained A, RG, YV, transient A
//       4-7  reference contrast, the same channels
//       8    test log10 L_bkg
//       9    reference log10 L_bkg
//   cvvdp_csf_debug_*      stage=6, for tests/compare_csf.py, 8 channels:
//       0-3  S_test: sustained A, RG, YV, transient A
//       4-7  S_ref, the same channels
//   cvvdp_masking_debug_*  stage=7, for tests/compare_masking.py, 4 channels:
//       0-3  D: sustained A, RG, YV, transient A
// All have the same inputs and outputs, so they share one C++ signature
// (the earlier stages just don't use the later stages' inputs).
template<typename T>
class CvvdpLevelsDebug : public Halide::Generator<CvvdpLevelsDebug<T>> {
public:
    Halide::GeneratorParam<int> stage{"stage", 5};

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
    Halide::GeneratorInput<Buffer<float, 3>> csf_curves{"csf_curves"};
    Halide::GeneratorInput<bool> lum_adapt_reference{"lum_adapt_reference"};
    Halide::GeneratorInput<bool> csf_extrapolate{"csf_extrapolate"};
    Halide::GeneratorInput<float> mask_p{"mask_p"};
    Halide::GeneratorInput<Buffer<float, 1>> mask_q{"mask_q"};
    Halide::GeneratorInput<Buffer<float, 2>> xcm_pow{"xcm_pow"};
    Halide::GeneratorInput<float> d_max_pow{"d_max_pow"};

    Halide::GeneratorOutput<Buffer<float, 3>> test_ring_write_slot{"test_ring_write_slot"};
    Halide::GeneratorOutput<Buffer<float, 3>> ref_ring_write_slot{"ref_ring_write_slot"};
    // One output per level b (levels_0 ... levels_13 in the compiled
    // function), each (x, y, channel) at level b's size, with the channels
    // listed above. Levels from band_count on aren't used; pass any size
    // (e.g. 1x1) and they're filled with 0 (stage 5) or 1 (stage 6).
    Halide::GeneratorOutput<Buffer<float, 3>[cvvdp::kMaxBands]> levels{"levels"};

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

        if (stage == 5) {
            for (int b = 0; b < cvvdp::kMaxBands; b++) {
                // The clamps change nothing for the channels each branch is
                // used for; they stop Halide thinking contrast channels 4-9
                // are read (the same reason as min(ch, 2) in temporal_channels).
                levels[b](x, y, c) = select(c < 4, test_pyr.contrast[b](x, y, clamp(c, 0, 3)),
                                            c < 8, ref_pyr.contrast[b](x, y, clamp(c - 4, 0, 3)),
                                            c == 8, test_pyr.log_background[b](x, y),
                                            ref_pyr.log_background[b](x, y));
            }
        } else if (stage == 6) {
            const Sensitivities s = contrast_sensitivity(test_pyr, ref_pyr, csf_curves,
                                                         lum_adapt_reference, csf_extrapolate);
            for (int b = 0; b < cvvdp::kMaxBands; b++) {
                levels[b](x, y, c) = select(c < 4, s.test[b](x, y, clamp(c, 0, 3)),
                                            s.ref[b](x, y, clamp(c - 4, 0, 3)));
            }
        } else if (stage == 7) {
            const Sensitivities s = contrast_sensitivity(test_pyr, ref_pyr, csf_curves,
                                                         lum_adapt_reference, csf_extrapolate);
            masking = masked_differences(test_pyr, ref_pyr, s, band_count, lum_adapt_reference,
                                         mask_p, mask_q, xcm_pow, d_max_pow, 4);
            for (int b = 0; b < cvvdp::kMaxBands; b++) {
                levels[b](x, y, c) = masking[b].difference(x, y, c);
            }
        } else {
            std::abort();  // not a stage this pipeline can output
        }
    }

    void schedule() {
        // The pyramid and masking use the real pipeline's schedule, so the
        // tests also check it; the rest is kept simple.
        const int vector_size = this->template natural_vector_size<float>();
        for (Func f : {test_dkl, ref_dkl, test_temporal, ref_temporal}) {
            f.compute_root().parallel(f.args()[1]);
        }
        schedule_pyramid(test_pyr, vector_size);
        schedule_pyramid(ref_pyr, vector_size);
        schedule_masking(masking, vector_size);  // empty unless stage 7
        const int channels = (stage == 5) ? 10 : (stage == 6) ? 8 : 4;
        for (int b = 0; b < cvvdp::kMaxBands; b++) {
            levels[b].bound(c, 0, channels).parallel(y);
        }
    }

private:
    Var x{"x"}, y{"y"}, c{"c"};
    Func test_dkl, ref_dkl, test_temporal, ref_temporal;
    SpatialPyramid test_pyr, ref_pyr;
    std::vector<MaskingLevel> masking;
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
using CvvdpLevelsDebugU8 = CvvdpLevelsDebug<uint8_t>;
using CvvdpLevelsDebugU16 = CvvdpLevelsDebug<uint16_t>;

}  // namespace

HALIDE_REGISTER_GENERATOR(CvvdpPadU8, cvvdp_pad_u8)
HALIDE_REGISTER_GENERATOR(CvvdpPadU16, cvvdp_pad_u16)
HALIDE_REGISTER_GENERATOR(CvvdpFrameU8, cvvdp_frame_u8)
HALIDE_REGISTER_GENERATOR(CvvdpFrameU16, cvvdp_frame_u16)
HALIDE_REGISTER_GENERATOR(CvvdpImageU8, cvvdp_image_u8)
HALIDE_REGISTER_GENERATOR(CvvdpImageU16, cvvdp_image_u16)
HALIDE_REGISTER_GENERATOR(CvvdpTemporalDebugU8, cvvdp_temporal_debug_u8)
HALIDE_REGISTER_GENERATOR(CvvdpTemporalDebugU16, cvvdp_temporal_debug_u16)
HALIDE_REGISTER_GENERATOR(CvvdpLevelsDebugU8, cvvdp_levels_debug_u8)
HALIDE_REGISTER_GENERATOR(CvvdpLevelsDebugU16, cvvdp_levels_debug_u16)
