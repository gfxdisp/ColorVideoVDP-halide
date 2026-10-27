// The ColorVideoVDP Halide pipelines.
//
// Three generators, sharing the stage functions below:
//   cvvdp_pad_*    Padding frames: colour-transform one test and one reference
//                  frame into their ring buffer slots, nothing else.
//   cvvdp_frame_*  Real video frames: the same, then the rest of the metric
//                  using the ring buffers; outputs Q and the heatmap.
//   cvvdp_image_*  Images: no ring buffers or temporal channels.
// Each is built for 8-bit (_u8) and 16-bit (_u16) input samples, because the
// type of a Halide input is fixed when the pipeline is compiled.
//
// How generator inputs and outputs work:
//   - Every Input/Output member becomes a parameter of the compiled function,
//     in declaration order: e.g. cvvdp_pad_u8(test_y, ..., test_slot, ref_slot).
//   - Input<Buffer<T, D>> is an array the caller passes in; Input<T> is a
//     single value.
//   - Output buffers are allocated by the caller and filled by the pipeline.
//     That lets main pass a crop of a ring buffer (one slot) as an output,
//     so the new frame is written straight into the ring with no copy.
//   - Every output is computed on every call; a pipeline can't stop early.
//     That's why padding frames use a separate pipeline (cvvdp_pad).
//
// Stage names and numbers match the design diagram.

#include "Halide.h"

#include <limits>

#include "display_model.h"  // cvvdp::Eotf: the values of the eotf input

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
// y_plane, u_plane, v_plane: the planes, 2D (x, y). U and V are smaller than
// Y when chroma_shift_x / chroma_shift_y are 1 (4:2:0: both 1; 4:2:2: x only).
template<typename Plane>
Func yuv_to_rgb(const Plane &y_plane, const Plane &u_plane, const Plane &v_plane,
                Expr bit_depth, Expr chroma_shift_x, Expr chroma_shift_y, Expr bt2020,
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
    chroma_x(x, y, ch) = select(chroma_shift_x == 1,
                                0.75f * chroma(near_x, y, ch) + 0.25f * chroma(far_x, y, ch),
                                chroma(x, y, ch));
    Expr near_y = y / 2;
    Expr far_y = select(y % 2 == 1, near_y + 1, near_y - 1);
    Func chroma_full(name + "_chroma_full");
    chroma_full(x, y, ch) = select(chroma_shift_y == 1,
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
    Var x = slot.args()[0], y = slot.args()[1], c = slot.args()[2], s = slot.args()[3];
    slot.bound(c, 0, 3).reorder(c, x, y, s).unroll(c).parallel(y);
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
    Halide::GeneratorInput<int> chroma_shift_x{"chroma_shift_x"};  // 1 if U/V are half width
    Halide::GeneratorInput<int> chroma_shift_y{"chroma_shift_y"};  // 1 if U/V are half height
    Halide::GeneratorInput<bool> bt2020{"bt2020"};                 // else BT.709
    // The display model.
    Halide::GeneratorInput<int> eotf{"eotf"};
    Halide::GeneratorInput<float> y_peak{"y_peak"};
    Halide::GeneratorInput<float> y_black{"y_black"};
    Halide::GeneratorInput<float> y_refl{"y_refl"};
    Halide::GeneratorInput<float> gamma{"gamma"};
    Halide::GeneratorInput<Buffer<float, 2>> rgb2dkl{"rgb2dkl"};

    // The ring buffer slots to write: crops of the ring buffers to one slot,
    // (x, y, channel, slot) with 3 channels (A, RG, YV).
    Halide::GeneratorOutput<Buffer<float, 4>> test_slot{"test_slot"};
    Halide::GeneratorOutput<Buffer<float, 4>> ref_slot{"ref_slot"};

    void generate() {
        const DisplayExprs dm{eotf, y_peak, y_black, y_refl, gamma};
        // Stages 1-3 for each frame.
        Func test_rgb = yuv_to_rgb(test_y, test_u, test_v, bit_depth, chroma_shift_x,
                                   chroma_shift_y, bt2020, "test");
        Func ref_rgb = yuv_to_rgb(ref_y, ref_u, ref_v, bit_depth, chroma_shift_x,
                                  chroma_shift_y, bt2020, "ref");
        test_dkl = rgb_to_dkl(display_model(test_rgb, dm, "test"), rgb2dkl, "test");
        ref_dkl = rgb_to_dkl(display_model(ref_rgb, dm, "ref"), rgb2dkl, "ref");

        // Write them into the slots. The slot coordinate is ignored: the
        // output buffer is only one slot wide.
        test_slot(x, y, c, s) = test_dkl(x, y, c);
        ref_slot(x, y, c, s) = ref_dkl(x, y, c);
    }

    void schedule() {
        schedule_slot(test_slot, eotf);
        schedule_slot(ref_slot, eotf);
    }

private:
    Var x{"x"}, y{"y"}, c{"c"}, s{"s"};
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
    Halide::GeneratorInput<int> chroma_shift_x{"chroma_shift_x"};
    Halide::GeneratorInput<int> chroma_shift_y{"chroma_shift_y"};
    Halide::GeneratorInput<bool> bt2020{"bt2020"};
    Halide::GeneratorInput<int> eotf{"eotf"};
    Halide::GeneratorInput<float> y_peak{"y_peak"};
    Halide::GeneratorInput<float> y_black{"y_black"};
    Halide::GeneratorInput<float> y_refl{"y_refl"};
    Halide::GeneratorInput<float> gamma{"gamma"};
    Halide::GeneratorInput<Buffer<float, 2>> rgb2dkl{"rgb2dkl"};

    // The whole ring buffers (x, y, channel, slot), read-only. The pipeline
    // only reads the fl-1 slots other than write_slot; the newest frame comes
    // from this call's own stages 1-3, never from memory.
    Halide::GeneratorInput<Buffer<float, 4>> test_ring{"test_ring"};
    Halide::GeneratorInput<Buffer<float, 4>> ref_ring{"ref_ring"};
    Halide::GeneratorInput<int> write_slot{"write_slot"};  // the slot this frame goes in

    Halide::GeneratorOutput<Buffer<float, 4>> test_slot{"test_slot"};  // = ring.cropped(3, write_slot, 1)
    Halide::GeneratorOutput<Buffer<float, 4>> ref_slot{"ref_slot"};
    Halide::GeneratorOutput<float> q{"q"};  // this frame's quality value
    Halide::GeneratorOutput<Buffer<float, 2>> heatmap{"heatmap"};  // per-pixel difference (x, y)

    void generate() {
        const DisplayExprs dm{eotf, y_peak, y_black, y_refl, gamma};

        // ---- 1. Input -> display-encoded R'G'B' (0..1) ----
        Func test_rgb = yuv_to_rgb(test_y, test_u, test_v, bit_depth, chroma_shift_x,
                                   chroma_shift_y, bt2020, "test");
        Func ref_rgb = yuv_to_rgb(ref_y, ref_u, ref_v, bit_depth, chroma_shift_x,
                                  chroma_shift_y, bt2020, "ref");

        // ---- 2. Display model (Eq. 1) -> linear RGB, cd/m^2 ----
        Func test_linear = display_model(test_rgb, dm, "test");
        Func ref_linear = display_model(ref_rgb, dm, "ref");

        // ---- 3. RGB -> LMS -> A, RG, YV ----
        test_dkl = rgb_to_dkl(test_linear, rgb2dkl, "test");
        ref_dkl = rgb_to_dkl(ref_linear, rgb2dkl, "ref");

        // Write the new frame into its ring slot.
        test_slot(x, y, c, s) = test_dkl(x, y, c);
        ref_slot(x, y, c, s) = ref_dkl(x, y, c);

        // ==== A padding frame stops here (that is all cvvdp_pad does). ====

        // ---- 4. Temporal filtering -> 4 channels ----
        // The last fl frames, oldest first: ring slots (write_slot + 1 + k)
        // mod fl for k = 0..fl-2, then the new frame (test_dkl / ref_dkl).
        // fl is the ring's slot count, test_ring.dim(3).extent().
        // Four fl-tap filters over those frames (built from sigma_tf/beta_tf
        // as in the official get_temporal_filters):
        //   sustained A  <- filter 0 on A
        //   sustained RG <- filter 1 on RG
        //   sustained YV <- filter 2 on YV
        //   transient A  <- filter 3 on A
        // giving 4 channels each for test and reference.

        // ---- 5. Spatial decomposition (weber_g1 contrast) ----
        // Laplacian pyramid of each channel -> frequency bands, plus a
        // Gaussian pyramid of the sustained A channel -> local background
        // luminance L_bkg per band (local_adapt "gpyr"). Band contrast =
        // band / L_bkg. The last band is the baseband.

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

        // Placeholders until stages 4-10 exist.
        q() = 0.0f;
        heatmap(x, y) = 0.0f;
    }

    void schedule() {
        schedule_slot(test_slot, eotf);
        schedule_slot(ref_slot, eotf);
    }

private:
    Var x{"x"}, y{"y"}, c{"c"}, s{"s"};
    Func test_dkl, ref_dkl;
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

}  // namespace

HALIDE_REGISTER_GENERATOR(CvvdpPadU8, cvvdp_pad_u8)
HALIDE_REGISTER_GENERATOR(CvvdpPadU16, cvvdp_pad_u16)
HALIDE_REGISTER_GENERATOR(CvvdpFrameU8, cvvdp_frame_u8)
HALIDE_REGISTER_GENERATOR(CvvdpFrameU16, cvvdp_frame_u16)
HALIDE_REGISTER_GENERATOR(CvvdpImageU8, cvvdp_image_u8)
HALIDE_REGISTER_GENERATOR(CvvdpImageU16, cvvdp_image_u16)
