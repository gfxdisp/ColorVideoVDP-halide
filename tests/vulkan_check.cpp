// Developer tool for debugging the Vulkan pipelines: runs each piece on the
// CPU and on Vulkan and compares the results, to find which piece goes wrong.
//
//   A. The Y'CbCr colour pipeline into a plain (x, y, c) buffer.
//   B. The same, into one slot (a slice) of a ring buffer on the GPU, as main
//      does it: the slot must match A, and the other slots must be untouched.
//   C. The frame pipeline on rings filled on the CPU (copied to the GPU), as
//      main would see them: Q must match the CPU frame pipeline's.
//
// Usage: vulkan_check <8-bit Y'CbCr test video> <reference video> [display]
//        (display default standard_4k)

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "HalideBuffer.h"
#include "HalideRuntimeVulkan.h"
#include "bands.h"
#include "csf.h"
#include "cvvdp_colour_yuv_cpu_u8.h"
#include "cvvdp_colour_yuv_vulkan_u8.h"
#include "cvvdp_frame_cpu.h"
#include "cvvdp_frame_vulkan.h"
#include "cvvdp_params.h"
#include "parameters.h"
#include "display_model.h"
#include "masking.h"
#include "temporal.h"
#include "video_reader.h"
#include "ycbcr.h"
#include "vk_scalar_check.h"
#include "vk_scalar_check_vulkan.h"
#include "vk_band_sum_check.h"
#include "vk_frame_stages.h"
#include "vk_frame_stages_vulkan.h"
#include "vk_band_sum_check_vulkan.h"
#include "vk_level_sum_check.h"
#include "vk_level_sum_check_vulkan.h"

namespace {

// The largest |a - b| over two (x, y, c) buffers of the same size, on the
// host; NaN if either has a NaN.
float max_difference(const Halide::Runtime::Buffer<float, 3> &a,
                     const Halide::Runtime::Buffer<float, 3> &b) {
    float worst = 0.0f;
    bool nan = false;
    for (int c = 0; c < a.channels(); c++) {
        for (int y = 0; y < a.height(); y++) {
            for (int x = 0; x < a.width(); x++) {
                const float d = std::fabs(a(x, y, c) - b(x, y, c));
                nan = nan || std::isnan(d);
                worst = std::max(worst, d);
            }
        }
    }
    return nan ? std::numeric_limits<float>::quiet_NaN() : worst;
}

// The largest |value| of a buffer, for scale.
float max_magnitude(const Halide::Runtime::Buffer<float, 3> &a) {
    float worst = 0.0f;
    a.for_each_value([&](float v) { worst = std::max(worst, std::fabs(v)); });
    return worst;
}

int count_nans(const Halide::Runtime::Buffer<float, 3> &a) {
    int nans = 0;
    a.for_each_value([&](float v) { nans += std::isnan(v) ? 1 : 0; });
    return nans;
}

// One frame's colour inputs.
struct ColourArgs {
    bool csx, csy;
    cvvdp::YcbcrCoefficients k;
    cvvdp::DisplayParams dm;
    Halide::Runtime::Buffer<float, 2> rgb2dkl;
};

int colour(decltype(&cvvdp_colour_yuv_cpu_u8) pipeline, VideoFrame &frame, ColourArgs &a,
           Halide::Runtime::Buffer<float, 3> &out) {
    return pipeline(frame.y, frame.u, frame.v, a.csx, a.csy, a.k.y_div, a.k.y_sub, a.k.c_div,
                    a.k.c_sub, a.k.cr_r, a.k.cb_g, a.k.cr_g, a.k.cb_b,
                    static_cast<int>(cvvdp::ResizeMode::None), static_cast<int>(a.dm.eotf),
                    a.dm.y_peak, a.dm.y_black, a.dm.y_refl, a.dm.gamma, a.dm.exposure, a.rgb2dkl,
                    out);
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: vulkan_check <8-bit Y'CbCr test video> <reference> [display]\n");
        return 2;
    }
    const std::string display_name = argc > 3 ? argv[3] : "standard_4k";
    std::optional<cvvdp::DisplayParams> display = cvvdp::display_params(display_name);
    std::optional<VideoReader> reader = VideoReader::open(argv[1]);
    std::optional<VideoReader> ref_reader = VideoReader::open(argv[2]);
    if (!display || !reader || !ref_reader || reader->is_rgb() || reader->bit_depth() != 8) {
        std::fprintf(stderr, "error: need an 8-bit Y'CbCr video and a known display\n");
        return 2;
    }
    const halide_device_interface_t *vulkan = halide_vulkan_device_interface();
    const int width = reader->width();
    const int height = reader->height();
    const double fps = reader->frames_per_second();
    const int fl = cvvdp::temporal_filter_length(fps);
    std::printf("%dx%d, %g fps, temporal filter %d frames\n", width, height, fps, fl);

    // The first fl frames.
    std::vector<VideoFrame> frames(fl);
    std::vector<VideoFrame> ref_frames(fl);
    for (int i = 0; i < fl; i++) {
        if (reader->next_frame(frames[i]) != FrameSource::Status::Frame ||
            ref_reader->next_frame(ref_frames[i]) != FrameSource::Status::Frame) {
            std::fprintf(stderr, "error: the video has fewer than %d frames\n", fl);
            return 2;
        }
    }
    // (Limited-range BT.709 or BT.2020 only: this checks the Vulkan pipelines,
    // not the reading of other ranges and matrices.)
    ColourArgs args{reader->chroma_subsampling() != ChromaSubsampling::Yuv444,
                    reader->chroma_subsampling() == ChromaSubsampling::Yuv420,
                    cvvdp::ycbcr_coefficients(8, CVVDP_RANGE_LIMITED,
                                              reader->color_matrix() == ColorMatrix::Bt2020
                                                  ? CVVDP_BT2020
                                                  : CVVDP_BT709),
                    *display,
                    cvvdp::rgb2dkl_buffer(*display)};

    // ---- A: colour into a plain buffer. ----
    Halide::Runtime::Buffer<float, 3> cpu_dkl(width, height, 3);
    Halide::Runtime::Buffer<float, 3> vk_dkl(width, height, 3);
    int err = colour(cvvdp_colour_yuv_cpu_u8, frames[0], args, cpu_dkl);
    int vk_err = colour(cvvdp_colour_yuv_vulkan_u8, frames[0], args, vk_dkl);
    if (err != 0 || vk_err != 0 || vk_dkl.copy_to_host() != 0) {
        std::fprintf(stderr, "A: pipeline error (cpu %d, vulkan %d)\n", err, vk_err);
        return 1;
    }
    std::printf("A. colour, plain buffer:   max |vulkan - cpu| = %g  (values up to %g)\n",
                max_difference(vk_dkl, cpu_dkl), max_magnitude(cpu_dkl));

    // ---- B: colour into a slot (slice) of a GPU ring. ----
    const int slot = std::min(3, fl - 1);
    Halide::Runtime::Buffer<float, 4> ring(width, height, 3, fl);
    ring.fill(std::numeric_limits<float>::quiet_NaN());
    ring.set_host_dirty();
    if (ring.copy_to_device(vulkan) != 0) {
        std::fprintf(stderr, "B: couldn't copy the ring to the GPU\n");
        return 1;
    }
    {
        Halide::Runtime::Buffer<float, 3> ring_slot = ring.sliced(3, slot);
        vk_err = colour(cvvdp_colour_yuv_vulkan_u8, frames[0], args, ring_slot);
        if (vk_err != 0) {
            std::fprintf(stderr, "B: pipeline error (%d)\n", vk_err);
            return 1;
        }
        // As main does (keep_on_gpu): the slot's data stays on the GPU; the
        // ring as a whole is copied back below.
        ring_slot.set_device_dirty(false);
    }
    ring.set_device_dirty(true);
    if (ring.copy_to_host() != 0) {
        std::fprintf(stderr, "B: couldn't copy the ring back\n");
        return 1;
    }
    for (int s = 0; s < fl; s++) {
        Halide::Runtime::Buffer<float, 3> view = ring.sliced(3, s);
        const int nans = count_nans(view);
        if (s == slot) {
            std::printf("B. colour, ring slot %d:     max |vulkan - cpu| = %g, NaNs left %d\n", s,
                        max_difference(view, cpu_dkl), nans);
        } else if (nans != width * height * 3) {
            std::printf("B. ring slot %d (not the write slot) was written: %d of %d values\n", s,
                        width * height * 3 - nans, width * height * 3);
        }
    }

    // ---- C: the frame pipeline on CPU-filled rings. ----
    cvvdp::VersionParams version;
    std::string parameters_error;
    if (!cvvdp::load_parameters("0.6.0", nullptr, version, parameters_error)) {
        std::fprintf(stderr, "C: %s\n", parameters_error.c_str());
        return 1;
    }
    const std::vector<double> bands =
        cvvdp::band_frequencies(width, height, display->ppd, version.bands_below_min_freq,
                                version.old_band_peaks);
    Halide::Runtime::Buffer<float, 3> csf_curves =
        cvvdp::csf_curves(bands, version.sensitivity_correction);
    cvvdp::MaskingParams masking = cvvdp::masking_params(version);
    Halide::Runtime::Buffer<float, 1> baseband_weight(4);
    for (int c = 0; c < 4; c++) {
        baseband_weight(c) = version.baseband_weight[c];
    }
    Halide::Runtime::Buffer<float, 2> temporal_filters =
        cvvdp::temporal_filters(fps, version.sigma_tf, version.beta_tf);
    // Test and reference: their frames 0..fl-1, in slots 0..fl-1.
    Halide::Runtime::Buffer<float, 4> test_ring(width, height, 3, fl);
    Halide::Runtime::Buffer<float, 4> ref_ring(width, height, 3, fl);
    for (int s = 0; s < fl; s++) {
        Halide::Runtime::Buffer<float, 3> t = test_ring.sliced(3, s);
        Halide::Runtime::Buffer<float, 3> r = ref_ring.sliced(3, s);
        if (colour(cvvdp_colour_yuv_cpu_u8, frames[s], args, t) != 0 ||
            colour(cvvdp_colour_yuv_cpu_u8, ref_frames[s], args, r) != 0) {
            std::fprintf(stderr, "C: CPU colour error\n");
            return 1;
        }
    }
    const int write_index = fl - 1;
    const int band_count = static_cast<int>(bands.size());
    float q[2] = {0.0f, 0.0f};
    std::vector<Halide::Runtime::Buffer<float, 2>> band_qs;  // per run: (channel, band)
    for (int run = 0; run < 2; run++) {
        const bool on_vulkan = run == 1;
        decltype(&cvvdp_frame_cpu) frame = on_vulkan ? cvvdp_frame_vulkan : cvvdp_frame_cpu;
        if (on_vulkan) {
            test_ring.set_host_dirty();
            ref_ring.set_host_dirty();
            if (test_ring.copy_to_device(vulkan) != 0 || ref_ring.copy_to_device(vulkan) != 0) {
                std::fprintf(stderr, "C: couldn't copy the rings to the GPU\n");
                return 1;
            }
        }
        Halide::Runtime::Buffer<float, 0> q_buffer = Halide::Runtime::Buffer<float, 0>::make_scalar();
        Halide::Runtime::Buffer<float, 2> band_q(4, cvvdp::kMaxBands);
        err = frame(test_ring, ref_ring, write_index, temporal_filters, band_count, csf_curves,
                    version.lum_adapt_reference, version.csf_extrapolate, masking.mask_p,
                    masking.mask_q, masking.xcm_pow, masking.d_max_pow, masking.mask_c_pow,
                    version.ch_trans_w, version.ch_chrom_w, version.beta, version.beta_sch,
                    version.beta_tch, baseband_weight, q_buffer, band_q);
        if (err != 0 || q_buffer.copy_to_host() != 0) {
            std::fprintf(stderr, "C: frame pipeline error (%d) on %s\n", err,
                         on_vulkan ? "vulkan" : "cpu");
            return 1;
        }
        q[run] = q_buffer();
        band_q.copy_to_host();
        band_qs.push_back(band_q);
    }
    std::printf("C. frame pipeline, CPU-filled rings: Q cpu %g, vulkan %g\n", q[0], q[1]);
    // Each band's Q per channel (0-2 sustained A, RG, YV; 3 transient A),
    // CPU / Vulkan: which bands and channels go wrong.
    std::printf("   band Q per channel, cpu / vulkan (band %d is the baseband):\n", band_count - 1);
    for (int b = 0; b < band_count; b++) {
        std::printf("   band %d:", b);
        for (int c = 0; c < 4; c++) {
            std::printf("  ch%d %9.4g / %-9.4g", c, band_qs[0](c, b), band_qs[1](c, b));
        }
        std::printf("\n");
    }

    // ---- D: the GPU reductions alone, on a known input. ----
    Halide::Runtime::Buffer<float, 3> values(width, height, 4);
    values.for_each_element([&](int x, int y, int c) {
        values(x, y, c) = 0.001f * static_cast<float>((x + 3 * y) % 1000) + static_cast<float>(c);
    });
    for (int run = 0; run < 2; run++) {
        const bool on_vulkan = run == 1;
        if (on_vulkan) {
            values.set_host_dirty();
        }
        Halide::Runtime::Buffer<float, 1> band_sums(4);
        Halide::Runtime::Buffer<float, 0> level_sum =
            Halide::Runtime::Buffer<float, 0>::make_scalar();
        const int e1 = (on_vulkan ? vk_band_sum_check_vulkan : vk_band_sum_check)(values, band_sums);
        const int e2 =
            (on_vulkan ? vk_level_sum_check_vulkan : vk_level_sum_check)(values, level_sum);
        band_sums.copy_to_host();
        level_sum.copy_to_host();
        std::printf("D. %-6s band sums (rows, lanes): %.6g %.6g %.6g %.6g;  level sum (rows): "
                    "%.6g  (errors %d %d)\n", on_vulkan ? "vulkan" : "cpu", band_sums(0),
                    band_sums(1), band_sums(2), band_sums(3), level_sum(), e1, e2);
    }

    // ---- E: the frame pipeline's stages 4-7 at level 0 (the test video's),
    //         on the rings of C. ----
    const char *stage_names[4] = {"4 temporal", "5 contrast", "6 sensitivity", "7 difference D"};
    std::vector<std::vector<Halide::Runtime::Buffer<float, 3>>> stages;  // per run, per stage
    for (int run = 0; run < 2; run++) {
        const bool on_vulkan = run == 1;
        std::vector<Halide::Runtime::Buffer<float, 3>> out;
        for (int i = 0; i < 4; i++) {
            out.emplace_back(width, height, 4);
        }
        test_ring.set_host_dirty();
        ref_ring.set_host_dirty();
        const int e = (on_vulkan ? vk_frame_stages_vulkan : vk_frame_stages)(
            test_ring, ref_ring, write_index, temporal_filters, band_count, csf_curves,
            version.lum_adapt_reference, version.csf_extrapolate, masking.mask_p, masking.mask_q,
            masking.xcm_pow, masking.d_max_pow, masking.mask_c_pow, out[0], out[1], out[2], out[3]);
        if (e != 0) {
            std::fprintf(stderr, "E: stages pipeline error (%d) on %s\n", e,
                         on_vulkan ? "vulkan" : "cpu");
            return 1;
        }
        for (Halide::Runtime::Buffer<float, 3> &b : out) {
            b.copy_to_host();
        }
        stages.push_back(out);
    }
    for (int i = 0; i < 4; i++) {
        std::printf("E. stage %-15s max |vulkan - cpu| = %-10g cpu values up to %-10g vulkan up "
                    "to %g\n", stage_names[i], max_difference(stages[1][i], stages[0][i]),
                    max_magnitude(stages[0][i]), max_magnitude(stages[1][i]));
    }

    // ---- F: scalar arguments of each type, as a kernel sees them. ----
    for (const bool a : {false, true}) {
        for (int run = 0; run < 2; run++) {
            const bool on_vulkan = run == 1;
            Halide::Runtime::Buffer<float, 1> got(5);
            const int e = (on_vulkan ? vk_scalar_check_vulkan : vk_scalar_check)(
                7, a, !a, 0.25f, -3.5f, got);
            got.copy_to_host();
            std::printf("F. %-6s sent i=7 a=%d b=%d f=0.25 g=-3.5;  got a=%g b=%g i=%g f=%g g=%g"
                        "  (error %d)\n", on_vulkan ? "vulkan" : "cpu", a ? 1 : 0, a ? 0 : 1, got(0),
                        got(1), got(2), got(3), got(4), e);
        }
    }
    return 0;
}
