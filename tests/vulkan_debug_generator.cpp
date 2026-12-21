// Test-only pipelines for debugging the Vulkan pipelines (tests/vulkan_check):
// the metric pipeline's GPU reductions on their own, with the same schedules,
// so they can be compared with the CPU in seconds instead of rebuilding a
// whole frame pipeline. A separate generator file, so changing it doesn't
// rebuild the real pipelines.
//
//   vk_band_sum_check   sum(c) over all pixels of in(x, y, c), as
//                       schedule_pooling_gpu splits a band's sum (rows, then
//                       lanes, then a single thread).
//   vk_frame_stages     the frame pipeline's stages 4-7 at level 0 (see there).
//   vk_level_sum_check  the sum over all pixels of in(x, y, 0), as
//                       schedule_level_sum_gpu splits a level's sum (rows,
//                       then a single thread).

#include "Halide.h"

#include "halide_schedule.h"

namespace {

using namespace Halide;
using namespace cvvdp::schedule;

class VkBandSumCheck : public Generator<VkBandSumCheck> {
public:
    Input<Buffer<float, 3>> in{"in"};
    Output<Buffer<float, 1>> out{"out"};

    void generate() {
        pixels = RDom(0, in.dim(0).extent(), 0, in.dim(1).extent(), "pixels");
        sum(c) = 0.0f;
        sum(c) += in(pixels.x, pixels.y, c);
        out(c) = sum(c);
    }

    void schedule() {
        out.bound(c, 0, 4);
        if (get_target().has_gpu_feature()) {
            // As schedule_pooling_gpu.
            Var row("row"), lane("lane"), row_thread("row_thread"), lane_thread("lane_thread");
            RVar x_group("x_group"), x_lane("x_lane");
            Func rows = sum.update().rfactor(pixels.y, row);
            Func lanes =
                rows.update().split(pixels.x, x_group, x_lane, kGpuLanes).rfactor(x_lane, lane);
            sum.compute_root().gpu_single_thread();
            sum.update().gpu_single_thread();
            rows.compute_root().gpu_tile(row, row_thread, kGpuThreads1d, kTail);
            rows.update().gpu_tile(row, row_thread, kGpuThreads1d, kTail);
            lanes.compute_root().gpu_tile(lane, row, lane_thread, row_thread, kGpuLanes, 8, kTail);
            lanes.update().gpu_tile(lane, row, lane_thread, row_thread, kGpuLanes, 8, kTail);
            out.gpu_single_thread();
        } else {
            sum.compute_root();
        }
    }

private:
    Var c{"c"};
    Func sum{"sum"};
    RDom pixels;
};

class VkLevelSumCheck : public Generator<VkLevelSumCheck> {
public:
    Input<Buffer<float, 3>> in{"in"};
    Output<float> out{"out"};

    void generate() {
        pixels = RDom(0, in.dim(0).extent(), 0, in.dim(1).extent(), "pixels");
        sum() = 0.0f;
        sum() += in(pixels.x, pixels.y, 0);
        out() = sum();
    }

    void schedule() {
        if (get_target().has_gpu_feature()) {
            // As schedule_level_sum_gpu.
            Var row("row"), row_thread("row_thread");
            Func rows = sum.update().rfactor(pixels.y, row);
            rows.compute_root().gpu_tile(row, row_thread, kGpuThreads1d, kTail);
            rows.update().gpu_tile(row, row_thread, kGpuThreads1d, kTail);
            sum.compute_root().gpu_single_thread();
            sum.update().gpu_single_thread();
            out.gpu_single_thread();
        } else {
            sum.compute_root();
        }
    }

private:
    Func sum{"sum"};
    RDom pixels;
};

}  // namespace

HALIDE_REGISTER_GENERATOR(VkBandSumCheck, vk_band_sum_check)
HALIDE_REGISTER_GENERATOR(VkLevelSumCheck, vk_level_sum_check)

// ---- vk_frame_stages: the frame pipeline's stages 4-7 at level 0 ------------
//
// The real stage code (cvvdp_metric_generator.cpp, included below, unchanged,
// so the real pipelines don't rebuild), with the frame pipeline's schedule,
// but outputting the test video's level-0 intermediate results instead of Q:
//   temporal     stage 4, the 4 temporal channels
//   contrast     stage 5, the band's contrast
//   sensitivity  stage 6, S_test
//   difference   stage 7, the masked difference D
// Only level 0 (and the levels it reads) is computed, so it builds quickly.

#include "cvvdp_metric_generator.cpp"  // (found via src/generators)

namespace {

class VkFrameStages : public Generator<VkFrameStages> {
public:
    // As cvvdp_frame, minus stage 9's inputs.
    Input<Buffer<float, 4>> test_ring{"test_ring"};
    Input<Buffer<float, 4>> ref_ring{"ref_ring"};
    Input<int> write_ring_index{"write_ring_index"};
    Input<Buffer<float, 2>> temporal_filters{"temporal_filters"};
    Input<int> band_count{"band_count", 1, 1, cvvdp::kMaxBands};
    Input<Buffer<float, 3>> csf_curves{"csf_curves"};
    Input<bool> lum_adapt_reference{"lum_adapt_reference"};
    Input<bool> csf_extrapolate{"csf_extrapolate"};
    Input<float> mask_p{"mask_p"};
    Input<Buffer<float, 1>> mask_q{"mask_q"};
    Input<Buffer<float, 2>> xcm_pow{"xcm_pow"};
    Input<float> d_max_pow{"d_max_pow"};
    Input<float> mask_c_pow{"mask_c_pow"};

    // Each (x, y, ch), the frame's size, 4 channels.
    Output<Buffer<float, 3>> temporal{"temporal"};
    Output<Buffer<float, 3>> contrast{"contrast"};
    Output<Buffer<float, 3>> sensitivity_out{"sensitivity_out"};
    Output<Buffer<float, 3>> difference{"difference"};

    void generate() {
        Expr width = test_ring.dim(0).extent();
        Expr height = test_ring.dim(1).extent();
        test_temporal = temporal_channels(test_ring, write_ring_index, temporal_filters, "test");
        ref_temporal = temporal_channels(ref_ring, write_ring_index, temporal_filters, "ref");
        test_pyr = spatial_decomposition(test_temporal, width, height, band_count, "test");
        ref_pyr = spatial_decomposition(ref_temporal, width, height, band_count, "ref");
        const Sensitivities s = contrast_sensitivity(test_pyr, ref_pyr, csf_curves,
                                                     lum_adapt_reference, csf_extrapolate);
        differences = masked_differences(test_pyr, ref_pyr, s, band_count, lum_adapt_reference,
                                         mask_p, mask_q, xcm_pow, d_max_pow, mask_c_pow, 4);
        temporal(x, y, c) = test_temporal(x, y, c);
        contrast(x, y, c) = test_pyr.contrast[0](x, y, c);
        sensitivity_out(x, y, c) = s.test[0](x, y, c);
        difference(x, y, c) = differences[0].difference(x, y, c);
    }

    void schedule() {
        const bool gpu = get_target().has_gpu_feature();
        for (Func f : {test_temporal, ref_temporal}) {
            if (gpu) {
                gpu_store(f);
                Var txi(f.name() + "_update_xi"), tyi(f.name() + "_update_yi");
                f.update().reorder(f.args()[2], f.args()[0], f.args()[1]).gpu_tile(
                    f.args()[0], f.args()[1], txi, tyi, kGpuTile, kGpuTile, kTail);
            } else {
                f.compute_root();
            }
        }
        if (gpu) {
            schedule_pyramid_gpu(test_pyr);
            schedule_pyramid_gpu(ref_pyr);
            schedule_masking_gpu(differences);
        } else {
            const int vector_size = natural_vector_size<float>();
            schedule_pyramid(test_pyr, vector_size);
            schedule_pyramid(ref_pyr, vector_size);
            schedule_masking(differences, vector_size);
        }
        for (Func out : {Func(temporal), Func(contrast), Func(sensitivity_out), Func(difference)}) {
            out.bound(c, 0, 4);
            if (gpu) {
                Var xi(out.name() + "_xi"), yi(out.name() + "_yi");
                out.reorder(c, x, y).gpu_tile(x, y, xi, yi, kGpuTile, kGpuTile, kTail);
            }
        }
    }

private:
    Var x{"x"}, y{"y"}, c{"c"};
    Func test_temporal, ref_temporal;
    SpatialPyramid test_pyr, ref_pyr;
    std::vector<MaskingLevel> differences;
};

}  // namespace

HALIDE_REGISTER_GENERATOR(VkFrameStages, vk_frame_stages)

// ---- vk_scalar_check: scalar inputs, as a GPU kernel sees them ---------------
// out = [a, b, i, f, g] as floats (bools 0/1): checks scalar arguments of each
// type reach Vulkan kernels intact. Its two bools reproduce the Halide 21
// Vulkan bug (issue #9471, fixed in Halide 22 by PR #9547): hoisted bool
// kernel arguments went into the scalar-argument block as SPIR-V bools,
// which have no legal layout there, so b arrived with a's value. The order mixes types as the frame
// pipeline's inputs do (an int, then bools, then floats).
namespace {

class VkScalarCheck : public Generator<VkScalarCheck> {
public:
    Input<int> i{"i"};
    Input<bool> a{"a"};
    Input<bool> b{"b"};
    Input<float> f{"f"};
    Input<float> g{"g"};
    Output<Buffer<float, 1>> out{"out"};

    void generate() {
        out(k) = mux(k, {cast<float>(a), cast<float>(b), cast<float>(i), f, g});
    }

    void schedule() {
        out.bound(k, 0, 5);
        if (get_target().has_gpu_feature()) {
            Var ki("ki");
            out.gpu_tile(k, ki, 8, TailStrategy::GuardWithIf);
        }
    }

private:
    Var k{"k"};
};

}  // namespace

HALIDE_REGISTER_GENERATOR(VkScalarCheck, vk_scalar_check)
