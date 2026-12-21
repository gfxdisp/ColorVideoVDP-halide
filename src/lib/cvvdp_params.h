// ColorVideoVDP model parameters.
//
// The parameters are read when a session opens from pycvvdp's
// cvvdp_parameters.json (0.6.0) or cvvdp_parameters-0_5_8.json (0.5.8),
// copied from data/ next to the library, into a VersionParams
// (parameters.h). Only pu_dilate is fixed here (kPuDilate): it sets the size
// of a blur in the Halide pipelines. Settings that choose a method rather
// than a value only have the method both versions use implemented, so a
// file asking for another one is refused:
//   masking_model "mult-mutual", local_adapt "gpyr", contrast "weber_g1",
//   csf "weber_fixed_size", xchannel_masking "on", dclamp_type "soft",
//   spatial_padding "symmetric", filter_len -1 (length computed from fps).

#pragma once

#include <string>

namespace cvvdp {

// How the frames before the first one are filled in for the temporal filters.
enum class TempPadding {
    Replicate,  // repeat frame 0 ("replicate" in the JSON)
    Symmetric,  // mirror the start: frame -k is frame k
};

// The heatmap's look (the official --heatmap types), passed to the heatmap
// pipelines as the heatmap_type input.
enum class HeatmapType {
    Raw = 0,             // the JOD loss / 10 as grey, times raw_scale
    Threshold = 1,       // blue -> cyan -> green -> yellow -> red, 0 to 1 JOD
    SupraThreshold = 2,  // cyan -> white -> yellow, 0 to 3 JOD
};

// --full-screen-resize: how video frames are scaled to the display's
// resolution (the official's torch.nn.functional.interpolate modes), passed to
// the video pipelines as the resize_mode input. None: no scaling.
enum class ResizeMode {
    None = 0,
    Nearest = 1,
    Bilinear = 2,
    Bicubic = 3,
    Area = 4,
};

// A version's parameters, from its cvvdp_parameters.json. Field names match
// the file's keys. In float32, as pycvvdp keeps them (torch tensors).
struct VersionParams {
    std::string version;  // the file's "version", e.g. "0.6.0"
    std::string file;     // the file they were read from
    float mask_p;
    float mask_c;         // the masker is multiplied by 10^mask_c
    float sensitivity_correction;
    float jod_a;
    float jod_exp;
    float mask_q[4];
    float ch_chrom_w;     // weight of the RG and YV channels
    float ch_trans_w;     // weight of the transient channel
    float xcm_weights[16];
    float baseband_weight[4];
    float d_max;
    float image_int;
    float beta;      // pooling exponent over a band's pixels
    float beta_t;    // over frames
    float beta_tch;  // over channels
    float beta_sch;  // over spatial bands
    // The temporal filters, per channel (A sus, RG sus, YV sus, A trans).
    float sigma_tf[4];
    float beta_tf[4];
    // true: test and reference use the reference's luminance adaptation
    // (0.5.8); false: each uses its own (0.6.0).
    bool lum_adapt_reference;
    TempPadding temp_padding;
    // The spatial bands' peak frequencies (the official's old_band_peaks):
    // true: the original paper's formula (0.5.8); false: 0.6.0's table of
    // measured peaks. See band_frequencies() in bands.h.
    bool old_band_peaks;
    // How many spatial bands at or below kMinFrequency to keep (the last of
    // them is the baseband): 2 with old_band_peaks (0.5.8, as pycvvdp's main
    // and, since 176359b, dev_0_6_0), else 0 (0.6.0). Not in the files: set
    // from old_band_peaks when they're read. See band_frequencies() in bands.h.
    int bands_below_min_freq = 0;
    // Above the CSF table's highest luminance (10000 cd/m^2): true: continue
    // the last segment (0.6.0's interp1d_equally_spaced); false: hold the
    // top value (0.5.7's interp1q). Kept (unused) at true: pycvvdp's
    // dev_0_6_0 extrapolates for both versions.
    bool csf_extrapolate = true;
};

// pu_dilate: the phase-uncertainty blur's sigma, in pixels, which sets the
// blur kernel's size (4 * pu_dilate + 1 taps) in the pipelines. A parameter
// file with another value is refused.
constexpr int kPuDilate = 3;
// The most spatial frequency bands a pipeline supports. The generators build
// this many pyramid levels; main passes the number actually used (see
// band_frequencies() in bands.h), which is never more than this.
constexpr int kMaxBands = 14;
// The spatial bands stop around this frequency, in cycles/degree (the
// official lpyr_dec.min_freq); see band_frequencies() in bands.h.
constexpr double kMinFrequency = 0.2;

}  // namespace cvvdp
