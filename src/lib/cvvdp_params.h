// ColorVideoVDP model parameters.
//
// Parameters that differ between the supported versions (0.5.6 and 0.6.0)
// live in data/cvvdp_versions.json. CMake turns that file into
// cvvdp_versions.h, which defines kVersions[] using the VersionParams struct
// below.
//
// Parameters that are the same in both versions are fixed here. Settings
// that choose a method rather than a value are not stored at all; only the
// method both versions use is implemented:
//   masking_model "mult-mutual", local_adapt "gpyr", contrast "weber_g1",
//   csf "weber_fixed_size", xchannel_masking "on", dclamp_type "soft",
//   spatial_padding "symmetric", filter_len -1 (length computed from fps).

#pragma once

namespace cvvdp {

// How the frames before the first one are filled in for the temporal filters.
enum class TemporalPadding {
    Replicate,  // repeat frame 0 ("repeat" in the JSON)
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

// The parameters that differ between versions. Field names match the keys
// in data/cvvdp_versions.json and the official cvvdp_parameters.json.
struct VersionParams {
    const char *version;  // e.g. "0.6.0"
    float mask_p;
    float sensitivity_correction;
    float jod_a;
    float jod_exp;
    float mask_q[4];
    float ch_trans_w;
    float xcm_weights[16];
    float baseband_weight[4];
    float d_max;
    float image_int;
    // true: test and reference use the reference's luminance adaptation
    // (0.5.6); false: each uses its own (0.6.0).
    bool lum_adapt_reference;
    TemporalPadding temporal_padding;
    // How many spatial bands at or below kMinFrequency to keep (the last of
    // them is the baseband): 0.5.6: 2; 0.6.0: 0. See band_frequencies() in
    // bands.h. Not in the official parameter files: the two versions'
    // lpyr_dec code differs here.
    int bands_below_min_freq;
    // Above the CSF table's highest luminance (10000 cd/m^2): true: continue
    // the last segment (0.6.0's interp1d_equally_spaced); false: hold the
    // top value (0.5.6's interp1q). Not in the official parameter files.
    bool csf_extrapolate;
    // The spatial bands' peak frequencies (the official's old_band_peaks):
    // true: the original paper's formula (0.5.6); false: 0.6.0's table of
    // measured peaks. See band_frequencies() in bands.h.
    bool old_band_peaks;
};

// Parameters shared by both versions.
constexpr float kMaskC = -0.7954971194267273f;
constexpr int kPuDilate = 3;
constexpr float kBeta = 2.0f;
constexpr float kBetaT = 2.0f;    // pooling exponent across frames
constexpr float kBetaTch = 4.0f;  // pooling exponent across channels
constexpr float kBetaSch = 4.0f;  // pooling exponent across spatial bands
constexpr float kCsfSigma = -1.5f;
constexpr float kChChromW = 1.0f;
// The most spatial frequency bands a pipeline supports. The generators build
// this many pyramid levels; main passes the number actually used (see
// band_frequencies() in bands.h), which is never more than this.
constexpr int kMaxBands = 14;
// The spatial bands stop around this frequency, in cycles/degree (the
// official lpyr_dec.min_freq); see band_frequencies() in bands.h.
constexpr double kMinFrequency = 0.2;
// A sus, RG sus, YV sus, A trans
constexpr float kSigmaTf[4] = {5.79336f, 14.1255f, 6.63661f, 0.12314f};
constexpr float kBetaTf[4] = {1.3314f, 1.1196f, 0.947901f, 0.1898f};

}  // namespace cvvdp
