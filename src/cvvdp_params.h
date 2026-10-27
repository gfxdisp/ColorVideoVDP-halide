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
constexpr float kSigmaTf[4] = {5.79336f, 14.1255f, 6.63661f, 0.12314f};
constexpr float kBetaTf[4] = {1.3314f, 1.1196f, 0.947901f, 0.1898f};

}  // namespace cvvdp
