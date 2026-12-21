#include "parameters.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <system_error>
#include <vector>

#include "config_files.h"
#include "nlohmann/json.hpp"

namespace cvvdp {

const char *const kVersionNames = "0.5.8 0.6.0";

namespace {

using Json = nlohmann::json;

// A number as text, as short as it can be written ("2", "0.5").
std::string number_text(float value) {
    char text[32];
    std::snprintf(text, sizeof(text), "%g", static_cast<double>(value));
    return text;
}

// Reading one file's values. Each function returns false, with the reason in
// `error` (prefixed with the file's path), if the key is missing or has the
// wrong type or size.
class Reader {
public:
    Reader(const Json &json, const std::string &path, std::string &error)
        : json_(json), path_(path), error_(error) {}

    bool number(const char *key, float &out) {
        const Json::const_iterator it = json_.find(key);
        if (it == json_.end()) {
            return fail(std::string("'") + key + "' is missing");
        }
        if (!it->is_number()) {
            return fail(std::string("'") + key + "' isn't a number");
        }
        out = it->get<float>();
        return true;
    }

    bool numbers(const char *key, float *out, int count) {
        const Json::const_iterator it = json_.find(key);
        if (it == json_.end()) {
            return fail(std::string("'") + key + "' is missing");
        }
        if (!it->is_array() || static_cast<int>(it->size()) != count) {
            return fail(std::string("'") + key + "' isn't a list of " + std::to_string(count) +
                        " numbers");
        }
        for (int i = 0; i < count; i++) {
            if (!(*it)[i].is_number()) {
                return fail(std::string("'") + key + "' isn't a list of " +
                            std::to_string(count) + " numbers");
            }
            out[i] = (*it)[i].get<float>();
        }
        return true;
    }

    // A text value; `fallback` if the key is missing and fallback isn't null.
    bool text(const char *key, std::string &out, const char *fallback = nullptr) {
        const Json::const_iterator it = json_.find(key);
        if (it == json_.end()) {
            if (fallback != nullptr) {
                out = fallback;
                return true;
            }
            return fail(std::string("'") + key + "' is missing");
        }
        if (!it->is_string()) {
            return fail(std::string("'") + key + "' isn't text");
        }
        out = it->get<std::string>();
        return true;
    }

    // A true/false value, `fallback` if the key is missing.
    bool flag(const char *key, bool &out, bool fallback) {
        const Json::const_iterator it = json_.find(key);
        if (it == json_.end()) {
            out = fallback;
            return true;
        }
        if (!it->is_boolean()) {
            return fail(std::string("'") + key + "' isn't true or false");
        }
        out = it->get<bool>();
        return true;
    }

    // A method setting `key` must be `implemented` (or missing, if it has a
    // fallback).
    bool method(const char *key, const char *implemented, const char *fallback = nullptr) {
        std::string value;
        if (!text(key, value, fallback)) {
            return false;
        }
        if (value != implemented) {
            return fail(std::string(key) + " \"" + value + "\" isn't supported (only \"" +
                        implemented + "\")");
        }
        return true;
    }

    bool has(const char *key) const { return json_.find(key) != json_.end(); }

    bool fail(const std::string &message) {
        error_ = path_ + ": " + message;
        return false;
    }

private:
    const Json &json_;
    const std::string &path_;
    std::string &error_;
};

// Reads the parameters in `json` (from `path`), as pycvvdp's load_config
// does, and checks what this code fixes or implements one way only.
bool read_parameters(const Json &json, const std::string &path, VersionParams &out,
                     std::string &error) {
    Reader r(json, path, error);
    VersionParams p;
    p.file = path;
    // The values (pycvvdp reads csf_sigma too, but the "weber_fixed_size" CSF
    // table doesn't use it).
    if (!r.text("version", p.version) || !r.number("mask_p", p.mask_p) ||
        !r.number("mask_c", p.mask_c) ||
        !r.number("sensitivity_correction", p.sensitivity_correction) ||
        !r.number("jod_a", p.jod_a) || !r.number("jod_exp", p.jod_exp) ||
        !r.number("d_max", p.d_max) || !r.number("image_int", p.image_int) ||
        !r.number("beta", p.beta) || !r.number("beta_t", p.beta_t) ||
        !r.number("beta_tch", p.beta_tch) || !r.number("beta_sch", p.beta_sch) ||
        !r.numbers("xcm_weights", p.xcm_weights, 16) ||
        !r.numbers("baseband_weight", p.baseband_weight, 4) ||
        !r.numbers("sigma_tf", p.sigma_tf, 4) || !r.numbers("beta_tf", p.beta_tf, 4)) {
        return false;
    }
    // pycvvdp also takes mask_q_sust and mask_q_trans instead of mask_q, and
    // ch_weights (deprecated) instead of ch_chrom_w and ch_trans_w.
    if (!r.has("mask_q")) {
        return r.fail("'mask_q' is missing (mask_q_sust and mask_q_trans aren't supported)");
    }
    if (!r.has("ch_chrom_w")) {
        return r.fail("'ch_chrom_w' is missing (ch_weights isn't supported)");
    }
    if (!r.numbers("mask_q", p.mask_q, 4) || !r.number("ch_chrom_w", p.ch_chrom_w) ||
        !r.number("ch_trans_w", p.ch_trans_w)) {
        return false;
    }
    // Optional ones, with pycvvdp's defaults.
    if (!r.flag("lum_adapt_reference", p.lum_adapt_reference, true) ||
        !r.flag("old_band_peaks", p.old_band_peaks, false)) {
        return false;
    }
    // The band count goes with the peaks, as in pycvvdp's lpyr_dec: the old
    // peaks (0.5.8) keep the first band at or below 0.2 cycles/degree and one
    // more (the baseband); 0.6.0's stop just before it. See bands.h.
    p.bands_below_min_freq = p.old_band_peaks ? 2 : 0;
    // The temporal padding: the file's "temp_padding", as pycvvdp reads it;
    // symmetric if it has none, pycvvdp's default.
    std::string padding;
    if (!r.text("temp_padding", padding, "symmetric")) {
        return false;
    }
    if (padding == "replicate") {
        p.temp_padding = TempPadding::Replicate;
    } else if (padding == "symmetric") {
        p.temp_padding = TempPadding::Symmetric;
    } else {
        return r.fail("temp_padding \"" + padding + "\" isn't supported (\"replicate\" or "
                      "\"symmetric\")");
    }

    // What's fixed in the pipelines.
    float pu_dilate = 0.0f;
    if (!r.number("pu_dilate", pu_dilate)) {
        return false;
    }
    if (pu_dilate != static_cast<float>(kPuDilate)) {
        return r.fail("pu_dilate " + number_text(pu_dilate) + " isn't supported (only " +
                      std::to_string(kPuDilate) + ": it's built into the pipelines)");
    }
    float filter_len = 0.0f;
    if (!r.number("filter_len", filter_len)) {
        return false;
    }
    if (filter_len != -1.0f) {
        return r.fail("filter_len " + number_text(filter_len) +
                      " isn't supported (only -1: the length from the frame rate)");
    }
    // The methods: only the one both versions use is implemented.
    if (!r.method("masking_model", "mult-mutual") || !r.method("local_adapt", "gpyr") ||
        !r.method("contrast", "weber_g1") || !r.method("csf", "weber_fixed_size") ||
        !r.method("xchannel_masking", "on") || !r.method("dclamp_type", "soft") ||
        !r.method("spatial_padding", "symmetric", "symmetric") ||
        !r.method("temp_filter", "default", "default")) {
        return false;
    }
    if (r.has("block_channels")) {
        return r.fail("block_channels isn't supported");
    }
    out = p;
    return true;
}

bool read_file(const std::filesystem::path &path, Json &out, std::string &error) {
    std::ifstream file(path);
    if (!file) {
        error = "can't read '" + path.u8string() + "'";
        return false;
    }
    try {
        out = Json::parse(file);
    } catch (const Json::exception &e) {
        error = "'" + path.u8string() + "' isn't valid JSON: " + e.what();
        return false;
    }
    if (!out.is_object()) {
        error = "'" + path.u8string() + "' isn't a JSON object";
        return false;
    }
    return true;
}

}  // namespace

bool load_parameters(const std::string &name, const char *const *config_paths,
                     VersionParams &out, std::string &error) {
    if (name != "0.5.8" && name != "0.6.0") {
        error = "unknown version '" + name + "' (" + kVersionNames + ")";
        return false;
    }
    // As pycvvdp's cvvdp_0_5_8, which puts its file first in config_paths:
    // the library's own, found where its other files are (own_config_folders).
    std::string own_0_5_8;
    std::vector<const char *> paths;
    if (name == "0.5.8") {
        for (const std::filesystem::path &folder : own_config_folders()) {
            const std::filesystem::path path = folder / "cvvdp_parameters-0_5_8.json";
            std::error_code ignored;
            if (std::filesystem::is_regular_file(path, ignored)) {
                own_0_5_8 = path.u8string();
                break;
            }
        }
        if (own_0_5_8.empty()) {
            error = "the library's cvvdp_parameters-0_5_8.json wasn't found (in '" +
                    module_folder().u8string() + "' or its ../share/cvvdp-halide)";
            return false;
        }
        paths.push_back(own_0_5_8.c_str());
    }
    for (const char *const *entry = config_paths; entry != nullptr && *entry != nullptr; entry++) {
        paths.push_back(*entry);
    }
    paths.push_back(nullptr);
    std::vector<std::filesystem::path> found;
    if (!find_config_files("cvvdp_parameters.json", paths.data(), found, error)) {
        return false;
    }
    if (found.empty()) {
        error = "no cvvdp_parameters.json was found (in config_paths, CVVDP_PATH or '" +
                module_folder().u8string() + "' or its ../share/cvvdp-halide)";
        return false;
    }
    Json json;
    return read_file(found.front(), json, error) &&
           read_parameters(json, found.front().u8string(), out, error);
}

}  // namespace cvvdp
