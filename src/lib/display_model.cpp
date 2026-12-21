#include "display_model.h"

#include <cmath>
#include <fstream>
#include <mutex>
#include <set>

#include "config_files.h"
#include "nlohmann/json.hpp"

namespace cvvdp {

namespace {

// ordered_json keeps each object's keys in the file's order (plain json sorts
// them), so the displays are listed as the file lists them.
using Json = nlohmann::ordered_json;

constexpr double kPi = 3.14159265358979323846;

// From the official pycvvdp/display_model.py.
constexpr double kXyzToLms2006[3][3] = {
    {0.187596268556126, 0.585168649077728, -0.026384263306304},
    {-0.133397430663221, 0.405505777260049, 0.034502127690364},
    {0.000244379021663, -0.000542995890619, 0.019406849066323},
};
constexpr double kLms2006ToDklD65[3][3] = {
    {1.000000000000000, 1.000000000000000, 0.0},
    {1.000000000000000, -2.311130179947035, 0.0},
    {-1.000000000000000, -1.000000000000000, 50.977571328718781},
};

double degrees(double radians) { return radians * 180.0 / kPi; }
double radians(double degrees) { return degrees * kPi / 180.0; }

// Pixels per degree, as the official vvdp_display_geometry computes it:
// the angle one pixel covers at the centre of the screen (or the model's
// pixels_per_degree, if it gives one).
double pixels_per_degree(const cvvdp_display_model &model) {
    if (model.pixels_per_degree > 0.0) {
        return model.pixels_per_degree;
    }
    const double width = model.resolution[0];
    const double height = model.resolution[1];
    const double aspect = width / height;
    const double distance_m = model.viewing_distance_meters;

    // Physical width of the screen in metres.
    double width_m = 0.0;
    if (model.fov_diagonal > 0.0) {
        // From the field of view: the distance (in pixels) at which the
        // diagonal covers fov_diagonal degrees gives the height in degrees,
        // which at distance_m gives the height in metres.
        const double distance_px = std::sqrt(width * width + height * height) /
                                   (2.0 * std::tan(radians(model.fov_diagonal * 0.5)));
        const double height_deg = degrees(std::atan(height / 2.0 / distance_px)) * 2.0;
        const double height_m = 2.0 * std::tan(radians(height_deg / 2.0)) * distance_m;
        width_m = height_m * aspect;
    } else {
        // From the diagonal: height = diagonal / sqrt(1 + aspect^2).
        const double diagonal_mm = model.diagonal_size_inches * 25.4;
        const double height_mm = std::sqrt(diagonal_mm * diagonal_mm / (1.0 + aspect * aspect));
        width_m = aspect * height_mm / 1000.0;
    }

    const double pixel_deg = 2.0 * degrees(std::atan(0.5 * width_m / width / distance_m));
    return 1.0 / pixel_deg;
}

// out = a * b for 3x3 matrices.
void multiply(const double a[3][3], const double b[3][3], double out[3][3]) {
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
}

// out = the inverse of a 3x3 matrix (the adjugate over the determinant).
// The matrices inverted here (colour conversions) are never singular.
void invert(const double m[3][3], double out[3][3]) {
    const double det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
                       m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
                       m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    out[0][0] = (m[1][1] * m[2][2] - m[1][2] * m[2][1]) / det;
    out[0][1] = (m[0][2] * m[2][1] - m[0][1] * m[2][2]) / det;
    out[0][2] = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / det;
    out[1][0] = (m[1][2] * m[2][0] - m[1][0] * m[2][2]) / det;
    out[1][1] = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / det;
    out[1][2] = (m[0][2] * m[1][0] - m[0][0] * m[1][2]) / det;
    out[2][0] = (m[1][0] * m[2][1] - m[1][1] * m[2][0]) / det;
    out[2][1] = (m[0][1] * m[2][0] - m[0][0] * m[2][1]) / det;
    out[2][2] = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / det;
}

// The official's XYZ -> linear BT.709 RGB (pycvvdp/display_model.py
// XYZ_to_RGB709), which its dm-preview writes.
constexpr double kXyzToRgb709[3][3] = {
    {3.2406, -1.5372, -0.4986},
    {-0.9689, 1.8758, 0.0415},
    {0.0557, -0.2040, 1.0570},
};

// ---- Reading the files ------------------------------------------------------------

// The display names handed out in cvvdp_display_model.name: kept for the
// whole program, so the pointers stay valid. std::set never moves its
// strings.
const char *keep_name(const std::string &name) {
    static std::mutex mutex;
    static std::set<std::string> names;
    const std::lock_guard<std::mutex> lock(mutex);
    return names.insert(name).first->c_str();
}

// One JSON file: its parsed contents, or nothing if the folder has no such
// file. Returns false, with the reason in `error`, if it exists but can't be
// read or parsed.
bool read_json(const std::filesystem::path &path, std::optional<Json> &out, std::string &error) {
    out.reset();
    std::error_code ignored;
    if (!std::filesystem::exists(path, ignored)) {
        return true;
    }
    std::ifstream file(path);
    if (!file) {
        error = "can't read '" + path.string() + "'";
        return false;
    }
    try {
        out = Json::parse(file);
    } catch (const Json::exception &e) {
        error = "'" + path.string() + "' isn't valid JSON: " + e.what();
        return false;
    }
    if (!out->is_object()) {
        error = "'" + path.string() + "' isn't a JSON object (name: entry)";
        return false;
    }
    return true;
}

// Every file called `file_name` (see find_config_files), in the order found.
bool read_all(const char *const *config_paths, const char *file_name,
              std::vector<std::pair<std::filesystem::path, Json>> &out, std::string &error) {
    out.clear();
    std::vector<std::filesystem::path> paths;
    if (!find_config_files(file_name, config_paths, paths, error)) {
        return false;
    }
    for (const std::filesystem::path &path : paths) {
        std::optional<Json> json;
        if (!read_json(path, json, error)) {
            return false;
        }
        if (json) {
            out.emplace_back(path, std::move(*json));
        }
    }
    return true;
}

// `key` of `object` as a number, or `fallback` if it's missing. Throws
// Json::exception if it's there but not a number.
double number_or(const Json &object, const char *key, double fallback) {
    const Json::const_iterator it = object.find(key);
    return it == object.end() ? fallback : it->get<double>();
}

// A colour space's RGB -> XYZ matrix: its rows RGB2X, RGB2Y, RGB2Z. False if
// it has none (e.g. "luminance", a single-channel space) or they aren't 3
// numbers each.
bool read_rgb2xyz(const Json &space, double matrix[3][3]) {
    const char *rows[3] = {"RGB2X", "RGB2Y", "RGB2Z"};
    for (int r = 0; r < 3; r++) {
        const Json::const_iterator row = space.find(rows[r]);
        if (row == space.end() || !row->is_array() || row->size() != 3) {
            return false;
        }
        for (int c = 0; c < 3; c++) {
            if (!(*row)[c].is_number()) {
                return false;
            }
            matrix[r][c] = (*row)[c].get<double>();
        }
    }
    return true;
}

// Fills `out` from one display's JSON entry, as the official display_model.py
// reads it (its defaults for missing keys), with its colour space from
// `spaces` (the first that has it). `where` names the file, for messages.
bool parse_display(const std::string &name, const Json &model, const std::string &where,
                   const std::vector<std::pair<std::filesystem::path, Json>> &spaces,
                   cvvdp_display_model &out, std::string &error) {
    const std::string which = "display '" + name + "' in '" + where + "'";
    if (!model.is_object()) {
        error = which + " isn't a JSON object";
        return false;
    }
    // (An "EOTF" key isn't read, as pycvvdp's load() doesn't: the EOTF comes
    // from the colour space.)
    cvvdp_display_model d{};
    d.name = keep_name(name);

    // Photometry. Contrast: from min_luminance if given (as the official
    // computes it), else the contrast key, else 500.
    if (!model.contains("max_luminance")) {
        error = which + " has no max_luminance";
        return false;
    }
    d.max_luminance = model["max_luminance"].get<double>();
    if (model.contains("min_luminance")) {
        d.contrast = d.max_luminance / model["min_luminance"].get<double>();
    } else {
        d.contrast = number_or(model, "contrast", 500.0);
    }
    d.E_ambient = number_or(model, "E_ambient", 0.0);
    d.k_refl = number_or(model, "k_refl", 0.005);
    d.exposure = number_or(model, "exposure", 1.0);

    // The colour space gives the EOTF and the primaries.
    const std::string colorspace =
        model.contains("colorspace") ? model["colorspace"].get<std::string>() : "sRGB";
    const Json *space = nullptr;
    std::string space_file;
    for (const std::pair<std::filesystem::path, Json> &file : spaces) {
        const Json::const_iterator it = file.second.find(colorspace);
        if (it != file.second.end()) {
            space = &*it;
            space_file = file.first.string();
            break;
        }
    }
    if (space == nullptr) {
        error = which + " uses colour space '" + colorspace + "', which no color_spaces.json has";
        return false;
    }
    if (!space->is_object() || !space->contains("EOTF")) {
        error = "colour space '" + colorspace + "' in '" + space_file + "' has no EOTF";
        return false;
    }
    const std::string eotf = (*space)["EOTF"].get<std::string>();
    if (eotf == "sRGB") {
        d.EOTF = CVVDP_EOTF_SRGB;
    } else if (eotf == "PQ") {
        d.EOTF = CVVDP_EOTF_PQ;
    } else if (eotf == "HLG") {
        d.EOTF = CVVDP_EOTF_HLG;
    } else if (eotf == "linear") {
        d.EOTF = CVVDP_EOTF_LINEAR;
    } else if (!eotf.empty() && eotf[0] >= '0' && eotf[0] <= '9') {
        d.EOTF = CVVDP_EOTF_GAMMA;  // a number such as "2.2" is a gamma
        d.gamma = std::stod(eotf);
    } else {
        error = "colour space '" + colorspace + "' in '" + space_file + "' has an unknown EOTF '" +
                eotf + "'";
        return false;
    }
    if (!read_rgb2xyz(*space, d.rgb2xyz)) {
        error = "colour space '" + colorspace + "' in '" + space_file + "' has no RGB2X, RGB2Y "
                "and RGB2Z rows of 3 numbers (a display needs RGB primaries)";
        return false;
    }

    // Geometry, read as the official display_model.py does (inches converted
    // to metres). A display given by pixels_per_degree needs nothing else but
    // its resolution.
    if (!model.contains("resolution") || !model["resolution"].is_array() ||
        model["resolution"].size() != 2) {
        error = which + " needs a resolution [width, height]";
        return false;
    }
    d.resolution[0] = model["resolution"][0].get<int>();
    d.resolution[1] = model["resolution"][1].get<int>();
    d.fov_diagonal = number_or(model, "fov_diagonal", 0.0);
    d.pixels_per_degree = number_or(model, "pixels_per_degree", 0.0);
    if (model.contains("viewing_distance_meters")) {
        d.viewing_distance_meters = model["viewing_distance_meters"].get<double>();
    } else if (model.contains("viewing_distance_inches")) {
        d.viewing_distance_meters = model["viewing_distance_inches"].get<double>() * 0.0254;
    } else if (d.fov_diagonal != 0.0) {
        d.viewing_distance_meters = 3.0;  // the official default for headsets given by field of view
    } else if (d.pixels_per_degree == 0.0) {
        error = which + " has no viewing distance";
        return false;
    }
    if (model.contains("diagonal_size_inches")) {
        d.diagonal_size_inches = model["diagonal_size_inches"].get<double>();
    } else if (model.contains("diagonal_size_meters")) {
        d.diagonal_size_inches = model["diagonal_size_meters"].get<double>() / 0.0254;
    } else if (d.fov_diagonal == 0.0 && d.pixels_per_degree == 0.0) {
        error = which + " needs diagonal_size_inches, fov_diagonal or pixels_per_degree";
        return false;
    }
    out = d;
    return true;
}

}  // namespace

bool load_display(const std::string &name, const char *const *config_paths,
                  cvvdp_display_model &out, std::string &error) {
    std::vector<std::pair<std::filesystem::path, Json>> models;
    std::vector<std::pair<std::filesystem::path, Json>> spaces;
    if (!read_all(config_paths, "display_models.json", models, error) ||
        !read_all(config_paths, "color_spaces.json", spaces, error)) {
        return false;
    }
    if (models.empty()) {
        error = "no display_models.json was found (in config_paths, CVVDP_PATH or '" +
                module_folder().u8string() + "' or its ../share/cvvdp-halide)";
        return false;
    }
    for (const std::pair<std::filesystem::path, Json> &file : models) {
        const Json::const_iterator it = file.second.find(name);
        if (it == file.second.end()) {
            continue;
        }
        try {
            return parse_display(name, *it, file.first.string(), spaces, out, error);
        } catch (const Json::exception &e) {
            error = "display '" + name + "' in '" + file.first.string() + "': " + e.what();
            return false;
        }
    }
    std::vector<std::string> names;
    std::string list;
    if (display_names(config_paths, names, error)) {
        for (const std::string &known : names) {
            list += (list.empty() ? "" : " ") + known;
        }
    }
    error = "unknown display '" + name + "'. Known displays: " + list;
    return false;
}

bool display_names(const char *const *config_paths, std::vector<std::string> &names,
                   std::string &error) {
    std::vector<std::pair<std::filesystem::path, Json>> models;
    if (!read_all(config_paths, "display_models.json", models, error)) {
        return false;
    }
    names.clear();
    std::set<std::string> seen;
    for (const std::pair<std::filesystem::path, Json> &file : models) {
        for (Json::const_iterator it = file.second.begin(); it != file.second.end(); ++it) {
            if (seen.insert(it.key()).second) {
                names.push_back(it.key());
            }
        }
    }
    return true;
}

DisplayParams display_params(const cvvdp_display_model &model) {
    DisplayParams params;
    params.ppd = pixels_per_degree(model);
    params.width = model.resolution[0];
    params.height = model.resolution[1];
    params.eotf = static_cast<Eotf>(model.EOTF);  // the same numbers
    params.y_peak = static_cast<float>(model.max_luminance);
    params.y_black = static_cast<float>(model.max_luminance / model.contrast);
    params.y_refl = static_cast<float>(model.E_ambient / kPi * model.k_refl);

    params.gamma = static_cast<float>(model.gamma);
    params.exposure = static_cast<float>(model.exposure);
    if (model.EOTF == CVVDP_EOTF_HLG) {
        // HLG system gamma: 1.2, adjusted for brighter displays as in
        // the official (BBC R&D White Paper WHP 369).
        double gamma = 1.2;
        if (model.max_luminance > 1000.0) {
            gamma = 1.2 + 0.42 * std::log10(model.max_luminance / 1000.0) -
                    0.07623 * std::log10(model.E_ambient / 5.0);
        }
        params.gamma = static_cast<float>(gamma);
    }

    // RGB -> XYZ -> LMS2006 -> DKL(d65), combined into one matrix.
    double rgb2lms[3][3];
    double rgb2dkl[3][3];
    multiply(kXyzToLms2006, model.rgb2xyz, rgb2lms);
    multiply(kLms2006ToDklD65, rgb2lms, rgb2dkl);
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            params.rgb2dkl[r][c] = static_cast<float>(rgb2dkl[r][c]);
        }
    }
    return params;
}

std::optional<DisplayParams> display_params(const std::string &name) {
    cvvdp_display_model model;
    std::string error;
    if (!load_display(name, nullptr, model, error)) {
        return std::nullopt;
    }
    return display_params(model);
}

Halide::Runtime::Buffer<float, 2> rgb2dkl_buffer(const DisplayParams &params) {
    Halide::Runtime::Buffer<float, 2> buffer(3, 3);
    for (int row = 0; row < 3; row++) {
        for (int col = 0; col < 3; col++) {
            buffer(col, row) = params.rgb2dkl[row][col];
        }
    }
    return buffer;
}

void dkl_to_rgb709(float out[3][3]) {
    // A, RG, YV -> XYZ is the inverse of XYZ -> LMS2006 -> DKL(d65), the
    // same for every display (its own RGB -> XYZ cancels out).
    double xyz2dkl[3][3];
    multiply(kLms2006ToDklD65, kXyzToLms2006, xyz2dkl);
    double dkl2xyz[3][3];
    invert(xyz2dkl, dkl2xyz);
    double m[3][3];
    multiply(kXyzToRgb709, dkl2xyz, m);
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            out[r][c] = static_cast<float>(m[r][c]);
        }
    }
}

}  // namespace cvvdp
