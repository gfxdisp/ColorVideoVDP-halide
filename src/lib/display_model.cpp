#include "display_model.h"

#include <cmath>
#include <fstream>
#include <mutex>
#include <set>

#include "nlohmann/json.hpp"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif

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

// RGB -> XYZ for the two sets of primaries a display can have
// (cvvdp_colour_space): the rows RGB2X, RGB2Y, RGB2Z of "BT.709" (the same as
// "sRGB") and "BT.2020-linear" in the official color_spaces.json. A colour
// space read from a file is matched against these.
constexpr double kRgb2XyzBt709[3][3] = {
    {0.4124564, 0.3575761, 0.1804375},
    {0.2126729, 0.7151522, 0.0721750},
    {0.0193339, 0.1191920, 0.9503041},
};
constexpr double kRgb2XyzBt2020[3][3] = {
    {0.6370, 0.1446, 0.1689},
    {0.2627, 0.6780, 0.0593},
    {0.0000, 0.0281, 1.0610},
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

// ---- Reading the files ------------------------------------------------------------

// The folder of the module (DLL, shared library or program) this code is in:
// where the build puts the display files next to the library.
std::filesystem::path module_folder() {
#ifdef _WIN32
    HMODULE module = nullptr;
    // The module that contains this function's address; its reference count
    // isn't changed, so it needn't be released.
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(&module_folder), &module)) {
        return std::filesystem::path();
    }
    std::wstring path(MAX_PATH, L'\0');
    for (;;) {
        const DWORD length = GetModuleFileNameW(module, path.data(), static_cast<DWORD>(path.size()));
        if (length == 0) {
            return std::filesystem::path();
        }
        if (length < path.size()) {
            path.resize(length);
            break;
        }
        path.resize(path.size() * 2);  // too long for the buffer: try a bigger one
    }
    return std::filesystem::path(path).parent_path();
#else
    Dl_info info;
    if (dladdr(reinterpret_cast<void *>(&module_folder), &info) == 0 || info.dli_fname == nullptr) {
        return std::filesystem::path();
    }
    return std::filesystem::path(info.dli_fname).parent_path();
#endif
}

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

// Each folder's file called `file_name`, in folder order, skipping folders
// that don't have one.
bool read_all(const std::vector<std::filesystem::path> &folders, const char *file_name,
              std::vector<std::pair<std::filesystem::path, Json>> &out, std::string &error) {
    out.clear();
    for (const std::filesystem::path &folder : folders) {
        const std::filesystem::path path = folder / file_name;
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

// True if a colour space's RGB2X, RGB2Y, RGB2Z rows are `matrix`.
bool same_matrix(const Json &space, const double matrix[3][3]) {
    const char *rows[3] = {"RGB2X", "RGB2Y", "RGB2Z"};
    for (int r = 0; r < 3; r++) {
        const Json::const_iterator row = space.find(rows[r]);
        if (row == space.end() || !row->is_array() || row->size() != 3) {
            return false;
        }
        for (int c = 0; c < 3; c++) {
            if (std::fabs((*row)[c].get<double>() - matrix[r][c]) > 1e-7) {
                return false;
            }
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
    // Keys the official supports but no official display uses: refused
    // rather than silently ignored.
    for (const char *unsupported : {"exposure", "EOTF"}) {
        if (model.contains(unsupported)) {
            error = which + " sets '" + unsupported + "', which is not supported yet";
            return false;
        }
    }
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
    if (same_matrix(*space, kRgb2XyzBt709)) {
        d.colorspace = CVVDP_BT709;
    } else if (same_matrix(*space, kRgb2XyzBt2020)) {
        d.colorspace = CVVDP_BT2020;
    } else {
        error = which + " uses colour space '" + colorspace + "', whose primaries are neither "
                "BT.709's nor BT.2020's (not supported yet)";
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

std::vector<std::filesystem::path> display_folders(const char *const *config_paths) {
    std::vector<std::filesystem::path> folders;
    for (const char *const *path = config_paths; path != nullptr && *path != nullptr; path++) {
        folders.push_back(std::filesystem::u8path(*path));
    }
    folders.push_back(module_folder());
    return folders;
}

bool load_display(const std::string &name, const char *const *config_paths,
                  cvvdp_display_model &out, std::string &error) {
    const std::vector<std::filesystem::path> folders = display_folders(config_paths);
    std::vector<std::pair<std::filesystem::path, Json>> models;
    std::vector<std::pair<std::filesystem::path, Json>> spaces;
    if (!read_all(folders, "display_models.json", models, error) ||
        !read_all(folders, "color_spaces.json", spaces, error)) {
        return false;
    }
    if (models.empty()) {
        error = "no display_models.json was found (looked in";
        for (const std::filesystem::path &folder : folders) {
            error += " '" + folder.string() + "'";
        }
        error += ")";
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
    if (!read_all(display_folders(config_paths), "display_models.json", models, error)) {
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
    const double(&rgb2xyz)[3][3] =
        model.colorspace == CVVDP_BT2020 ? kRgb2XyzBt2020 : kRgb2XyzBt709;
    double rgb2lms[3][3];
    double rgb2dkl[3][3];
    multiply(kXyzToLms2006, rgb2xyz, rgb2lms);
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

}  // namespace cvvdp
