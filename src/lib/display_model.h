// Photometric display models: how display-encoded pixel values (0..1) turn
// into the light a display emits, in cd/m^2.
//
// A display is the C API's cvvdp_display_model (include/cvvdp.h). The named
// displays are read at run time from display_models.json and
// color_spaces.json (the official ColorVideoVDP's files, in its format): in
// each folder of the caller's config_paths, then in the library's own folder
// (where the build copies data/display_models.json and
// data/color_spaces.json).

#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "HalideBuffer.h"
#include "cvvdp.h"
#include "eotf.h"

namespace cvvdp {

// What the Halide pipelines need to apply a display model: the values in
// Eq. 1 and the RGB -> A, RG, YV matrix. Also the display's pixels per
// degree, which the library uses to choose the spatial frequency bands.
struct DisplayParams {
    double ppd;  // pixels per visual degree at the centre of the screen
    int width;   // the display's resolution (--full-screen-resize scales to it)
    int height;
    Eotf eotf;
    float y_peak;
    float y_black;     // y_peak / contrast
    float y_refl;      // E_ambient / pi * k_refl
    float gamma;       // Eotf::Gamma: the exponent; Eotf::Hlg: the system gamma
    float rgb2dkl[3][3];  // LMS2006 -> DKL(d65)  *  XYZ -> LMS2006  *  RGB -> XYZ
};

// The folders the display files are looked for in, in order: each of
// config_paths (a NULL-terminated list of folders, or NULL), then the
// library's own folder.
std::vector<std::filesystem::path> display_folders(const char *const *config_paths);

// Reads display `name` from the display files (see display_folders): the
// first display_models.json that has it, with its colour space from the
// first color_spaces.json that has that. Returns false, with the reason in
// `error`, if no file has it, a file can't be read, or the display uses
// something not supported. out.name stays valid for the whole program.
bool load_display(const std::string &name, const char *const *config_paths,
                  cvvdp_display_model &out, std::string &error);

// The names of every display in the display files, each once, in the order
// found (the first folder's first). Returns false, with the reason in
// `error`, if a file can't be read.
bool display_names(const char *const *config_paths, std::vector<std::string> &names,
                   std::string &error);

// Computes a display's DisplayParams. The model's values must be valid
// (cvvdp_session_open checks them).
DisplayParams display_params(const cvvdp_display_model &model);

// The same for a named display (from the library's own files); nullopt if it
// can't be read (for the test tools).
std::optional<DisplayParams> display_params(const std::string &name);

// The 3x3 RGB -> A, RG, YV matrix as a Halide buffer indexed (column, row),
// which is how the pipelines read it.
Halide::Runtime::Buffer<float, 2> rgb2dkl_buffer(const DisplayParams &params);

}  // namespace cvvdp
