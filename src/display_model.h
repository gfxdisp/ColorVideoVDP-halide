// Photometric display models: how display-encoded pixel values (0..1) turn
// into the light a display emits, in cd/m^2.
//
// The displays come from data/display_models.json and data/color_spaces.json
// (copied from the official ColorVideoVDP). CMake turns them into
// display_models.h, which defines kDisplayModels[] using DisplayModel below.

#pragma once

#include <optional>
#include <string>

namespace cvvdp {

// Transfer function from display-encoded values V (0..1) to relative linear
// light (0..1). The numbers are passed to the Halide pipelines as an int.
enum class Eotf : int {
    Srgb = 0,
    Pq = 1,      // absolute: V maps directly to cd/m^2 (HDR)
    Hlg = 2,     // includes the HLG system gamma (HDR)
    Linear = 3,  // values are already linear
    Gamma = 4,   // V^gamma
};

// One display model, as listed in data/display_models.json.
struct DisplayModel {
    const char *name;  // e.g. "standard_4k"
    double y_peak;     // peak luminance, cd/m^2
    double contrast;   // peak / black luminance
    double e_ambient;  // ambient light, lux
    double k_refl;     // reflectivity of the screen
    Eotf eotf;
    double gamma;          // for Eotf::Gamma only
    double rgb2xyz[3][3];  // the colour space's primaries
};

// What the Halide pipelines need to apply a display model: the values in
// Eq. 1 and the RGB -> A, RG, YV matrix.
struct DisplayParams {
    Eotf eotf;
    float y_peak;
    float y_black;     // y_peak / contrast
    float y_refl;      // e_ambient / pi * k_refl
    float gamma;       // Eotf::Gamma: the exponent; Eotf::Hlg: the system gamma
    float rgb2dkl[3][3];  // LMS2006 -> DKL(d65)  *  XYZ -> LMS2006  *  RGB -> XYZ
};

// Looks up a display by name (from kDisplayModels) and computes its
// DisplayParams. Returns nullopt if there is no such display.
std::optional<DisplayParams> display_params(const std::string &name);

// Prints the names of all known displays, separated by spaces.
void print_display_names();

}  // namespace cvvdp
