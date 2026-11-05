// Photometric display models: how display-encoded pixel values (0..1) turn
// into the light a display emits, in cd/m^2.
//
// The displays come from data/display_models.json and data/color_spaces.json
// (copied from the official ColorVideoVDP). CMake turns them into
// display_models.h, which defines kDisplayModels[] using DisplayModel below.

#pragma once

#include <optional>
#include <string>

#include "HalideBuffer.h"
#include "eotf.h"

namespace cvvdp {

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
    // Geometry, for the pixels per degree.
    int resolution[2];       // width, height in pixels
    double distance_m;       // viewing distance
    double diagonal_inches;  // screen diagonal; 0 if given by fov_diagonal
    double fov_diagonal;     // diagonal field of view in degrees; 0 if not given
};

// What the Halide pipelines need to apply a display model: the values in
// Eq. 1 and the RGB -> A, RG, YV matrix. Also the display's pixels per
// degree, which main uses to choose the spatial frequency bands.
struct DisplayParams {
    double ppd;  // pixels per visual degree at the centre of the screen
    int width;   // the display's resolution (--full-screen-resize scales to it)
    int height;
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

// The 3x3 RGB -> A, RG, YV matrix as a Halide buffer indexed (column, row),
// which is how the pipelines read it.
Halide::Runtime::Buffer<float, 2> rgb2dkl_buffer(const DisplayParams &params);

// Prints the names of all known displays, separated by spaces.
void print_display_names();

}  // namespace cvvdp
