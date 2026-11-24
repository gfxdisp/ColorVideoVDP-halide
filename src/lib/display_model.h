// Photometric display models: how display-encoded pixel values (0..1) turn
// into the light a display emits, in cd/m^2.
//
// A display is the C API's cvvdp_display_model (include/cvvdp.h). The named
// displays come from data/display_models.json and data/color_spaces.json
// (copied from the official ColorVideoVDP): CMake turns them into
// display_models.h, which defines kDisplayModels[] (cvvdp_display_model) and
// the two colour spaces' RGB -> XYZ matrices.

#pragma once

#include <optional>
#include <string>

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

// The named display (from kDisplayModels), or nullptr if there is none.
const cvvdp_display_model *find_display(const std::string &name);

// Computes a display's DisplayParams. The model's values must be valid
// (cvvdp_session_open checks them).
DisplayParams display_params(const cvvdp_display_model &model);

// The same for a named display; nullopt if there is no such display.
std::optional<DisplayParams> display_params(const std::string &name);

// The 3x3 RGB -> A, RG, YV matrix as a Halide buffer indexed (column, row),
// which is how the pipelines read it.
Halide::Runtime::Buffer<float, 2> rgb2dkl_buffer(const DisplayParams &params);

// Prints the names of all known displays, separated by spaces.
void print_display_names();

}  // namespace cvvdp
