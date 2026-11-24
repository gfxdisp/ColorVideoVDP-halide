// The display transfer functions (EOTFs). A separate header so the Halide
// generator can use the values without the rest of display_model.h.

#pragma once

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

}  // namespace cvvdp
