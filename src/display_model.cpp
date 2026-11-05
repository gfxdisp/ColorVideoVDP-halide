#include "display_model.h"

#include <cmath>
#include <cstdio>

#include "display_models.h"

namespace cvvdp {

namespace {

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
// the angle one pixel covers at the centre of the screen.
double pixels_per_degree(const DisplayModel &model) {
    const double width = model.resolution[0];
    const double height = model.resolution[1];
    const double aspect = width / height;

    // Physical width of the screen in metres.
    double width_m = 0.0;
    if (model.fov_diagonal > 0.0) {
        // From the field of view: the distance (in pixels) at which the
        // diagonal covers fov_diagonal degrees gives the height in degrees,
        // which at distance_m gives the height in metres.
        const double distance_px = std::sqrt(width * width + height * height) /
                                   (2.0 * std::tan(radians(model.fov_diagonal * 0.5)));
        const double height_deg = degrees(std::atan(height / 2.0 / distance_px)) * 2.0;
        const double height_m = 2.0 * std::tan(radians(height_deg / 2.0)) * model.distance_m;
        width_m = height_m * aspect;
    } else {
        // From the diagonal: height = diagonal / sqrt(1 + aspect^2).
        const double diagonal_mm = model.diagonal_inches * 25.4;
        const double height_mm = std::sqrt(diagonal_mm * diagonal_mm / (1.0 + aspect * aspect));
        width_m = aspect * height_mm / 1000.0;
    }

    const double pixel_deg = 2.0 * degrees(std::atan(0.5 * width_m / width / model.distance_m));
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

}  // namespace

std::optional<DisplayParams> display_params(const std::string &name) {
    for (const DisplayModel &model : kDisplayModels) {
        if (name != model.name) {
            continue;
        }
        DisplayParams params;
        params.ppd = pixels_per_degree(model);
        params.width = model.resolution[0];
        params.height = model.resolution[1];
        params.eotf = model.eotf;
        params.y_peak = static_cast<float>(model.y_peak);
        params.y_black = static_cast<float>(model.y_peak / model.contrast);
        params.y_refl = static_cast<float>(model.e_ambient / kPi * model.k_refl);

        params.gamma = static_cast<float>(model.gamma);
        if (model.eotf == Eotf::Hlg) {
            // HLG system gamma: 1.2, adjusted for brighter displays as in
            // the official (BBC R&D White Paper WHP 369).
            double gamma = 1.2;
            if (model.y_peak > 1000.0) {
                gamma = 1.2 + 0.42 * std::log10(model.y_peak / 1000.0) -
                        0.07623 * std::log10(model.e_ambient / 5.0);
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
    return std::nullopt;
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

void print_display_names() {
    for (const DisplayModel &model : kDisplayModels) {
        std::fprintf(stderr, " %s", model.name);
    }
}

}  // namespace cvvdp
