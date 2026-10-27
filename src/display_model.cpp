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

void print_display_names() {
    for (const DisplayModel &model : kDisplayModels) {
        std::fprintf(stderr, " %s", model.name);
    }
}

}  // namespace cvvdp
