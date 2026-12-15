#include "temporal.h"

#include <cmath>
#include <cstdlib>

namespace cvvdp {

namespace {

constexpr double kPi = 3.14159265358979323846;

// Python's % (result has the sign of the divisor, so never negative here).
// C++'s % keeps the sign of the dividend, e.g. -3 % 2 == -1 instead of 1.
int python_mod(int a, int b) {
    return ((a % b) + b) % b;
}

}  // namespace

int temporal_filter_length(double fps) {
    return 2 * static_cast<int>(std::ceil(0.125 * fps)) + 1;
}

Halide::Runtime::Buffer<float, 2> temporal_filters(double fps, const float sigma_tf[4],
                                                   const float beta_tf[4]) {
    // From the official get_temporal_filters ("default" transient filter).
    // 1. The frequency response at n_omega frequencies spaced evenly from 0
    //    to fps/2 (torch.linspace):
    //      sustained (channels 0-2): exp(-omega^beta / sigma)
    //      transient (channel 3):    exp(-(omega^beta - 5^beta)^2 / sigma),
    //                                peaking at 5 Hz
    //    with beta, sigma = beta_tf[channel], sigma_tf[channel].
    // 2. An inverse real DFT with fl points (torch.fft.irfft(R, n=fl)). The
    //    response is real, so for odd fl this is
    //      r[t] = (R[0] + 2 * sum_{k>=1} R[k] * cos(2*pi*k*t / fl)) / fl.
    // 3. fftshift, which moves t = 0 to the middle: filter[j] = r[j - fl/2].
    // The official computes in float32; this computes in double and rounds
    // at the end.
    const int fl = temporal_filter_length(fps);
    const int n_omega = fl / 2 + 1;
    Halide::Runtime::Buffer<float, 2> filters(fl, 4);

    for (int channel = 0; channel < 4; channel++) {
        const double beta = beta_tf[channel];
        const double sigma = sigma_tf[channel];
        std::vector<double> response(n_omega);
        for (int k = 0; k < n_omega; k++) {
            const double omega = (fps / 2.0) * k / (n_omega - 1);
            if (channel < 3) {
                response[k] = std::exp(-std::pow(omega, beta) / sigma);
            } else {
                const double d = std::pow(omega, beta) - std::pow(5.0, beta);
                response[k] = std::exp(-d * d / sigma);
            }
        }
        for (int j = 0; j < fl; j++) {
            const int t = j - fl / 2;
            double value = response[0];
            for (int k = 1; k < n_omega; k++) {
                value += 2.0 * response[k] * std::cos(2.0 * kPi * k * t / fl);
            }
            filters(j, channel) = static_cast<float>(value / fl);
        }
    }
    return filters;
}

int symmetric_frame_index(int frame_index, int frame_count) {
    if (frame_count == 1) {
        return 0;  // only one frame to mirror (the official divides by zero here)
    }
    const int period = frame_count - 1;
    const int distance = std::abs(frame_index) - 1;
    const bool is_even = (distance / period) % 2 == 0;
    if (is_even) {
        return distance % period + 1;
    }
    return python_mod(frame_index, period);
}

std::vector<int> padding_frame_sources(int filter_length, int frames_decoded,
                                       TemporalPadding padding) {
    std::vector<int> sources;
    for (int k = filter_length - 1; k >= 1; k--) {
        sources.push_back(padding == TemporalPadding::Symmetric
                              ? symmetric_frame_index(-k, frames_decoded)
                              : 0);
    }
    return sources;
}

}  // namespace cvvdp
