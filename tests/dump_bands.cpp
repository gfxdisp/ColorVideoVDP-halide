// Developer tool for tests/compare_bands.py: prints each display's pixels per
// degree and the spatial frequency bands chosen for the given sizes.
//
// Usage: dump_bands <version> <width> <height> [<width> <height> ...]
// Prints one line per display and size:
//   <display> <width> <height> <ppd> <band count> <frequency 0> <frequency 1> ...

#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <vector>

#include "bands.h"
#include "cvvdp_versions.h"
#include "display_model.h"

int main(int argc, char **argv) {
    if (argc < 4 || argc % 2 != 0) {
        std::fprintf(stderr, "Usage: dump_bands <version> <width> <height> [<width> <height> ...]\n");
        return 2;
    }
    const cvvdp::VersionParams *version = nullptr;
    for (const cvvdp::VersionParams &v : cvvdp::kVersions) {
        if (std::string(argv[1]) == v.version) {
            version = &v;
        }
    }
    if (version == nullptr) {
        std::fprintf(stderr, "error: unknown version '%s'\n", argv[1]);
        return 2;
    }
    // Every display in the library's display_models.json.
    std::vector<std::string> names;
    std::string error;
    if (!cvvdp::display_names(nullptr, names, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    for (const std::string &name : names) {
        const std::optional<cvvdp::DisplayParams> params = cvvdp::display_params(name);
        if (!params) {
            std::fprintf(stderr, "error: can't read display '%s'\n", name.c_str());
            return 1;
        }
        for (int i = 2; i + 1 < argc; i += 2) {
            const int width = std::atoi(argv[i]);
            const int height = std::atoi(argv[i + 1]);
            const std::vector<double> frequencies = cvvdp::band_frequencies(
                width, height, params->ppd, version->bands_below_min_freq, version->old_band_peaks);
            std::printf("%s %d %d %.17g %zu", name.c_str(), width, height, params->ppd,
                        frequencies.size());
            for (double frequency : frequencies) {
                std::printf(" %.17g", frequency);
            }
            std::printf("\n");
        }
    }
    return 0;
}
