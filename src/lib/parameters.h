// Reading a version's parameters from pycvvdp's cvvdp_parameters.json.

#pragma once

#include <string>

#include "cvvdp_params.h"

namespace cvvdp {

// The versions, space-separated, the default first: "0.5.8 0.6.0".
extern const char *const kVersionNames;

// Reads version `name`'s parameters (a name from kVersionNames), as pycvvdp
// finds them:
//   "0.6.0": the first cvvdp_parameters.json found from config_paths (a
//            NULL-terminated list of files and folders, or NULL; see
//            config_files.h), else the library's own;
//   "0.5.8": the library's cvvdp_parameters-0_5_8.json (pycvvdp's
//            cvvdp_0_5_8 puts it first in config_paths, so it's always the
//            one used); config_paths is still checked.
// Returns false, with the reason in `error`, for an unknown version, a file
// that's missing or can't be read, a missing or wrong-sized parameter, or a
// parameter this code can't follow (pu_dilate other than kPuDilate, or a
// method other than the one implemented, e.g. dclamp_type "hard").
bool load_parameters(const std::string &name, const char *const *config_paths,
                     VersionParams &out, std::string &error);

}  // namespace cvvdp
