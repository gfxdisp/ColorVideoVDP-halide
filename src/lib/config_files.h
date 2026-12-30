// Finding the JSON files the library reads when it runs: display_models.json,
// color_spaces.json and cvvdp_parameters.json (pycvvdp's formats).
//
// The order is pycvvdp's (utils.config_files.find):
//   1. each config_paths entry that is a file named like it: its name starts
//      with the name's stem and ends with its extension (e.g.
//      my/cvvdp_parameters_fit.json for cvvdp_parameters.json);
//   2. the file in each config_paths entry that is a folder;
//   3. the CVVDP_PATH environment variable: a file named like it, or a folder
//      with the file in it;
//   4. the library's own folder (where the build copies data/), then
//      ../share/cvvdp-halide from it (where `cmake --install` puts them on
//      Linux and macOS, with the library in lib/).
// pycvvdp only uses the first file found. The display files use every file
// found, taking each display or colour space from the first one that has it
// (display_model.cpp); the parameters use the first (parameters.cpp).

#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace cvvdp {

// Every file called `name` (e.g. "display_models.json"), in the order above.
// config_paths: a NULL-terminated list of files and folders, or NULL.
// Returns false, with the reason in `error`, if an entry of config_paths
// doesn't exist (as pycvvdp). `found` can be empty.
bool find_config_files(const std::string &name, const char *const *config_paths,
                       std::vector<std::filesystem::path> &found, std::string &error);

// The file of the module (DLL, shared library or program) this code is in,
// and its folder (empty if it can't be found).
std::filesystem::path module_path();
std::filesystem::path module_folder();

// The folders with the library's own JSON files, in the order they're tried
// (step 4 above): its own folder, then ../share/cvvdp-halide from it.
std::vector<std::filesystem::path> own_config_folders();

}  // namespace cvvdp
