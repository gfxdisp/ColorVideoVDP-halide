#include "config_files.h"

#include <cstdlib>
#include <system_error>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace cvvdp {

namespace {

// True if `path` is a file named like `name`: its file name starts with
// name's stem and ends with its extension (pycvvdp's startswith(bname) and
// endswith(ext)).
bool named_like(const std::filesystem::path &path, const std::filesystem::path &name) {
    std::error_code ignored;
    if (!std::filesystem::is_regular_file(path, ignored)) {
        return false;
    }
    const std::string file = path.filename().u8string();
    const std::string stem = name.stem().u8string();
    const std::string extension = name.extension().u8string();
    return file.size() >= stem.size() && file.compare(0, stem.size(), stem) == 0 &&
           file.size() >= extension.size() &&
           file.compare(file.size() - extension.size(), extension.size(), extension) == 0;
}

bool is_file(const std::filesystem::path &path) {
    std::error_code ignored;
    return std::filesystem::is_regular_file(path, ignored);
}

bool is_folder(const std::filesystem::path &path) {
    std::error_code ignored;
    return std::filesystem::is_directory(path, ignored);
}

// The CVVDP_PATH environment variable as a path; empty if it isn't set. (On
// Windows read as UTF-16, so paths with any characters work.)
std::filesystem::path cvvdp_path() {
#ifdef _WIN32
    const DWORD length = GetEnvironmentVariableW(L"CVVDP_PATH", nullptr, 0);
    if (length == 0) {
        return std::filesystem::path();
    }
    std::wstring value(length, L'\0');
    const DWORD written = GetEnvironmentVariableW(L"CVVDP_PATH", value.data(), length);
    value.resize(written);
    return std::filesystem::path(value);
#else
    const char *value = std::getenv("CVVDP_PATH");
    return value != nullptr ? std::filesystem::u8path(value) : std::filesystem::path();
#endif
}

// Adds `path` to `found` unless it's already there (the same file can be
// reached twice, e.g. a config_paths folder that is also CVVDP_PATH).
void add(std::vector<std::filesystem::path> &found, const std::filesystem::path &path) {
    for (const std::filesystem::path &known : found) {
        std::error_code ignored;
        if (std::filesystem::equivalent(known, path, ignored)) {
            return;
        }
    }
    found.push_back(path);
}

}  // namespace

bool find_config_files(const std::string &name, const char *const *config_paths,
                       std::vector<std::filesystem::path> &found, std::string &error) {
    found.clear();
    const std::filesystem::path file_name = std::filesystem::u8path(name);
    std::vector<std::filesystem::path> entries;
    for (const char *const *entry = config_paths; entry != nullptr && *entry != nullptr; entry++) {
        entries.push_back(std::filesystem::u8path(*entry));
    }
    // 1. Files named like it.
    for (const std::filesystem::path &entry : entries) {
        if (!is_file(entry) && !is_folder(entry)) {
            error = "config_path '" + entry.u8string() + "' does not exist";
            return false;
        }
        if (named_like(entry, file_name)) {
            add(found, entry);
        }
    }
    // 2. Folders with it.
    for (const std::filesystem::path &entry : entries) {
        if (is_folder(entry) && is_file(entry / file_name)) {
            add(found, entry / file_name);
        }
    }
    // 3. CVVDP_PATH.
    const std::filesystem::path path = cvvdp_path();
    if (!path.empty()) {
        if (named_like(path, file_name)) {
            add(found, path);
        } else if (is_folder(path) && is_file(path / file_name)) {
            add(found, path / file_name);
        }
    }
    // 4. The library's own files.
    for (const std::filesystem::path &folder : own_config_folders()) {
        if (is_file(folder / file_name)) {
            add(found, folder / file_name);
        }
    }
    return true;
}

std::vector<std::filesystem::path> own_config_folders() {
    // Next to the library, then (installed on Linux or macOS, the library in
    // lib/) ../share/cvvdp-halide.
    const std::filesystem::path folder = module_folder();
    return {folder, folder / ".." / "share" / "cvvdp-halide"};
}

std::filesystem::path module_path() {
#ifdef _WIN32
    HMODULE module = nullptr;
    // The module that contains this function's address; its reference count
    // isn't changed, so it needn't be released.
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(&module_path), &module)) {
        return std::filesystem::path();
    }
    std::wstring path(MAX_PATH, L'\0');
    for (;;) {
        const DWORD length = GetModuleFileNameW(module, path.data(), static_cast<DWORD>(path.size()));
        if (length == 0) {
            return std::filesystem::path();
        }
        if (length < path.size()) {
            path.resize(length);
            break;
        }
        path.resize(path.size() * 2);  // too long for the buffer: try a bigger one
    }
    return std::filesystem::path(path);
#else
    Dl_info info;
    if (dladdr(reinterpret_cast<void *>(&module_path), &info) == 0 || info.dli_fname == nullptr) {
        return std::filesystem::path();
    }
    return std::filesystem::path(info.dli_fname);
#endif
}

std::filesystem::path module_folder() {
    return module_path().parent_path();
}

}  // namespace cvvdp
