// See wildcards.h. This follows Python 3.12's glob.glob (non-recursive) and
// fnmatch step by step, so the same pattern gives the same files:
//   glob(pattern): split it into folder and name at the last separator.
//     - No wildcard anywhere: the pattern itself, if that file exists.
//     - Otherwise: the folders are glob(folder) if the folder part has a
//       wildcard, else just the folder; in each, the entries whose names
//       match the name part (only folders, when this is a folder part).
//       Each result is folder + separator + name.

#include "wildcards.h"

#include <algorithm>
#include <filesystem>
#include <system_error>
#include <utility>

namespace {

#ifdef _WIN32
constexpr char kSeparator = '\\';  // what Python's os.path.join adds on Windows
bool is_separator(char ch) {
    return ch == '\\' || ch == '/';
}
#else
constexpr char kSeparator = '/';
bool is_separator(char ch) {
    return ch == '/';
}
#endif

// Python's glob.has_magic: any of * ? [ in the text.
bool has_wildcard(const std::string &text) {
    return text.find_first_of("*?[") != std::string::npos;
}

// The length of the drive at the start of `path` ("C:"), or 0. (Python also
// knows network paths, \\server\share; those work here too, unless the
// server or share name has a wildcard.)
size_t drive_length(const std::string &path) {
#ifdef _WIN32
    if (path.size() >= 2 && path[1] == ':') {
        return 2;
    }
#endif
    (void)path;
    return 0;
}

// Python's os.path.split: (folder, name) at the last separator. The
// separators at the end of the folder are dropped, unless the folder is only
// separators (a root, "/" or "C:\").
std::pair<std::string, std::string> split_path(const std::string &path) {
    const size_t start = drive_length(path);
    size_t end = path.size();
    while (end > start && !is_separator(path[end - 1])) {
        end--;
    }
    std::string folder = path.substr(start, end - start);
    const std::string name = path.substr(end);
    size_t kept = folder.size();
    while (kept > 0 && is_separator(folder[kept - 1])) {
        kept--;
    }
    if (kept > 0) {
        folder.resize(kept);
    }
    return {path.substr(0, start) + folder, name};
}

// Python's os.path.join(folder, name).
std::string join_path(const std::string &folder, const std::string &name) {
    if (folder.empty()) {
        return name;
    }
    const char last = folder.back();
    if (is_separator(last) || (drive_length(folder) == folder.size())) {
        return folder + name;  // "/", "C:\" or "C:"
    }
    return folder + kSeparator + name;
}

// A [...] set starting at pattern[start] (the '['), as Python's fnmatch
// reads it. Returns false if there is no closing ']' (the '[' is then a
// plain character).
struct CharSet {
    bool negated = false;
    std::vector<std::pair<char, char>> ranges;  // [first, last]; one character: first == last
    size_t end = 0;                             // the index just after the ']'
};

bool read_char_set(const std::string &pattern, size_t start, CharSet &set) {
    size_t i = start + 1;
    if (i < pattern.size() && pattern[i] == '!') {
        set.negated = true;
        i++;
    }
    const size_t first = i;
    // A ']' straight after "[" or "[!" is a character, not the end.
    size_t close = first;
    if (close < pattern.size() && pattern[close] == ']') {
        close++;
    }
    while (close < pattern.size() && pattern[close] != ']') {
        close++;
    }
    if (close >= pattern.size()) {
        return false;
    }
    // a-z is a range; a '-' at either end is a character.
    for (size_t k = first; k < close; k++) {
        if (k + 2 < close && pattern[k + 1] == '-') {
            if (pattern[k] <= pattern[k + 2]) {  // a backwards range matches nothing
                set.ranges.emplace_back(pattern[k], pattern[k + 2]);
            }
            k += 2;
        } else {
            set.ranges.emplace_back(pattern[k], pattern[k]);
        }
    }
    set.end = close + 1;
    return true;
}

bool in_set(const CharSet &set, char ch) {
    bool found = false;
    for (const std::pair<char, char> &range : set.ranges) {
        if (ch >= range.first && ch <= range.second) {
            found = true;
            break;
        }
    }
    return found != set.negated;
}

// Python's fnmatch.fnmatchcase(name, pattern): * ? and [...]; everything else
// must be the same character. Tries each length for each *, latest * first.
bool name_matches(const std::string &name, const std::string &pattern, size_t n = 0, size_t p = 0) {
    while (p < pattern.size()) {
        const char ch = pattern[p];
        if (ch == '*') {
            // Any number of characters: try each place the rest could start.
            for (size_t rest = n; rest <= name.size(); rest++) {
                if (name_matches(name, pattern, rest, p + 1)) {
                    return true;
                }
            }
            return false;
        }
        if (n >= name.size()) {
            return false;
        }
        if (ch == '?') {
            n++;
            p++;
            continue;
        }
        if (ch == '[') {
            CharSet set;
            if (read_char_set(pattern, p, set)) {
                if (!in_set(set, name[n])) {
                    return false;
                }
                n++;
                p = set.end;
                continue;
            }
            // No closing ']': a plain '['.
        }
        if (name[n] != ch) {
            return false;
        }
        n++;
        p++;
    }
    return n == name.size();
}

bool is_hidden(const std::string &name) {
    return !name.empty() && name[0] == '.';
}

// Python's glob._glob1: the entries of `folder` ("" = the current folder)
// whose names match `pattern`; only folders if `folders_only`. Hidden names
// only if the pattern is hidden too. A folder that can't be read gives
// nothing.
std::vector<std::string> matching_names(const std::string &folder, const std::string &pattern,
                                        bool folders_only) {
    std::vector<std::string> names;
    std::error_code error;
    std::filesystem::directory_iterator it(folder.empty() ? "." : folder, error);
    if (error) {
        return names;
    }
    for (; it != std::filesystem::directory_iterator(); it.increment(error)) {
        if (error) {
            break;
        }
        std::string name;
        try {
            name = it->path().filename().string();
        } catch (const std::system_error &) {
            continue;  // a name the console's code page can't hold
        }
        if (is_hidden(name) && !is_hidden(pattern)) {
            continue;
        }
        if (folders_only) {
            std::error_code folder_error;
            if (!it->is_directory(folder_error)) {  // follows links, as Python's
                continue;
            }
        }
        if (name_matches(name, pattern)) {
            names.push_back(name);
        }
    }
    return names;
}

// Python's os.path.lexists: true if something (even a broken link) is there.
bool path_exists(const std::string &path) {
    std::error_code error;
    return std::filesystem::exists(std::filesystem::symlink_status(path, error));
}

bool is_folder(const std::string &path) {
    std::error_code error;
    return std::filesystem::is_directory(path.empty() ? "." : path, error);
}

// Python's glob._iglob (unsorted).
std::vector<std::string> glob(const std::string &pattern, bool folders_only) {
    std::vector<std::string> results;
    const std::pair<std::string, std::string> parts = split_path(pattern);
    const std::string &folder = parts.first;
    const std::string &name = parts.second;

    if (!has_wildcard(pattern)) {
        // A plain name: kept if it exists. (A name ending in a separator:
        // kept if it's a folder.)
        if (name.empty() ? is_folder(folder) : path_exists(pattern)) {
            results.push_back(pattern);
        }
        return results;
    }
    if (folder.empty()) {
        return matching_names("", name, folders_only);
    }
    std::vector<std::string> folders;
    if (folder != pattern && has_wildcard(folder)) {
        folders = glob(folder, true);
    } else {
        folders.push_back(folder);
    }
    for (const std::string &f : folders) {
        std::vector<std::string> names;
        if (has_wildcard(name)) {
            names = matching_names(f, name, folders_only);
        } else if (name.empty() ? is_folder(f) : path_exists(join_path(f, name))) {
            names.push_back(name);  // Python's glob._glob0
        }
        for (const std::string &n : names) {
            results.push_back(join_path(f, n));
        }
    }
    return results;
}

}  // namespace

std::vector<std::string> expand_wildcards(const std::vector<std::string> &paths) {
    std::vector<std::string> files;
    for (const std::string &path : paths) {
        if (path.find('*') == std::string::npos) {
            files.push_back(path);
            continue;
        }
        std::vector<std::string> matches = glob(path, false);
        std::sort(matches.begin(), matches.end());  // Python's sorted(): by text
        files.insert(files.end(), matches.begin(), matches.end());
    }
    return files;
}
