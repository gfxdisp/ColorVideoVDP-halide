// Wildcards in -t/-r file names, as the official run_cvvdp.py expands them
// (expand_wildcards, with Python's glob.glob):
//   *      any run of characters (also none)
//   ?      one character
//   [...]  one of the characters in the brackets; [a-z] is a range and
//          [!...] means any character that isn't in the brackets
// in the file name and in folder names (videos/*/test.mp4). A name is only
// expanded if it contains a *. A pattern part that doesn't start with a dot
// doesn't match names that do (hidden files). The matches are sorted by text
// (so test_10 comes before test_2), and a pattern that matches nothing gives
// nothing.
//
// Unlike Python on Windows, upper and lower case are different here (*.MP4
// doesn't match clip.mp4).

#pragma once

#include <string>
#include <vector>

// Each name in `paths` with a * replaced by the sorted files that match it;
// other names are kept as they are. The order of `paths` is kept.
std::vector<std::string> expand_wildcards(const std::vector<std::string> &paths);
