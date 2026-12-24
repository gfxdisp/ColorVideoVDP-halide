"""Adds the libcvvdp filter to an FFmpeg source tree.

Usage: python3 apply.py <FFmpeg folder>
Copies vf_libcvvdp.c into libavfilter/ and adds the filter to configure,
libavfilter/allfilters.c and libavfilter/Makefile, each in alphabetical
order, its documentation (libcvvdp.texi) to doc/filters.texi, before
libplacebo's, and a line to Changelog's next version. Running it again
changes nothing.
"""
import re
import shutil
import sys
from pathlib import Path

ffmpeg = Path(sys.argv[1])
here = Path(__file__).resolve().parent


def edit(path, change):
    with open(path, encoding="utf-8", newline="") as f:
        text = f.read()
    new = change(text)
    if new != text:
        with open(path, "w", encoding="utf-8", newline="") as f:  # keep its line endings
            f.write(new)
        print(f"edited {path}")


def insert_sorted(text, pattern, line, key, after_last_smaller=True):
    """Inserts `line` after the last line matching `pattern` whose key(match)
    sorts before the new line's (so a list that isn't quite in order, as
    configure's library checks, still gets it next to its neighbours), or
    before the first matching line if it sorts first; once only. With
    after_last_smaller=False: before the first matching line that sorts
    after it (for a sorted list followed by another sorted list, as
    configure's help text)."""
    if line in text:
        return text
    new_key = key(re.match(pattern, line))
    lines = text.split("\n")
    matches = [(i, key(m)) for i, m in ((i, re.match(pattern, l)) for i, l in enumerate(lines)) if m]
    if not after_last_smaller:
        after = [i for i, k in matches if k > new_key]
        if not after:
            raise SystemExit(f"no place found for: {line}")
        lines.insert(after[0], line)
        return "\n".join(lines)
    before = [i for i, k in matches if k < new_key]
    if before:
        lines.insert(before[-1] + 1, line)
    else:  # it sorts first: before the first one
        if not matches:
            raise SystemExit(f"no place found for: {line}")
        lines.insert(matches[0][0], line)
    return "\n".join(lines)


def configure(text):
    # The option's help text.
    text = insert_sorted(text, r"  --enable-(lib\w+) ",
                         "  --enable-libcvvdp        enable ColorVideoVDP filter via libcvvdp [no]",
                         lambda m: m.group(1), after_last_smaller=False)
    # EXTERNAL_LIBRARY_LIST (libraries whose licence needs no --enable-gpl
    # or --enable-nonfree), the list libvmaf is in.
    start = text.index("EXTERNAL_LIBRARY_LIST=\"")
    end = text.index("\"", start + len("EXTERNAL_LIBRARY_LIST=\""))
    block = insert_sorted(text[start:end], r"    (lib\w+)$", "    libcvvdp", lambda m: m.group(1))
    text = text[:start] + block + text[end:]
    # The filter needs the library.
    text = insert_sorted(text, r"(lib\w+)_filter_deps=", 'libcvvdp_filter_deps="libcvvdp"',
                         lambda m: m.group(1))
    # Finding the library with pkg-config.
    text = insert_sorted(text, r"enabled (lib\w+) +&& (?:require|check)",
                         'enabled libcvvdp          && require_pkg_config libcvvdp "cvvdp >= 0.1.0" '
                         'cvvdp.h cvvdp_session_open',
                         lambda m: m.group(1))
    return text


shutil.copy(here / "vf_libcvvdp.c", ffmpeg / "libavfilter" / "vf_libcvvdp.c")
print("copied vf_libcvvdp.c")
edit(ffmpeg / "configure", configure)
edit(ffmpeg / "libavfilter" / "allfilters.c",
     lambda t: insert_sorted(t, r"extern const FFFilter ff_vf_(lib\w+);",
                             "extern const FFFilter ff_vf_libcvvdp;", lambda m: m.group(1)))
edit(ffmpeg / "libavfilter" / "Makefile",
     lambda t: insert_sorted(t, r"OBJS-\$\(CONFIG_(LIB\w+)_FILTER\)",
                             "OBJS-$(CONFIG_LIBCVVDP_FILTER)               += vf_libcvvdp.o framesync.o",
                             lambda m: m.group(1)))


def filters_texi(text):
    """The documentation, as its own section, in the video filters' A-Z
    order (before libplacebo's, after lcevc's)."""
    section = (here / "libcvvdp.texi").read_text(encoding="utf-8")
    if "@section libcvvdp\n" in text:
        return text
    anchor = "@anchor{libplacebo}\n@section libplacebo\n"
    if text.count(anchor) != 1:
        raise SystemExit("no place found for the documentation in doc/filters.texi")
    return text.replace(anchor, section + anchor)


def changelog(text):
    """A line for the next version, after its others (they are oldest first)."""
    line = "- libcvvdp filter for ColorVideoVDP quality\n"
    if line in text:
        return text
    start = text.index("version <next>:\n") + len("version <next>:\n")
    end = text.index("\n\n", start) + 1
    return text[:end] + line + text[end:]


edit(ffmpeg / "doc" / "filters.texi", filters_texi)
edit(ffmpeg / "Changelog", changelog)
