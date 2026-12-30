"""Adds the cvvdp filter (which uses the libcvvdp library) to an FFmpeg
source tree.

Usage: python3 apply.py <FFmpeg folder>
Copies vf_cvvdp.c into libavfilter/ and adds the filter to configure,
libavfilter/allfilters.c and libavfilter/Makefile, each in alphabetical
order, its documentation (cvvdp.texi) to doc/filters.texi's video filters,
in alphabetical order, and a line to Changelog's next version. The
library's configure option stays --enable-libcvvdp, as FFmpeg names
options after libraries (e.g. --enable-libzimg for the zscale filter).
Running it again changes nothing.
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


def in_section(text, start, end, change):
    """Applies change() to the part of text from the line `start` to the
    next `end` only."""
    a = text.index(start)
    b = text.index(end, a + len(start))
    return text[:a] + change(text[a:b]) + text[b:]


def configure(text):
    # The option's help text.
    text = insert_sorted(text, r"  --enable-(lib\w+) ",
                         "  --enable-libcvvdp        enable cvvdp filter via libcvvdp [no]",
                         lambda m: m.group(1), after_last_smaller=False)
    # EXTERNAL_LIBRARY_LIST (libraries whose licence needs no --enable-gpl
    # or --enable-nonfree), the list libvmaf is in.
    start = text.index("EXTERNAL_LIBRARY_LIST=\"")
    end = text.index("\"", start + len("EXTERNAL_LIBRARY_LIST=\""))
    block = insert_sorted(text[start:end], r"    (lib\w+)$", "    libcvvdp", lambda m: m.group(1))
    text = text[:start] + block + text[end:]
    # The filter needs the library: in the "# filters" section's A-Z list
    # (before the first filter that sorts after it; the section ends with
    # some out of order).
    text = in_section(text, "\n# filters\n", "\n\n", lambda t: insert_sorted(
        t, r"(\w+)_filter_deps=", 'cvvdp_filter_deps="libcvvdp"', lambda m: m.group(1),
        after_last_smaller=False))
    # Finding the library with pkg-config.
    text = insert_sorted(text, r"enabled (lib\w+) +&& (?:require|check)",
                         'enabled libcvvdp          && require_pkg_config libcvvdp "cvvdp >= 0.6.0" '
                         'cvvdp.h cvvdp_library_version',
                         lambda m: m.group(1))
    return text


shutil.copy(here / "vf_cvvdp.c", ffmpeg / "libavfilter" / "vf_cvvdp.c")
print("copied vf_cvvdp.c")
edit(ffmpeg / "configure", configure)
# The video filters (before the first that sorts after cvvdp).
edit(ffmpeg / "libavfilter" / "allfilters.c",
     lambda t: insert_sorted(t, r"extern const FFFilter ff_vf_(\w+);",
                             "extern const FFFilter ff_vf_cvvdp;", lambda m: m.group(1),
                             after_last_smaller=False))
edit(ffmpeg / "libavfilter" / "Makefile",
     lambda t: in_section(t, "\n# video filters\n", "\n# ", lambda v: insert_sorted(
         v, r"OBJS-\$\(CONFIG_(\w+)_FILTER\)",
         "OBJS-$(CONFIG_CVVDP_FILTER)                  += vf_cvvdp.o framesync.o",
         lambda m: m.group(1), after_last_smaller=False)))


def filters_texi(text):
    """The documentation, as its own section, in the video filters' A-Z
    order: before the first section that sorts after it (and before that
    section's @anchor, if it has one)."""
    section = (here / "cvvdp.texi").read_text(encoding="utf-8")
    if "@section cvvdp\n" in text:
        return text
    start = text.index("\n@chapter Video Filters\n")
    end = text.index("\n@chapter ", start + 1)
    for m in re.finditer(r"^@section (\S+)\n", text[start:end], re.M):
        if m.group(1) > "cvvdp":
            at = start + m.start()
            anchor = text.rfind("\n", 0, at - 1) + 1  # the line before
            if text.startswith("@anchor{", anchor):
                at = anchor
            return text[:at] + section + text[at:]
    raise SystemExit("no place found for the documentation in doc/filters.texi")


def changelog(text):
    """A line for the next version, after its others (they are oldest first)."""
    line = "- cvvdp filter for ColorVideoVDP quality\n"
    if line in text:
        return text
    start = text.index("version <next>:\n") + len("version <next>:\n")
    end = text.index("\n\n", start) + 1
    return text[:end] + line + text[end:]


edit(ffmpeg / "doc" / "filters.texi", filters_texi)
edit(ffmpeg / "Changelog", changelog)
