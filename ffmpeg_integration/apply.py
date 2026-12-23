"""Adds the libcvvdp filter to an FFmpeg source tree.

Usage: python3 apply.py <FFmpeg folder>
Copies vf_libcvvdp.c into libavfilter/ and adds the filter to configure,
libavfilter/allfilters.c and libavfilter/Makefile, each in alphabetical
order. Running it again changes nothing.
"""
import re
import shutil
import sys
from pathlib import Path

ffmpeg = Path(sys.argv[1])
here = Path(__file__).resolve().parent


def edit(path, change):
    text = path.read_text()
    new = change(text)
    if new != text:
        path.write_text(new)
        print(f"edited {path}")


def insert_sorted(text, pattern, line, key):
    """Inserts `line` before the first line matching `pattern` whose
    key(match) sorts after key of the new line; once only."""
    if line in text:
        return text
    new_key = key(re.match(pattern, line))
    lines = text.split("\n")
    for i, existing in enumerate(lines):
        m = re.match(pattern, existing)
        if m and key(m) > new_key:
            lines.insert(i, line)
            return "\n".join(lines)
    raise SystemExit(f"no place found for: {line}")


def configure(text):
    # The option's help text.
    text = insert_sorted(text, r"  --enable-(lib\w+) ",
                         "  --enable-libcvvdp        enable ColorVideoVDP filter via libcvvdp [no]",
                         lambda m: m.group(1))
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
    text = insert_sorted(text, r"enabled (lib\w+) +&& require",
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
