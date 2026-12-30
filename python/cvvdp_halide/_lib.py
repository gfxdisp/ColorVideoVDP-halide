"""The C library (include/cvvdp.h) through ctypes: finding and loading it,
and its structs and functions declared for Python.

Each ctypes Structure below must match its C struct field for field, in the
same order and types: ctypes can't read the header, so a mismatch would give
wrong values, not an error. (The enums are C ints.)
"""

import ctypes
import os
import sys
import warnings

from ._version import __version__

# ---- Finding the library ----------------------------------------------------------

if sys.platform == "win32":
    LIBRARY_NAME = "cvvdp.dll"
    BUILD_FOLDER = "build-win/Release"
elif sys.platform == "darwin":
    LIBRARY_NAME = "libcvvdp.dylib"
    BUILD_FOLDER = "build-macos"
else:
    LIBRARY_NAME = "libcvvdp.so"
    BUILD_FOLDER = "build-linux"

# The environment variable naming the library file, or the folder it's in, for
# development against a build (e.g. build-linux/libcvvdp.so or build-linux),
# used if the package has none.
LIBRARY_VARIABLE = "CVVDP_LIBRARY"


def _load():
    """Loads the library: the one in this package's folder (where a wheel
    puts it), else the file CVVDP_LIBRARY names, or LIBRARY_NAME in the folder
    it names."""
    tried = []
    candidates = [os.path.join(os.path.dirname(os.path.abspath(__file__)), LIBRARY_NAME)]
    variable = os.environ.get(LIBRARY_VARIABLE)
    if variable:
        candidates.append(os.path.join(variable, LIBRARY_NAME) if os.path.isdir(variable)
                          else variable)
    for path in candidates:
        if not os.path.isfile(path):
            tried.append(f"{path} (not found)")
            continue
        folder = os.path.dirname(os.path.abspath(path))
        if sys.platform == "win32":
            # Windows looks for the library's own DLLs (if any) next to it
            # only when told to.
            os.add_dll_directory(folder)
        try:
            return ctypes.CDLL(os.path.abspath(path))
        except OSError as e:
            tried.append(f"{path} ({e})")
    raise ImportError(f"cvvdp_halide: can't load the {LIBRARY_NAME} library. Tried: "
                      + "; ".join(tried) + f". Set {LIBRARY_VARIABLE} to the library or its folder "
                      f"(e.g. {BUILD_FOLDER}/{LIBRARY_NAME} or {BUILD_FOLDER}) to use a build.")


lib = _load()

# ---- Enums (as cvvdp.h numbers them) ----------------------------------------------

# cvvdp_status
OK, AGAIN, END = 0, 1, 2
ERROR_ARGUMENT, ERROR_UNSUPPORTED, ERROR_DEVICE, ERROR_MEMORY, ERROR_STATE, ERROR_PIPELINE = (
    3, 4, 5, 6, 7, 8)
STATUS_NAMES = {OK: "OK", AGAIN: "AGAIN", END: "END", ERROR_ARGUMENT: "ERROR_ARGUMENT",
                ERROR_UNSUPPORTED: "ERROR_UNSUPPORTED", ERROR_DEVICE: "ERROR_DEVICE",
                ERROR_MEMORY: "ERROR_MEMORY", ERROR_STATE: "ERROR_STATE",
                ERROR_PIPELINE: "ERROR_PIPELINE"}

# cvvdp_colour_space (a Y'CbCr video's matrix; also used here for a display's
# primaries, DisplayModel.colorspace), cvvdp_eotf. CVVDP_BT601 (2) is a video
# matrix only, and the arrays Python passes are RGB, so it isn't used here.
BT709, BT2020 = 0, 1
# The primaries' RGB -> XYZ matrices (color_spaces.json's "BT.709" and
# "BT.2020-linear" RGB2X, RGB2Y, RGB2Z), for DisplayModel.colorspace.
RGB2XYZ = {
    BT709: ((0.4124564, 0.3575761, 0.1804375),
            (0.2126729, 0.7151522, 0.0721750),
            (0.0193339, 0.1191920, 0.9503041)),
    BT2020: ((0.6370, 0.1446, 0.1689),
             (0.2627, 0.6780, 0.0593),
             (0.0000, 0.0281, 1.0610)),
}
EOTF_SRGB, EOTF_PQ, EOTF_HLG, EOTF_LINEAR, EOTF_GAMMA = 0, 1, 2, 3, 4

# cvvdp_temp_padding, cvvdp_heatmap_type, cvvdp_resize
PADDING = {None: 0, "replicate": 1, "symmetric": 2}
HEATMAP = {None: 0, "none": 0, "raw": 1, "threshold": 2, "supra-threshold": 3}
RESIZE = {None: 0, "none": 0, "nearest": 1, "bilinear": 2, "bicubic": 3, "area": 4}

# cvvdp_layout, cvvdp_sample_type
YUV420, YUV422, YUV444, RGB = 0, 1, 2, 3
SAMPLES_UINT, SAMPLES_FLOAT = 0, 1

# ---- Structs ----------------------------------------------------------------------


class DisplayModelStruct(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char_p),
        ("max_luminance", ctypes.c_double),
        ("contrast", ctypes.c_double),
        ("E_ambient", ctypes.c_double),
        ("k_refl", ctypes.c_double),
        ("EOTF", ctypes.c_int),
        ("gamma", ctypes.c_double),
        ("exposure", ctypes.c_double),
        ("rgb2xyz", (ctypes.c_double * 3) * 3),
        ("resolution", ctypes.c_int * 2),
        ("viewing_distance_meters", ctypes.c_double),
        ("diagonal_size_inches", ctypes.c_double),
        ("fov_diagonal", ctypes.c_double),
        ("pixels_per_degree", ctypes.c_double),
    ]


class ConfigStruct(ctypes.Structure):
    _fields_ = [
        ("device", ctypes.c_char_p),
        ("version", ctypes.c_char_p),
        ("config_paths", ctypes.POINTER(ctypes.c_char_p)),
        ("display", ctypes.POINTER(DisplayModelStruct)),
        ("temp_padding", ctypes.c_int),
        ("full_screen_resize", ctypes.c_int),
        ("heatmap", ctypes.c_int),
        ("distogram", ctypes.c_int),
        ("display_preview", ctypes.c_int),
    ]


class FormatStruct(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("fps", ctypes.c_double),
        ("layout", ctypes.c_int),
        ("bit_depth", ctypes.c_int),
        ("colour_space", ctypes.c_int),
        ("sample_type", ctypes.c_int),
        ("range", ctypes.c_int),  # cvvdp_range; Y'CbCr only, so 0 (limited) for the RGB arrays
    ]


class FrameStruct(ctypes.Structure):
    _fields_ = [
        ("planes", ctypes.c_void_p * 3),
        ("row_strides", ctypes.c_ssize_t * 3),  # ptrdiff_t
        ("pixel_stride", ctypes.c_ssize_t),
        ("channel_stride", ctypes.c_ssize_t),
    ]


class HeatmapFrameStruct(ctypes.Structure):
    _fields_ = [
        ("frame", ctypes.c_int),
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("rgb", ctypes.POINTER(ctypes.c_ubyte)),
        ("stride", ctypes.c_ssize_t),
    ]


class DistogramStruct(ctypes.Structure):
    _fields_ = [
        ("frames", ctypes.c_int),
        ("channels", ctypes.c_int),
        ("bands", ctypes.c_int),
        ("band_frequencies", ctypes.POINTER(ctypes.c_double)),
        ("q", ctypes.POINTER(ctypes.c_float)),
        ("baseband_weight", ctypes.c_double * 4),
        ("ch_chrom_w", ctypes.c_double),
        ("ch_trans_w", ctypes.c_double),
        ("jod_a", ctypes.c_double),
        ("jod_exp", ctypes.c_double),
    ]


# ---- Functions --------------------------------------------------------------------

_session_p = ctypes.c_void_p  # cvvdp_session * (opaque)
_paths = ctypes.POINTER(ctypes.c_char_p)  # const char *const * (NULL-terminated)


def _declare(name, restype, *argtypes):
    function = getattr(lib, name)
    function.restype = restype
    function.argtypes = list(argtypes)
    return function


last_error = _declare("cvvdp_last_error", ctypes.c_char_p)
last_status = _declare("cvvdp_last_status", ctypes.c_int)
versions = _declare("cvvdp_versions", ctypes.c_char_p)


def _check_library_version():
    """Warns if the library loaded isn't this package's release: e.g. an
    older build that CVVDP_LIBRARY points at, or this package's Python files
    from a source folder on PYTHONPATH with another release's library."""
    try:
        found = _declare("cvvdp_library_version", ctypes.c_char_p)().decode()
        path = _declare("cvvdp_library_path", ctypes.c_char_p)().decode("utf-8", "replace")
    except AttributeError:  # libraries before 0.6.0 don't say
        found, path = "older than 0.6.0", lib._name
    if found != __version__:
        warnings.warn(f"cvvdp_halide {__version__} is using the library of release {found}, "
                      f"from '{path}'. Use the library of the same release: check "
                      f"{LIBRARY_VARIABLE} and PYTHONPATH.", RuntimeWarning, stacklevel=2)


_check_library_version()
displays = _declare("cvvdp_displays", ctypes.c_char_p, _paths)
devices = _declare("cvvdp_devices", ctypes.c_char_p)
display_model_init = _declare("cvvdp_display_model_init", ctypes.c_int,
                              ctypes.POINTER(DisplayModelStruct), ctypes.c_char_p, _paths)
config_init = _declare("cvvdp_config_init", None, ctypes.POINTER(ConfigStruct))
session_open = _declare("cvvdp_session_open", _session_p, ctypes.POINTER(ConfigStruct),
                        ctypes.POINTER(FormatStruct), ctypes.POINTER(FormatStruct))
session_device = _declare("cvvdp_session_device", ctypes.c_char_p, _session_p)
session_info = _declare("cvvdp_session_info", ctypes.c_char_p, _session_p)
push_frame = _declare("cvvdp_push_frame", ctypes.c_int, _session_p,
                      ctypes.POINTER(FrameStruct), ctypes.POINTER(FrameStruct))
session_finish = _declare("cvvdp_session_finish", ctypes.c_double, _session_p)
session_close = _declare("cvvdp_session_close", None, _session_p)
session_frame_q = _declare("cvvdp_session_frame_q", ctypes.c_int, _session_p,
                           ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
                           ctypes.POINTER(ctypes.c_int))
receive_heatmap_frame = _declare("cvvdp_receive_heatmap_frame", ctypes.c_int, _session_p,
                                 ctypes.POINTER(HeatmapFrameStruct))
session_distogram = _declare("cvvdp_session_distogram", ctypes.c_int, _session_p,
                             ctypes.POINTER(DistogramStruct))


def path_list(config_paths):
    """config_paths (None, or a list of files and folders) as the library takes it: a
    NULL-terminated array of UTF-8 strings, or None. Returns (array, the
    encoded strings), which must both be kept while the array is used."""
    if not config_paths:
        return None, []
    if isinstance(config_paths, (str, bytes, os.PathLike)):
        config_paths = [config_paths]
    encoded = [os.fsdecode(p).encode("utf-8") for p in config_paths]
    array = (ctypes.c_char_p * (len(encoded) + 1))(*encoded, None)
    return array, encoded
