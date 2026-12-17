"""The Python interface: Format, DisplayModel, Session and predict().

A Session is one comparison of a test against a reference (the C
API's cvvdp_session): frames are pushed one pair at a time, then finish()
gives the JOD. predict() does a whole comparison of arrays already in
memory. See README.md's Python section.
"""

import ctypes
import math

from . import _arrays
from . import _lib

UINT = _lib.SAMPLES_UINT
FLOAT = _lib.SAMPLES_FLOAT
BT709 = _lib.BT709
BT2020 = _lib.BT2020
EOTF_SRGB = _lib.EOTF_SRGB
EOTF_PQ = _lib.EOTF_PQ
EOTF_HLG = _lib.EOTF_HLG
EOTF_LINEAR = _lib.EOTF_LINEAR
EOTF_GAMMA = _lib.EOTF_GAMMA


class CvvdpError(RuntimeError):
    """An error from the library. `status` is the C API's cvvdp_status
    name, e.g. "ERROR_ARGUMENT"."""

    def __init__(self, message, status):
        super().__init__(message)
        self.status = status


def _raise_last_error(default_status=_lib.ERROR_ARGUMENT):
    status = _lib.last_status() or default_status
    message = (_lib.last_error() or b"").decode("utf-8", "replace")
    raise CvvdpError(message or "the library call failed", _lib.STATUS_NAMES.get(status, status))


def _check(status):
    if status != _lib.OK:
        _raise_last_error(status)


def versions():
    """The versions the library computes: ["0.5.8", "0.6.0"], the default first."""
    return _lib.versions().decode().split()


def displays(config_paths=None):
    """The names of the display models: the library's, and those in
    config_paths' folders (see DisplayModel)."""
    paths, keep = _lib.path_list(config_paths)
    names = _lib.displays(paths)
    if _lib.last_status() != _lib.OK:
        _raise_last_error()
    return names.decode().split()


def devices():
    """The devices this machine can run on, e.g. ["cpu", "cuda:0"]."""
    return _lib.devices().decode().split()


# ---- Display models -----------------------------------------------------------------


class DisplayModel:
    """A display and how far away it's seen from: the C API's
    cvvdp_display_model, with the same field names (the official's
    display_models.json names).

        d = DisplayModel("standard_hdr_pq")          # read from the JSON files
        d.max_luminance = 4000                        # then change any field

    config_paths: files and folders where display_models.json and
    color_spaces.json are looked for before the library's, as pycvvdp's
    config_paths (also the CVVDP_PATH environment variable), to add displays
    or replace ones of the same name. Every file found is read (pycvvdp reads
    only the first), so your own file can hold just your displays.

    Fields: name, max_luminance, contrast, E_ambient, k_refl, EOTF (EOTF_SRGB,
    EOTF_PQ, EOTF_HLG, EOTF_LINEAR, EOTF_GAMMA), gamma, exposure (multiplies
    the linear colour; 1: none), rgb2xyz (the primaries: linear RGB -> XYZ,
    3 rows X, Y, Z, as color_spaces.json's RGB2X, RGB2Y, RGB2Z), resolution
    (width, height), viewing_distance_meters, diagonal_size_inches,
    fov_diagonal, pixels_per_degree.

    colorspace is a shortcut for rgb2xyz: setting it to BT709 or BT2020 sets
    those primaries; reading it gives BT709, BT2020, or None for other
    primaries (e.g. a display in Display P3).
    """

    _FIELDS = [name for name, _ in _lib.DisplayModelStruct._fields_]
    _EXTRA = ["colorspace"]

    def __init__(self, name="standard_4k", config_paths=None):
        struct = _lib.DisplayModelStruct()
        paths, keep = _lib.path_list(config_paths)
        _check(_lib.display_model_init(ctypes.byref(struct), name.encode("utf-8"), paths))
        object.__setattr__(self, "_struct", struct)
        # The name's bytes, if changed here (the struct only points to them).
        object.__setattr__(self, "_name", None)

    def __getattr__(self, field):
        if field == "colorspace":
            for space, matrix in _lib.RGB2XYZ.items():
                if self.rgb2xyz == matrix:
                    return space
            return None
        if field not in DisplayModel._FIELDS:
            raise AttributeError(f"DisplayModel has no field '{field}'")
        value = getattr(self._struct, field)
        if field == "name":
            return value.decode("utf-8") if value is not None else None
        if field == "resolution":
            return (value[0], value[1])
        if field == "rgb2xyz":
            return tuple(tuple(row) for row in value)
        return value

    def __setattr__(self, field, value):
        if field == "colorspace":
            if value not in _lib.RGB2XYZ:
                raise ValueError(f"colorspace {value!r}: BT709 or BT2020 (other primaries: set "
                                 "rgb2xyz)")
            field, value = "rgb2xyz", _lib.RGB2XYZ[value]
        if field not in DisplayModel._FIELDS:
            raise AttributeError(f"DisplayModel has no field '{field}'")
        if field == "name":
            encoded = str(value).encode("utf-8")
            object.__setattr__(self, "_name", encoded)
            self._struct.name = encoded
        elif field == "resolution":
            width, height = value
            self._struct.resolution[0] = int(width)
            self._struct.resolution[1] = int(height)
        elif field == "rgb2xyz":
            rows = [[float(v) for v in row] for row in value]
            if len(rows) != 3 or any(len(row) != 3 for row in rows):
                raise ValueError("rgb2xyz: 3 rows of 3 numbers (X, Y, Z)")
            for r in range(3):
                for c in range(3):
                    self._struct.rgb2xyz[r][c] = rows[r][c]
        else:
            setattr(self._struct, field, value)

    def __repr__(self):
        fields = ", ".join(f"{f}={getattr(self, f)!r}" for f in DisplayModel._FIELDS)
        return f"DisplayModel({fields})"


# ---- Formats --------------------------------------------------------------------------


class Format:
    """What one side's frames look like: every field must be given.

    dims: what each dimension of the arrays is, e.g. "HWC" (numpy/Pillow
        images), "CHW" (torch), or with F for predict()'s whole videos, e.g.
        "FHWC". Letters: H height, W width, C colour channel (3: R, G, B),
        F frame.
    width, height: the frames' size in pixels.
    sample_type: UINT (display-encoded integers, full range) or FLOAT
        (display-encoded 0 to 1, or for a display whose EOTF is linear,
        linear values in cd/m^2).
    bit_depth: UINT 8 or 16; FLOAT 16 or 32.
    """

    def __init__(self, dims, width, height, sample_type, bit_depth):
        dims = str(dims).upper()
        for letter in dims:
            if letter not in "HWCF":
                raise ValueError(f"dims '{dims}': unknown dimension '{letter}' (H, W, C or F)")
        if len(set(dims)) != len(dims):
            raise ValueError(f"dims '{dims}' names a dimension twice")
        for needed in "HWC":
            if needed not in dims:
                raise ValueError(f"dims '{dims}' has no {needed} (frames need H, W and C)")
        if sample_type not in (UINT, FLOAT):
            raise ValueError("sample_type must be UINT or FLOAT")
        allowed = (8, 16) if sample_type == UINT else (16, 32)
        if bit_depth not in allowed:
            raise ValueError(f"bit_depth {bit_depth}: {'UINT' if sample_type == UINT else 'FLOAT'} "
                             f"takes {allowed[0]} or {allowed[1]}")
        self.dims = dims
        self.width = int(width)
        self.height = int(height)
        self.sample_type = sample_type
        self.bit_depth = int(bit_depth)

    def __repr__(self):
        kind = "UINT" if self.sample_type == UINT else "FLOAT"
        return (f"Format(dims={self.dims!r}, width={self.width}, height={self.height}, "
                f"sample_type={kind}, bit_depth={self.bit_depth})")

    def _struct(self, fps):
        return _lib.FormatStruct(self.width, self.height, float(fps), _lib.RGB, self.bit_depth,
                                 _lib.BT709, self.sample_type)

    def _type_name(self):
        return f"{'float' if self.sample_type == FLOAT else 'uint'}{self.bit_depth}"


def _frame_struct(view, fmt, dims, frame_offset, what):
    """The C frame for one frame of `view` (its dimensions named by `dims`),
    `frame_offset` bytes from its start, checked against `fmt`."""
    if (view.sample_type, view.bits) != (fmt.sample_type, fmt.bit_depth):
        raise TypeError(f"{what} is {view.type_name()}, but its format says {fmt._type_name()}")
    size = dict(zip(dims, view.shape))
    stride = dict(zip(dims, view.strides))
    if size["W"] != fmt.width or size["H"] != fmt.height:
        raise ValueError(f"{what} is {size['W']}x{size['H']}, but its format says "
                         f"{fmt.width}x{fmt.height}")
    if size["C"] != 3:
        raise ValueError(f"{what} has {size['C']} colour channels: frames must be RGB (3)")
    # An array repeated without copying (np.broadcast_to, torch's expand) has
    # stride 0, which the C API takes to mean "interleaved".
    if stride["C"] == 0 or (stride["W"] == 0 and size["W"] > 1):
        raise ValueError(f"{what} repeats the same memory along a dimension (a stride of 0, as "
                         "np.broadcast_to or torch's expand give): copy it first (.copy() or "
                         ".clone(memory_format=torch.contiguous_format))")
    frame = _lib.FrameStruct()
    frame.planes[0] = view.address + frame_offset
    frame.row_strides[0] = stride["H"]
    frame.pixel_stride = stride["W"]
    frame.channel_stride = stride["C"]
    return frame


class HeatmapFrame:
    """One heatmap frame: `rgb`, height x width x 3 bytes (8-bit RGB,
    interleaved, rows packed); `frame`, which frame it's for (from 0).
    With numpy: np.frombuffer(h.rgb, np.uint8).reshape(h.shape)."""

    def __init__(self, frame, width, height, rgb):
        self.frame = frame
        self.width = width
        self.height = height
        self.rgb = rgb

    @property
    def shape(self):
        return (self.height, self.width, 3)

    def __repr__(self):
        return f"HeatmapFrame(frame={self.frame}, {self.width}x{self.height})"


# ---- The session --------------------------------------------------------------------


class Session:
    """One comparison of a test against a reference: push frame pairs in
    order, then finish() for the JOD.

        session = Session(test_format, ref_format, fps=30, display="standard_4k")
        for t, r in pairs:
            heatmaps = session.push(t, r)   # the heatmap frames now ready (if any)
        jod, stats = session.finish()
        session.close()                     # or use `with Session(...) as session:`

    test_format, ref_format: Format objects (they may differ in dims and
        sample type, and with full_screen_resize in size). Each push's frames have no F.
    fps: frames per second; 0 for an image (one pair).
    display: a display name (read with config_paths) or a DisplayModel.
    version: "0.5.8" (default) or "0.6.0". Its parameters are read from
        pycvvdp's cvvdp_parameters.json (0.6.0, which config_paths can
        replace) or cvvdp_parameters-0_5_8.json, next to the library.
    device: "auto" (default: a GPU if there is one), "cpu", "cuda",
        "cuda:N", "metal", "vulkan", "opencl" or "opencl:N". Images always
        run on the CPU.
    heatmap: None, "raw", "threshold" or "supra-threshold".
    temporal_padding: None (the version's), "replicate" or "symmetric".
    full_screen_resize: None, or "nearest", "bilinear", "bicubic", "area":
        frames are scaled to the display's resolution (--full-screen-resize), so test
        and reference can have different sizes.
    config_paths: files and folders where the display files (for a display
        name) and 0.6.0's cvvdp_parameters.json are looked for first, as
        pycvvdp's config_paths (see DisplayModel).
    """

    def __init__(self, test_format, ref_format, fps=0, display="standard_4k", version=None,
                 device="auto", heatmap=None, temporal_padding=None,
                 full_screen_resize=None, config_paths=None):
        self._handle = None
        if not isinstance(test_format, Format) or not isinstance(ref_format, Format):
            raise TypeError("test_format and ref_format must be Format objects")
        for fmt, side in ((test_format, "test"), (ref_format, "reference")):
            if "F" in fmt.dims:
                raise ValueError(f"the {side} format's dims '{fmt.dims}' have F: push() takes one "
                                 "frame at a time (predict() takes whole videos)")
        if heatmap not in _lib.HEATMAP:
            raise ValueError(f"heatmap {heatmap!r}: None, 'raw', 'threshold' or 'supra-threshold'")
        if temporal_padding not in _lib.PADDING:
            raise ValueError(f"temporal_padding {temporal_padding!r}: None, 'replicate' or "
                             "'symmetric'")
        if full_screen_resize not in _lib.RESIZE:
            raise ValueError(f"full_screen_resize {full_screen_resize!r}: None, 'nearest', "
                             "'bilinear', 'bicubic' or 'area'")
        self.test_format = test_format
        self.ref_format = ref_format
        self.fps = float(fps)
        self._heatmap = _lib.HEATMAP[heatmap] != 0
        self.display = display if isinstance(display, DisplayModel) else DisplayModel(
            display, config_paths)

        # The size compared at, for stats.
        if full_screen_resize is None:
            self._size = (test_format.width, test_format.height)
        else:
            self._size = tuple(self.display._struct.resolution)

        config = _lib.ConfigStruct()
        _lib.config_init(ctypes.byref(config))
        config.device = device.encode("utf-8")
        if version is not None:
            config.version = str(version).encode("utf-8")
        config.display = ctypes.pointer(self.display._struct)
        # Kept until the session is open (the library reads them then).
        paths, keep_paths = _lib.path_list(config_paths)
        config.config_paths = paths
        config.temporal_padding = _lib.PADDING[temporal_padding]
        config.full_screen_resize = _lib.RESIZE[full_screen_resize]
        config.heatmap = _lib.HEATMAP[heatmap]
        config.distogram = 1  # for stats' Q_per_ch and rho_band
        test = test_format._struct(self.fps)
        ref = ref_format._struct(self.fps)
        handle = _lib.session_open(ctypes.byref(config), ctypes.byref(test), ctypes.byref(ref))
        if not handle:
            _raise_last_error()
        self._handle = handle

    # ---- Information ----

    @property
    def device(self):
        """The device the session runs on, e.g. "cuda:0" or "cpu"."""
        return _lib.session_device(self._open()).decode()

    @property
    def info(self):
        """The model line and settings, as the program prints them."""
        return _lib.session_info(self._open()).decode()

    # ---- Frames ----

    def push(self, test, ref):
        """Scores the next frame pair (numpy arrays, torch tensors, or
        anything with __array_interface__; laid out as the formats' dims
        say). The library copies what it needs, so the arrays can be reused
        once this returns. Returns the heatmap frames that are now ready, as
        a list of HeatmapFrame (empty without a heatmap)."""
        session = self._open()
        test_view = _arrays.describe(test, "the test frame")
        ref_view = _arrays.describe(ref, "the reference frame")
        for view, fmt, what in ((test_view, self.test_format, "the test frame"),
                                (ref_view, self.ref_format, "the reference frame")):
            if len(view.shape) != len(fmt.dims):
                raise ValueError(f"{what} has {len(view.shape)} dimensions, but its format's dims "
                                 f"are '{fmt.dims}'")
        test_frame = _frame_struct(test_view, self.test_format, self.test_format.dims, 0,
                                   "the test frame")
        ref_frame = _frame_struct(ref_view, self.ref_format, self.ref_format.dims, 0,
                                  "the reference frame")
        _check(_lib.push_frame(session, ctypes.byref(test_frame), ctypes.byref(ref_frame)))
        return self._receive_heatmaps()

    def finish(self):
        """Scores what's left and returns (jod, stats). jod is a float.
        stats (plain lists; np.asarray works on them):
            Q_per_ch        [channel][frame][band]: each frame's quality per
                            channel (A-sustained, RG, YV, A-transient; no
                            transient for an image) and spatial band
            rho_band        each band's peak frequency, cycles/degree
            frame_q         each frame's quality Q, before pooling
            frames_per_second, width, height, N_frames
                            what was compared (with full_screen_resize, width
                            and height are the display's resolution)
            heatmap         (with a heatmap) the heatmap frames not already
                            returned by push(): a list of HeatmapFrame
        """
        session = self._open()
        jod = _lib.session_finish(session)
        if math.isnan(jod):
            _raise_last_error(_lib.ERROR_STATE)
        stats = self._stats()
        if self._heatmap:
            stats["heatmap"] = self._receive_heatmaps()
        return float(jod), stats

    def close(self):
        """Frees the session (on a GPU, the last one to close gives the GPU
        memory back). Safe to call more than once."""
        if self._handle:
            _lib.session_close(self._handle)
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ---- Internals ----

    def _open(self):
        if not self._handle:
            raise CvvdpError("the session is closed", "ERROR_STATE")
        return self._handle

    def _receive_heatmaps(self):
        frames = []
        if not self._heatmap:
            return frames
        heatmap = _lib.HeatmapFrameStruct()
        while True:
            status = _lib.receive_heatmap_frame(self._handle, ctypes.byref(heatmap))
            if status in (_lib.AGAIN, _lib.END):
                return frames
            _check(status)
            # Copied: the library's frame is only valid until the next call.
            row = heatmap.width * 3
            data = ctypes.string_at(heatmap.rgb, heatmap.stride * (heatmap.height - 1) + row)
            if heatmap.stride != row:
                data = b"".join(data[y * heatmap.stride:y * heatmap.stride + row]
                                for y in range(heatmap.height))
            frames.append(HeatmapFrame(heatmap.frame, heatmap.width, heatmap.height, data))

    def _stats(self):
        q = ctypes.POINTER(ctypes.c_float)()
        count = ctypes.c_int()
        _check(_lib.session_frame_q(self._handle, ctypes.byref(q), ctypes.byref(count)))
        frame_q = [q[i] for i in range(count.value)]
        d = _lib.DistogramStruct()
        _check(_lib.session_distogram(self._handle, ctypes.byref(d)))
        # The library's order is [frame][channel][band]; the official's
        # Q_per_ch is [channel][frame][band].
        q_per_ch = [[[d.q[(f * d.channels + c) * d.bands + b] for b in range(d.bands)]
                     for f in range(d.frames)] for c in range(d.channels)]
        return {
            "Q_per_ch": q_per_ch,
            "rho_band": [d.band_frequencies[b] for b in range(d.bands)],
            "frame_q": frame_q,
            "frames_per_second": self.fps,
            "width": self._size[0],
            "height": self._size[1],
            "N_frames": d.frames,
        }


# ---- Whole videos in memory -----------------------------------------------------------


def predict(test, ref, test_format, ref_format, fps=0, **options):
    """Compares a whole test video (or image) against a reference, both in
    memory, and returns (jod, stats) as Session.finish() does, with every
    heatmap frame in stats["heatmap"] when a heatmap is asked for.

    test, ref: numpy arrays or torch tensors (any mix), laid out as their
        Formats' dims say: with F for several frames (e.g. "FHWC"), or
        without for one image (e.g. "HWC"). Both must have the same number of
        frames.
    fps: frames per second; 0 (the default) for an image.
    options: as Session's (display, version, device, heatmap, temporal_padding,
        full_screen_resize, config_paths).
    """
    test_view = _arrays.describe(test, "test")
    ref_view = _arrays.describe(ref, "ref")
    counts = []
    for view, fmt, what in ((test_view, test_format, "test"), (ref_view, ref_format, "ref")):
        if not isinstance(fmt, Format):
            raise TypeError("test_format and ref_format must be Format objects")
        if len(view.shape) != len(fmt.dims):
            raise ValueError(f"{what} has {len(view.shape)} dimensions, but its format's dims are "
                             f"'{fmt.dims}'")
        counts.append(dict(zip(fmt.dims, view.shape)).get("F", 1))
    if counts[0] != counts[1]:
        raise ValueError(f"test has {counts[0]} frames but ref has {counts[1]}")
    if counts[0] == 0:
        raise ValueError("there are no frames")

    def frame_format(fmt):
        # The same, one frame at a time.
        return Format(fmt.dims.replace("F", ""), fmt.width, fmt.height, fmt.sample_type,
                      fmt.bit_depth)

    heatmaps = []
    with Session(frame_format(test_format), frame_format(ref_format), fps=fps,
                 **options) as session:
        for f in range(counts[0]):
            frames = []
            for view, fmt, what in ((test_view, test_format, "test"),
                                    (ref_view, ref_format, "ref")):
                offset = f * dict(zip(fmt.dims, view.strides)).get("F", 0)
                frames.append(_frame_struct(view, fmt, fmt.dims, offset, f"{what} frame {f}"))
            _check(_lib.push_frame(session._handle, ctypes.byref(frames[0]),
                                   ctypes.byref(frames[1])))
            heatmaps += session._receive_heatmaps()
        jod, stats = session.finish()
    if "heatmap" in stats:
        stats["heatmap"] = heatmaps + stats["heatmap"]
    return jod, stats
