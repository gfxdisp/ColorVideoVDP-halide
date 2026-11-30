"""cvvdp_halide: ColorVideoVDP, the Halide version, from Python.

    import cvvdp_halide as cv

    # Whole images or videos in memory (numpy arrays or torch tensors):
    fmt = cv.Format("HWC", 1920, 1080, cv.UINT, 8)
    jod, stats = cv.predict(test, ref, fmt, fmt, display="standard_4k")

    # Streaming, one frame pair at a time:
    with cv.Session(fmt, fmt, fps=30) as session:
        for t, r in pairs:
            session.push(t, r)
        jod, stats = session.finish()

Needs no other package: numpy and torch arrays are read through their own
memory descriptions. The library (cvvdp.dll, libcvvdp.so or libcvvdp.dylib)
is loaded from this package's folder, or from the file the CVVDP_LIBRARY
environment variable names.
"""

from .metric import (BT709, BT2020, EOTF_GAMMA, EOTF_HLG, EOTF_LINEAR, EOTF_PQ, EOTF_SRGB, FLOAT,
                     UINT, CvvdpError, DisplayModel, Format, HeatmapFrame, Session, devices,
                     displays, predict, versions)

__all__ = [
    "Session", "predict", "Format", "DisplayModel", "HeatmapFrame", "CvvdpError",
    "versions", "displays", "devices",
    "UINT", "FLOAT", "BT709", "BT2020",
    "EOTF_SRGB", "EOTF_PQ", "EOTF_HLG", "EOTF_LINEAR", "EOTF_GAMMA",
]
