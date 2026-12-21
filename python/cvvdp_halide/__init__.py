"""cvvdp_halide: ColorVideoVDP, the Halide version, from Python.

    import cvvdp_halide as cvh

    # Whole images or videos in memory (numpy arrays or torch tensors):
    fmt = cvh.Format("HWC", 1920, 1080, cvh.UINT, 8)
    jod, stats = cvh.predict(test, ref, fmt, fmt, display="standard_4k")

    # Streaming, one frame pair at a time:
    with cvh.Session(fmt, fmt, fps=30) as session:
        for t, r in pairs:
            session.push(t, r)
        jod, stats = session.finish()

    # Files, through the cvvdp-halide program (on the PATH), started once:
    with cvh.CLISession() as session:
        jod = session.predict("test.mp4", "ref.mp4", display="standard_fhd")
    jod = cvh.predict_files("test.mp4", "ref.mp4")   # the same, on a shared session

Needs no other package: numpy and torch arrays are read through their own
memory descriptions. The library (cvvdp.dll, libcvvdp.so or libcvvdp.dylib)
is loaded from this package's folder, or from the file (or the folder with
it) that the CVVDP_LIBRARY environment variable names.
"""

from .metric import (BT709, BT2020, EOTF_GAMMA, EOTF_HLG, EOTF_LINEAR, EOTF_PQ, EOTF_SRGB, FLOAT,
                     UINT, CvvdpError, DisplayModel, Format, HeatmapFrame, Session, devices,
                     displays, predict, versions)
from .cli_metric import CLISession, predict_files

__all__ = [
    "Session", "CLISession", "predict", "predict_files", "Format", "DisplayModel", "HeatmapFrame", "CvvdpError",
    "versions", "displays", "devices",
    "UINT", "FLOAT", "BT709", "BT2020",
    "EOTF_SRGB", "EOTF_PQ", "EOTF_HLG", "EOTF_LINEAR", "EOTF_GAMMA",
]
