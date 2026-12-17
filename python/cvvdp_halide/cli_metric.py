"""CLISession and predict_files(): ColorVideoVDP through the cvvdp-halide
program, in interactive mode.

    with CLISession() as session:
        jod = session.predict("test.mp4", "ref.mp4", display="standard_fhd")

    jod = predict_files("test.mp4", "ref.mp4", display="standard_fhd")

One `cvvdp-halide --interactive` process is started and kept running, so it
starts up (and sets up the GPU) only once; each predict() sends it one
command line and reads back the JOD. The program must be on the PATH (or
pass its path). Unlike Session, it takes file names, not arrays.
predict_files() is the same predict() on one session shared by every call:
started by the first, and ended when Python exits.

The protocol: each command line is answered with what the program prints
(here only the JOD, as every line has --quiet), then "#done <exit code>" on
stdout. stderr is merged into stdout, so errors and warnings come before
that line.
"""

import atexit
import re
import shutil
import subprocess
import threading
import warnings

from .metric import CvvdpError

_DONE = "#done "
_NUMBER = re.compile(r"-?\d+(\.\d+)?")


def _quote(arg):
    """One argument as cvvdp-halide's line splitter reads it (as Python's
    shlex): in double quotes, with \\ and " escaped, so Windows paths stay as
    they are."""
    arg = str(arg)
    if "\n" in arg or "\r" in arg:
        raise ValueError(f"an argument can't contain a line break: {arg!r}")
    return '"' + arg.replace("\\", "\\\\").replace('"', '\\"') + '"'


class CLISession:
    """A running `cvvdp-halide --interactive`, scoring a pair of files per
    predict() call.

        session = CLISession()               # or CLISession("path/to/cvvdp-halide")
        jod = session.predict("test.png", "ref.png", display="standard_4k")
        session.close()                      # or use `with CLISession() as session:`

    Raises CvvdpError if the program isn't found.
    """

    def __init__(self, executable="cvvdp-halide"):
        self._process = None
        path = shutil.which(executable)
        if path is None:
            raise CvvdpError(f"'{executable}' was not found on the PATH", "ERROR_ARGUMENT")
        self.executable = path
        self._process = subprocess.Popen(
            [path, "--interactive"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1)

    def predict(self, test, ref, *, metric=None, display=None, config_paths=None,
                pix_per_deg=None, device=None, fps=None, temp_padding=None,
                temp_resample=None, full_screen_resize=None, frames=None, heatmap=None,
                distogram=False, output_dir=None, frame_q=None, result=None):
        """Compares the test file with the reference file and returns the
        JOD (a float; 10 means no visible difference).

        The keyword arguments are the program's options (README.md, "All
        options"), named without the dashes and with _ for -; None (or
        False) leaves an option out:
            metric              "0.5.8" or "0.6.0"            (--metric)
            display             a display name                (--display)
            config_paths        a folder, or a list of them   (--config-paths)
            pix_per_deg         a number                      (--pix-per-deg)
            device              "auto", "cpu", "cuda", "cuda:N", "metal", "vulkan",
                                "opencl", "opencl:N"
            fps                 a number                      (--fps)
            temp_padding        "replicate" or "symmetric"    (--temp-padding)
            temp_resample       True, or the highest common fps (--temp-resample)
            full_screen_resize  "bilinear", "bicubic", "nearest" or "area"
            frames              e.g. "0:2:20"                 (--frames)
            heatmap             "raw", "threshold" or "supra-threshold"
            distogram           True to save the distogram data (--distogram)
            output_dir          where heatmaps and distograms go (--output-dir)
            frame_q             a file for each frame's quality (--frame-q)
            result              a CSV file for the JOD        (--result)

        Raises CvvdpError with the program's error message if it fails.
        """
        if self._process is None:
            raise CvvdpError("the session is closed", "ERROR_STATE")
        args = ["--test", test, "--ref", ref]
        values = {"metric": metric, "display": display, "pix-per-deg": pix_per_deg,
                  "device": device, "fps": fps, "temp-padding": temp_padding,
                  "full-screen-resize": full_screen_resize, "frames": frames,
                  "heatmap": heatmap, "output-dir": output_dir, "frame-q": frame_q,
                  "result": result}
        for name, value in values.items():
            if value is not None:
                args += [f"--{name}", value]
        if config_paths is not None:
            if isinstance(config_paths, (str, bytes)) or not hasattr(config_paths, "__iter__"):
                config_paths = [config_paths]
            args += ["--config-paths", *config_paths]
        if temp_resample is True:
            args.append("--temp-resample")
        elif temp_resample not in (None, False):
            args += ["--temp-resample", temp_resample]
        if distogram:
            args.append("--distogram")
        args.append("--quiet")

        code, lines = self._run(" ".join(_quote(a) for a in args))
        for line in lines:
            if line.startswith("warning:"):
                warnings.warn(line[len("warning:"):].strip(), stacklevel=2)
        if code != 0:
            errors = [line[len("error:"):].strip() for line in lines if line.startswith("error:")]
            message = "\n".join(errors) or "\n".join(lines) or f"cvvdp-halide failed ({code})"
            raise CvvdpError(message, "ERROR_ARGUMENT" if code == 2 else "ERROR_PIPELINE")
        numbers = [line for line in lines if _NUMBER.fullmatch(line)]
        if not numbers:
            raise CvvdpError("cvvdp-halide printed no JOD: " + "\n".join(lines),
                             "ERROR_PIPELINE")
        return float(numbers[-1])

    def close(self):
        """Ends the program. Safe to call more than once."""
        process, self._process = self._process, None
        if process is None:
            return
        try:
            process.stdin.close()
        except OSError:
            pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        process.stdout.close()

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

    def _run(self, line):
        """Sends one command line; returns (its exit code, the lines printed
        before "#done", stripped and without empty ones)."""
        process = self._process
        try:
            process.stdin.write(line + "\n")
            process.stdin.flush()
        except OSError:
            pass  # it has exited: reading below reports it
        lines = []
        for out in process.stdout:
            out = out.strip()
            if out.startswith(_DONE):
                return int(out[len(_DONE):]), lines
            if out:
                lines.append(out)
        # The output ended without "#done": the program has stopped.
        code = process.wait()
        self.close()
        raise CvvdpError(f"cvvdp-halide stopped (exit code {code})"
                         + (": " + "\n".join(lines) if lines else ""), "ERROR_STATE")


# ---- One shared session -----------------------------------------------------------------

_shared = None
_shared_lock = threading.Lock()


def predict_files(test, ref, **options):
    """Compares the test file with the reference file and returns the JOD,
    as CLISession.predict() (the same keyword arguments), on one
    `cvvdp-halide --interactive` shared by every call: started by the first
    call, so later ones don't start the program (or set up the GPU) again,
    and ended when Python exits. If the program stops (e.g. it crashed), the
    next call starts a new one. For control over when it starts and ends,
    use a CLISession.

        jod = predict_files("test.mp4", "ref.mp4", display="standard_fhd")

    Raises CvvdpError if the program isn't on the PATH or fails.
    """
    global _shared
    with _shared_lock:
        if _shared is None or _shared._process is None:
            _shared = CLISession()
        return _shared.predict(test, ref, **options)


def _close_shared():
    """Ends the shared session's program (at exit)."""
    with _shared_lock:
        if _shared is not None:
            _shared.close()


atexit.register(_close_shared)
