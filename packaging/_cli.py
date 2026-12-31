import os, subprocess, sys

def main():
    name = "cvvdp-halide.exe" if os.name == "nt" else "cvvdp-halide"
    exe = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
    if os.name == "nt":
        sys.exit(subprocess.call([exe] + sys.argv[1:]))
    # Linux and macOS: become the program, so a crash shows in the shell
    # ("Segmentation fault", "Illegal instruction") instead of a silent exit.
    os.execv(exe, [exe] + sys.argv[1:])
