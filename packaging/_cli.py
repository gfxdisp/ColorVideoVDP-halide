import os, subprocess, sys

def main():
    name = "cvvdp-halide.exe" if os.name == "nt" else "cvvdp-halide"
    exe = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
    sys.exit(subprocess.call([exe] + sys.argv[1:]))
