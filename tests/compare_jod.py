"""Check JOD scores (stages 1-9) against the official PyTorch ColorVideoVDP.

For each case, this runs cvvdp-halide on a test/reference pair with
--frame-q, so it gets the JOD score and every frame's Q, and compares them
with the official code. Images have one Q, before image_int. A case passes
when its JOD is within --jod-tolerance of the official JOD; the largest
per-frame Q difference is printed but doesn't decide pass/fail.

The official code: both versions are checked against pycvvdp's dev_0_6_0
branch (0.5.8: its cvvdp_0_5_8; 0.6.0: its cvvdp), installed into
test_data/official/dev_0_6_0 by tests/install_official.py; see run_official.py
for 0.5.8's temporal padding. (Before 13 Dec 2026: our 0.5.6 against the
official 0.5.7, and 0.6.0 against the
official dev_0_6_0 branch, both installed into test_data/official/ by
tests/install_official.py. The 0.5.7 there is the official main branch, not
the release on PyPI: main has the fix for the release's pyramid right-edge
bug (see compare_pyramid.py), as the 0.6.0 branch does, so neither is
patched. Each case runs in its own process (tests/run_official.py) with that
version's folder on PYTHONPATH, since both are the package pycvvdp. Each uses
its own parameters and temporal padding (0.5.7 replicate, 0.6.0 symmetric).
Videos are read with the official video_source_file (FFmpeg), so the official
decodes them its own way; it needs ffmpeg/ffprobe (--ffmpeg-dir).

The official results are cached in test_results.json in the project folder:
for each case (by name) its JOD, every frame's Q, and its files' names and
sizes, so the official code only runs once per case and reruns when a file
changes; --refresh-official reruns it. (Not the files' dates: a clone or copy
of the project, e.g. on another machine, gives every file a new date.)

The cases:
  The test plan: every combination of
      version          0.5.8, 0.6.0
      dynamic range    SDR, HDR (PQ)
      kind             image, video
      frame rate       30, 120 fps (videos; 120 for now, the plan says 240)
      size             720x1280 (portrait), 3840x2160 (landscape)
      display (ppd)    SDR: standard_fhd (37.8 ppd), sdr_4k_30 (60.5)
                       HDR: standard_hdr_pq (75.4), lg_oled_2026_hdr_pq (102.6)
      spatial padding  symmetric only (ours and 0.5.7 have only symmetric;
                       official 0.6.0 also has zero and valid)
  32 video and 16 image cases. Each test/reference pair is a folder in
  test_media/ holding test.<ext> and ref.<ext>:
      test_media/<sdr|hdr>_<W>x<H>/               images (.png)
      test_media/<sdr|hdr>_<W>x<H>_<fps>fps/      videos (.mp4, .mkv, ...)
  Cases whose files are missing are listed as skipped.
  Chroma upsampling cases (chroma_upsampling-*): test_media/chroma_upsampling/,
  an 8-bit 4:2:0 H.264 pair (the plan's SDR videos are 4:4:4), both versions.
  Command-line cases (cli-*): the official run_cvvdp.py options our program
  copies, each given to both programs, both versions: --full-screen-resize
  (4 filters, up- and downscaling), --temp-resample (30 vs 60 fps,
  test_media/command_line/temp_resample), --temp-padding, --pix-per-deg,
  --fps, --frames (a first:step:last range on the PNG sequences in
  test_media/sequences/); some of them again through interactive mode (-i, all
  in one process); and several -t/-r at once with --result and --quiet
  (checked against the official result for each pair). And a test and a
  reference of different sizes with --full-screen-resize (4 filters), clips
  made from the chroma upsampling pair with ffmpeg.
  Edge cases (edge-*): test_media/edge_cases/: a 1-frame video, a 4-frame one
  (shorter than the temporal filter), 720x5 and 5x1280 images and videos;
  both versions on standard_fhd and sdr_4k_30 (~38 and ~60 ppd). Cases our
  program doesn't support yet (the 1-frame video) are skipped while it says so.

Usage:
    python tests/compare_jod.py build-win/Release/cvvdp-halide.exe
    python tests/compare_jod.py <exe> --only "image-sdr"    # cases matching a regex
    python tests/compare_jod.py <exe> --list                # just list the cases
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
OFFICIAL_DIR = REPO / "test_data" / "official"
# Our version -> (official folder in OFFICIAL_DIR, patch its pyramid edge bug).
OFFICIAL = {"0.5.8": ("dev_0_6_0", False), "0.6.0": ("dev_0_6_0", False)}
# ffmpeg and ffprobe, with the DLLs they need, for the official video reader
# (copied there by hand; any FFmpeg build works, e.g. conda's Library/bin).
DEFAULT_FFMPEG_DIR = REPO / "test_data" / "ffmpeg"

# ---- The cases -----------------------------------------------------------------

VERSIONS = ["0.5.8", "0.6.0"]
# Two displays per dynamic range, with different ppds (all existing models).
DISPLAYS = {"sdr": ["standard_fhd", "sdr_4k_30"],
            "hdr": ["standard_hdr_pq", "lg_oled_2026_hdr_pq"]}
FRAME_RATES = [30, 120]  # 120 for now: the official code needs >8 GB GPU memory at 4K 240 fps
SIZES = [(720, 1280), (3840, 2160)]
TEST_MEDIA = REPO / "test_media"
IMAGE_EXTENSIONS = [".png"]
VIDEO_EXTENSIONS = [".mp4", ".mkv", ".mov", ".avi", ".webm", ".y4m"]

# Chroma upsampling: an 8-bit 4:2:0 H.264 pair (1280x720, 25 fps), the only
# 8-bit 4:2:0 one (the plan's SDR videos are 4:4:4; its HDR ones are 10-bit
# 4:2:0). Both versions, on standard_4k.
CHROMA_FOLDER = "chroma_upsampling"
CHROMA_DISPLAY = "standard_4k"


def find_file(folder, stem, extensions):
    """folder/stem.<ext> for the first extension that exists."""
    for extension in extensions:
        path = folder / (stem + extension)
        if path.exists():
            return path
    return folder / (stem + extensions[0])  # missing: reported as skipped


def pair_case(name, folder_name, extensions, version, display):
    folder = TEST_MEDIA / folder_name
    return {"name": name, "test": find_file(folder, "test", extensions),
            "ref": find_file(folder, "ref", extensions), "version": version,
            "display": display}


def plan_cases():
    """The test plan's cases, as dicts."""
    cases = []
    for version in VERSIONS:
        for range_name, displays in DISPLAYS.items():
            for width, height in SIZES:
                for display in displays:
                    pair = f"{range_name}_{width}x{height}"
                    cases.append(pair_case(f"image-{pair}-{display}-v{version}", pair,
                                           IMAGE_EXTENSIONS, version, display))
                    for fps in FRAME_RATES:
                        video_pair = f"{pair}_{fps}fps"
                        cases.append(pair_case(f"video-{video_pair}-{display}-v{version}",
                                               video_pair, VIDEO_EXTENSIONS, version, display))
    return cases


def chroma_cases():
    """The chroma upsampling cases: test_media/chroma_upsampling/, both versions."""
    return [pair_case(f"chroma_upsampling-{CHROMA_DISPLAY}-v{version}", CHROMA_FOLDER,
                      VIDEO_EXTENSIONS, version, CHROMA_DISPLAY)
            for version in VERSIONS]


# Command-line option cases: (name, folder in test_media/, options given to
# both our program and the official run_official.py, display). The options
# are spelled the same in both (the official run_cvvdp.py's names).
CLI_CASES = [
    *[(f"resize-{f}-up", "sdr_720x1280_30fps", ["--full-screen-resize", f], "standard_fhd")
      for f in ["nearest", "bilinear", "bicubic", "area"]],    # 720x1280 -> 1920x1080
    *[(f"resize-{f}-down", "sdr_3840x2160_30fps", ["--full-screen-resize", f], "standard_fhd")
      for f in ["nearest", "bilinear", "bicubic", "area"]],    # 3840x2160 -> 1920x1080
    ("temp_resample", "command_line/temp_resample", ["--temp-resample"], "standard_fhd"),  # 30 vs 60 fps
    ("temp_padding-replicate", "sdr_720x1280_30fps", ["--temp-padding", "replicate"], "standard_fhd"),
    ("temp_padding-symmetric", "sdr_720x1280_30fps", ["--temp-padding", "symmetric"], "standard_fhd"),
    ("pix_per_deg-45", "sdr_720x1280_30fps", ["--pix-per-deg", "45"], "standard_fhd"),
    ("fps-60", "sdr_720x1280_30fps", ["--fps", "60"], "standard_fhd"),
]
# These CLI cases are also run through interactive mode (-i), all in one
# process, one line each; they must give the official JODs too.
INTERACTIVE_CASES = ["pix_per_deg-45", "temp_padding-replicate", "fps-60"]
# --frames: a range of an image sequence (the official only applies it to
# sequences): test_media/sequences/ holds 10 frames (0-9) of the chroma
# upsampling pair as PNGs; 2:2:8 compares frames 2, 4, 6 and 8. Also run
# through interactive mode.
SEQUENCE_DIR = TEST_MEDIA / "sequences"
SEQUENCE_TEST = "nearest-bicubic_%04d.png"
SEQUENCE_REF = "ref_%04d.png"
SEQUENCE_CASE = ("frames-2_2_8", ["--frames", "2:2:8", "--fps", "25"], "standard_fhd")
# Different sizes: the first 12 frames of the chroma upsampling pair (1280x720),
# the reference scaled up to 2560x1440, both compared at 1920x1080. Made by
# make_different_sizes (lossless).
SIZES_DIR = REPO / "test_data" / "different_sizes"
SIZES_TEST = SIZES_DIR / "test_720p.mkv"
SIZES_REF = SIZES_DIR / "ref_1440p.mkv"
SIZES_DISPLAY = "standard_fhd"
# Several -t/-r at once with --result and --quiet: these tests against one
# reference (the chroma upsampling pair, small and 25 fps), in test_media/.
MULTI_PAIR_DIR = TEST_MEDIA / CHROMA_FOLDER
MULTI_PAIR_TESTS = ["test.mp4", "ref.mp4"]
MULTI_PAIR_REF = "ref.mp4"
MULTI_PAIR_DISPLAY = "standard_4k"

# Edge cases: (name, folder in test_media/edge_cases/). Each runs for both
# versions on two SDR displays, ~38 and ~60 ppd.
EDGE_CASES = [
    ("one_frame", "one_frame"),      # a 1-frame video (the official scores it as an image)
    ("four_frames", "four_frames"),  # shorter than the temporal filter (9 frames at 30 fps)
    ("thin_image", "thin_image"),    # 720x5
    ("thin_video", "thin_video"),
    ("tall_image", "tall_image"),    # 5x1280
    ("tall_video", "tall_video"),
]
EDGE_DISPLAYS = ["standard_fhd", "sdr_4k_30"]
# Edge cases our program doesn't support yet: reported as skipped (not
# failed) while its error contains this text.
UNSUPPORTED = {"one_frame": "not supported yet"}


def media_case(name, folder_name, version, display, **fields):
    """A case for test_media/<folder>/test.* and ref.* (image or video)."""
    folder = TEST_MEDIA / folder_name
    extensions = IMAGE_EXTENSIONS if find_file(folder, "test", IMAGE_EXTENSIONS).exists() \
        else VIDEO_EXTENSIONS
    case = pair_case(name, folder_name, extensions, version, display)
    case.update(fields)
    return case


def cli_cases():
    """The command-line option cases, their interactive-mode copies and the
    several-pairs cases."""
    cases = []
    for version in VERSIONS:
        for name, folder, options, display in CLI_CASES:
            cases.append(media_case(f"cli-{name}-{display}-v{version}", folder, version, display,
                                    args=options))
        for name, folder, options, display in CLI_CASES:
            if name in INTERACTIVE_CASES:
                # The same official result as the plain case.
                cases.append(media_case(f"cli-interactive-{name}-{display}-v{version}", folder,
                                        version, display, args=options, interactive=True,
                                        official_name=f"cli-{name}-{display}-v{version}"))
        for f in ["nearest", "bilinear", "bicubic", "area"]:
            cases.append({"name": f"cli-resize-{f}-different_sizes-{SIZES_DISPLAY}-v{version}",
                          "test": SIZES_TEST, "ref": SIZES_REF, "version": version,
                          "display": SIZES_DISPLAY, "args": ["--full-screen-resize", f],
                          # Short .mkv files, as the edge cases.
                          "official_args": ["--count-frames"]})
        name, options, display = SEQUENCE_CASE
        sequence = {"test": SEQUENCE_DIR / SEQUENCE_TEST, "ref": SEQUENCE_DIR / SEQUENCE_REF,
                    # The frame files (the patterns themselves aren't files).
                    "files": sorted(SEQUENCE_DIR.glob("*.png")),
                    "version": version, "display": display, "args": options}
        plain_name = f"cli-sequence-{name}-{display}-v{version}"
        cases.append({"name": plain_name, **sequence})
        cases.append({"name": f"cli-interactive-sequence-{name}-{display}-v{version}",
                      **sequence, "interactive": True, "official_name": plain_name})
        cases.append({
            "name": f"cli-multi_pair-{MULTI_PAIR_DISPLAY}-v{version}", "multi": True,
            "tests": [MULTI_PAIR_DIR / t for t in MULTI_PAIR_TESTS],
            "test": MULTI_PAIR_DIR / MULTI_PAIR_TESTS[0], "ref": MULTI_PAIR_DIR / MULTI_PAIR_REF,
            "version": version, "display": MULTI_PAIR_DISPLAY})
    return cases


def make_different_sizes(ffmpeg_dir):
    """Makes the different-sizes clips, if they aren't there and can be."""
    ffmpeg = shutil.which("ffmpeg", path=str(ffmpeg_dir))
    for source, clip, filters in (("test.mp4", SIZES_TEST, []),
                                  ("ref.mp4", SIZES_REF, ["-vf", "scale=2560:1440"])):
        source = TEST_MEDIA / CHROMA_FOLDER / source
        if clip.exists() or ffmpeg is None or not source.exists():
            continue
        SIZES_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.run([ffmpeg, "-v", "error", "-i", str(source), "-frames:v", "12", *filters,
                        "-c:v", "ffv1", str(clip)], check=True)


def edge_cases():
    """The edge cases. Their videos are short .mkv files, whose frame count the
    official takes as floor(duration * fps) from a rounded duration tag, one
    short (3 of 4 frames; 0 of 1, which crashes it); so the official counts
    them by decoding (its --count-frames), as ours always does."""
    cases = []
    for version in VERSIONS:
        for name, folder in EDGE_CASES:
            for display in EDGE_DISPLAYS:
                case = media_case(f"edge-{name}-{display}-v{version}", f"edge_cases/{folder}",
                                  version, display, unsupported=UNSUPPORTED.get(name))
                if not is_image(case["test"]):
                    case["official_args"] = ["--count-frames"]
                cases.append(case)
    return cases


# Cases skipped for now: (regex on the case name, why). Listed as skipped
# with the reason, not run and not counted as failures.
SKIPPED = [
    (r"3840x2160_120fps",
     "4K at 120 fps needs more GPU memory than an 8 GB card has: the temporal filter's "
     "frame buffers alone are ~6 GB (31 frames x 2 videos x 100 MB) in ours and in the "
     "official, plus working memory"),
]


def all_cases():
    cases = plan_cases() + chroma_cases() + cli_cases() + edge_cases()
    for case in cases:
        for pattern, reason in SKIPPED:
            if re.search(pattern, case["name"]):
                case["skip"] = reason
    return cases


def is_image(path):
    return path.suffix.lower() in (".png", ".jpg", ".jpeg")


def case_files(case):
    """Every file the case reads ("files" for an image sequence case)."""
    if "files" in case:
        return list(case["files"])
    return list(case.get("tests", [case["test"]])) + [case["ref"]]


def file_info(case):
    """The case's files' names and sizes, so a cached result is rerun when a
    file changes. (The version, display and options are in the case's name.)"""
    return [[str(p.name), p.stat().st_size] for p in case_files(case)]


# ---- The official code ---------------------------------------------------------

def official(case, ffmpeg_dir, device):
    """Runs the official version for the case in its own process:
    (result dict, None) or (None, error message)."""
    folder, fix_pyramid = OFFICIAL[case["version"]]
    path = OFFICIAL_DIR / folder
    if not path.exists():
        return None, f"{path} is missing: run tests/install_official.py"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(path)
    env["PATH"] = str(ffmpeg_dir) + os.pathsep + env["PATH"]
    command = [sys.executable, str(REPO / "tests" / "run_official.py"),
               "--test", str(case["test"]), "--ref", str(case["ref"]),
               "--display", case["display"], "--metric", case["version"], "--device", device,
               *case.get("args", []),
               *case.get("official_args", [])]
    if fix_pyramid:
        command.append("--fix-pyramid")
    result = subprocess.run(command, capture_output=True, text=True, env=env)
    if result.returncode != 0:
        lines = result.stderr.strip().splitlines()
        return None, lines[-1] if lines else f"exit code {result.returncode}"
    expected = json.loads(result.stdout.strip().splitlines()[-1])
    if expected["version"] != case["version"]:
        return None, f"expected official {case['version']}, but it loaded {expected['version']}"
    return expected, None


# ---- Our program ---------------------------------------------------------------

def program_args(case, q_file, device):
    """Our program's arguments for a case (without the program itself).
    --metric takes the case's version."""
    return ["--test", str(case["test"]), "--ref", str(case["ref"]),
            "--metric", case["version"], "--display", case["display"],
            "--frame-q", str(q_file), "--device", device, *case.get("args", [])]


def halide(exe, case, work_dir, device):
    """Runs cvvdp-halide: (result dict, None) or (None, error message)."""
    q_file = work_dir / "frame_q.txt"
    start = time.perf_counter()
    result = subprocess.run([exe, *program_args(case, q_file, device)], capture_output=True,
                            text=True)
    seconds = time.perf_counter() - start
    if result.returncode != 0:
        # The error message: the last line on stderr (stdout ends with the
        # normal progress lines, not the error).
        lines = result.stderr.strip().splitlines() or result.stdout.strip().splitlines()
        return None, lines[-1] if lines else f"exit code {result.returncode}"
    jod = next(float(line.split()[1]) for line in result.stdout.splitlines()
               if line.startswith("JOD:"))
    return {"jod": jod, "frame_q": np.loadtxt(q_file, ndmin=1), "seconds": seconds}, None


def halide_interactive(exe, cases, work_dir, device):
    """Runs the cases through one `cvvdp-halide -i`, a line each. Returns
    {name: (result dict, None) or (None, error)}. Paths are written with
    forward slashes: like the official (Python's shlex), the line splitter
    treats a backslash as an escape character."""
    lines, q_files = [], []
    for i, case in enumerate(cases):
        q_file = work_dir / f"frame_q_interactive_{i}.txt"
        q_file.unlink(missing_ok=True)
        q_files.append(q_file)
        words = [w.replace("\\", "/") for w in program_args(case, q_file, device)]
        lines.append(" ".join(f'"{w}"' for w in words))
    result = subprocess.run([exe, "-i"], input="\n".join(lines) + "\n", capture_output=True,
                            text=True)
    # One "JOD:" line per case that worked, in order; a case that failed has
    # none, so its frame-q file is used to tell which ones worked.
    jods = [float(line.split()[1]) for line in result.stdout.splitlines()
            if line.startswith("JOD:")]
    results = {}
    for case, q_file in zip(cases, q_files):
        if not q_file.exists() or not jods:
            results[case["name"]] = (None, "no result from interactive mode: "
                                     + (result.stderr.strip().splitlines() or ["?"])[-1])
            continue
        results[case["name"]] = ({"jod": jods.pop(0), "frame_q": np.loadtxt(q_file, ndmin=1)},
                                 None)
    return results


def run_multi_pair(exe, case, expected_jods, work_dir, device, tolerance):
    """The several-pairs case: `-t A B -r R -q --result CSV` in one run. Checks
    that it prints one JOD per pair (--quiet: just the number, 4 decimals),
    writes the CSV header and a row per pair, and that the JODs match the
    official's for each pair. Returns (our JODs, verdict)."""
    csv_path = work_dir / "multi_pair.csv"
    csv_path.unlink(missing_ok=True)
    command = [exe, "-t", *[str(t) for t in case["tests"]], "-r", str(case["ref"]),
               "--metric", case["version"], "--display", case["display"],
               "--device", device,
               "-q", "--result", str(csv_path)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        lines = (result.stderr + result.stdout).strip().splitlines()
        return None, f"FAIL: {lines[-1] if lines else result.returncode}"
    printed = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if len(printed) != len(case["tests"]) or not all(re.fullmatch(r"-?\d+\.\d{4}", p) for p in printed):
        return None, f"FAIL: --quiet printed {printed!r}, expected {len(case['tests'])} numbers"
    if not csv_path.exists():
        return None, "FAIL: no --result CSV"
    rows = [r for r in csv_path.read_text().splitlines() if r.strip()]
    if rows[0] != "test, reference, cvvdp" or len(rows) != len(case["tests"]) + 1:
        return None, f"FAIL: CSV {rows!r}"
    jods = []
    for test, row, quiet in zip(case["tests"], rows[1:], printed):
        row_test, row_ref, row_jod = [part.strip() for part in row.split(",")]
        if Path(row_test) != test or Path(row_ref) != case["ref"]:
            return None, f"FAIL: CSV row {row!r}"
        jods.append(float(row_jod))
        if abs(float(quiet) - float(row_jod)) > 0.00005:
            return None, f"FAIL: --quiet {quiet} vs CSV {row_jod}"
    worst = max(abs(j - e) for j, e in zip(jods, expected_jods))
    ok = worst <= tolerance
    return jods, f"{'ok' if ok else 'FAIL'} ({len(jods)} pairs, CSV and --quiet; " \
                 f"max JOD diff {worst:.1e})"


# ---- Main ----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("exe", type=Path, help="path to the cvvdp-halide executable")
    parser.add_argument("--only", help="only run cases whose name matches this regex")
    parser.add_argument("--list", action="store_true", help="list the cases and exit")
    parser.add_argument("--work-dir", type=Path, default=REPO / "test_data" / "jod_cases")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "vulkan"],
                        help="where cvvdp-halide runs (default: auto, as the program: CUDA, "
                             "then Vulkan, if there's a GPU, else CPU)")
    parser.add_argument("--official-device", default="auto", choices=["auto", "cpu", "cuda"],
                        help="where the official code runs (default: auto)")
    parser.add_argument("--ffmpeg-dir", type=Path, default=DEFAULT_FFMPEG_DIR,
                        help="folder with ffmpeg and ffprobe, for the official video reader")
    parser.add_argument("--refresh-official", action="store_true",
                        help="rerun the official code even for cached cases")
    parser.add_argument("--jod-tolerance", type=float, default=1e-3,
                        help="largest allowed JOD difference (default: 1e-3)")
    args = parser.parse_args()

    cases = all_cases()
    if args.only:
        cases = [c for c in cases if re.search(args.only, c["name"])]
    if not cases:
        sys.exit("No cases matched")
    if args.list:
        for case in cases:
            present = all(p.exists() for p in case_files(case))
            note = "(skipped: see SKIPPED)" if case.get("skip") else \
                "" if present else "(files missing)"
            print(f"{case['name']:<60} {note}")
        print(f"{len(cases)} cases")
        return 0

    args.work_dir.mkdir(parents=True, exist_ok=True)
    if any(c["test"] == SIZES_TEST for c in cases):
        make_different_sizes(args.ffmpeg_dir)
    exe = str(args.exe.resolve())
    cache_path = REPO / "test_results.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}

    def official_result(case, cache_name):
        """The official result for the case: cached under cache_name, or computed
        now and cached. (result, None) or (None, error)."""
        files = file_info(case)
        cached = cache.get(cache_name)
        # Compares names and sizes only: older entries also have each file's
        # date, as a third item, which is ignored.
        if (cached and [f[:2] for f in cached["files"]] == files
                and not args.refresh_official):
            return cached, None
        result, error = official(case, args.ffmpeg_dir, args.official_device)
        if error:  # e.g. out of memory: report it and go on
            return None, error
        expected = {"jod": result["jod"], "frame_q": result["frame_q"], "files": files}
        cache[cache_name] = expected
        cache_path.write_text(json.dumps(cache, indent=1))
        return expected, None

    def present(case):
        return all(p.exists() for p in case_files(case))

    # The interactive-mode cases all run in one process, first.
    interactive = [c for c in cases if c.get("interactive") and present(c) and not c.get("skip")]
    interactive_results = (halide_interactive(exe, interactive, args.work_dir, args.device)
                           if interactive else {})

    rows = []
    for case in cases:
        name = case["name"]
        if case.get("skip"):
            rows.append((name, None, None, f"skipped: {case['skip']}"))
            print(f"{name}: skipped ({case['skip']})", flush=True)
            continue
        if not present(case):
            rows.append((name, None, None, "skipped: files missing"))
            print(f"{name}: skipped (files missing)", flush=True)
            continue
        print(f"{name}: ", end="", flush=True)

        if case.get("multi"):
            # The official result for each pair on its own.
            expected_jods = []
            for k, test in enumerate(case["tests"]):
                pair = dict(case, test=test, tests=[test])
                expected, error = official_result(pair, f"{name}#pair{k}")
                if error:
                    break
                expected_jods.append(expected["jod"])
            if error:
                rows.append((name, None, None, f"FAIL: official failed: {error}"))
                print(f"official failed: {error}", flush=True)
                continue
            jods, verdict = run_multi_pair(exe, case, expected_jods, args.work_dir, args.device,
                                           args.jod_tolerance)
            rows.append((name, expected_jods[0], jods[0] if jods else None, verdict))
            print(verdict, flush=True)
            continue

        expected, error = official_result(case, case.get("official_name", name))
        if error:
            rows.append((name, None, None, f"FAIL: official failed: {error}"))
            print(f"official failed: {error}", flush=True)
            continue

        if case.get("interactive"):
            actual, error = interactive_results[name]
        else:
            actual, error = halide(exe, case, args.work_dir, args.device)
        if error and case.get("unsupported") and case["unsupported"] in error:
            rows.append((name, expected["jod"], None, "skipped: not supported yet"))
            print(f"skipped (not supported yet: {error})", flush=True)
            continue
        if error:
            rows.append((name, expected["jod"], None, f"FAIL: {error}"))
            print(f"FAIL: {error}", flush=True)
            continue

        official_q = np.asarray(expected["frame_q"])
        jod_diff = actual["jod"] - expected["jod"]
        # Only the JOD decides pass/fail; the per-frame Q is printed for information.
        ok = abs(jod_diff) <= args.jod_tolerance
        if len(actual["frame_q"]) != len(official_q):
            q_info = f"{len(actual['frame_q'])} frames, official {len(official_q)}"
        else:
            # The largest absolute difference of a frame's Q.
            q_error = float(np.abs(actual["frame_q"] - official_q).max())
            q_info = f"Q max abs. error {q_error:.1e}"
        verdict = f"{'ok' if ok else 'FAIL'} ({q_info})"
        rows.append((name, expected["jod"], actual["jod"], verdict))
        print(f"JOD {actual['jod']:.6f}, official {expected['jod']:.6f} ({jod_diff:+.1e}) "
              f"{verdict}", flush=True)

    # Summary.
    print(f"\n{'case':<60} {'official':>9} {'ours':>9} {'diff':>9}  result")
    for name, expected, actual, verdict in rows:
        diff = None if expected is None or actual is None else actual - expected
        print(f"{name:<60} {'-' if expected is None else f'{expected:.4f}':>9} "
              f"{'-' if actual is None else f'{actual:.4f}':>9} "
              f"{'-' if diff is None else f'{diff:+.1e}':>9}  {verdict}")
    passed = sum(v.startswith("ok") for _, _, _, v in rows)
    skipped = sum(v.startswith("skipped") for _, _, _, v in rows)
    failed = len(rows) - passed - skipped
    print(f"\n{passed} passed, {failed} failed, {skipped} skipped (of {len(rows)} cases)")
    print(f"JOD tolerance {args.jod_tolerance:g} (per-frame Q errors are not checked)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
