"""Where the time goes when ColorVideoVDP-halide is used from Python, against
the command-line program, on the same video pair.

Times, each on its own:
  start-up     importing cvvdp_halide; cvh.devices(); reading a DisplayModel;
               opening a Session (first and later ones)
  push         Session.push() per frame, split into the Python side (reading
               the arrays' descriptions and building the C frames) and the
               library call; also with other inputs: float32, torch C x H x W
               (the library copies it), a GPU tensor (copied to the CPU
               first), a flipped view
  finish       Session.finish(), with building stats
  decoding     reading the video into RGB arrays with PyAV, which Python
               users do before predict() and the program does itself
  ways         every way to score the pair of video files, from the files
               (decoding included), each run in turn so a busy moment doesn't
               favour one: decode everything then predict(); a Session fed
               frame by frame, in turn, by one decoder thread or by a decoder
               thread per video (the library releases the GIL during push(),
               and FFmpeg during decoding, so they overlap); CLISession and
               predict_files() (the program, started once); the program as a
               new process for each pair. Two reference rows leave the
               decoding out: predict() on frames already in memory, and the
               program's own "metric only" time (-v).

Usage:
    python timing/python_overhead.py                     # 720p, CUDA
    python timing/python_overhead.py --size 1080p --device cpu --runs 5

Every way scores the whole video (all its frames), as the program does.

The library and the program are build-win/Release's (--library, --exe).
Results are printed and saved as JSON in test_data/benchmarks/.
"""

import argparse
import ctypes
import queue
import threading
import datetime
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def ms(seconds):
    return seconds * 1000.0


def summary(times_ms):
    """Mean, median, min and max of a list of times in ms."""
    return {"mean": statistics.mean(times_ms), "median": statistics.median(times_ms),
            "min": min(times_ms), "max": max(times_ms), "n": len(times_ms)}


def decode_rgb(path, frames):
    """The first `frames` frames of a video as one H x W x 3 uint8 array each
    (PyAV), and the time it took."""
    import av
    start = time.perf_counter()
    out = []
    with av.open(str(path)) as video:
        fps = float(video.streams.video[0].average_rate)
        for frame in video.decode(video=0):
            out.append(frame.to_ndarray(format="rgb24"))
            if len(out) == frames:
                break
    return out, fps, ms(time.perf_counter() - start)


def time_push(cvh, test, ref, fmt, fps, options, prepare=None):
    """Pushes every frame through one Session, timing each push and the
    finish. prepare(frame) turns a frame into what's pushed (not timed).
    Returns the timings in ms: open, each push, finish."""
    t = time.perf_counter()
    session = cvh.Session(fmt, fmt, fps=fps, **options)
    open_ms = ms(time.perf_counter() - t)
    pushes = []
    for a, b in zip(test, ref):
        if prepare is not None:
            a, b = prepare(a), prepare(b)
        t = time.perf_counter()
        session.push(a, b)
        pushes.append(ms(time.perf_counter() - t))
    t = time.perf_counter()
    jod, stats = session.finish()
    finish_ms = ms(time.perf_counter() - t)
    device = session.device
    session.close()
    return {"open": open_ms, "push": pushes, "finish": finish_ms, "jod": jod, "device": device}


def frame_pairs(test_path, ref_path, frames):
    """The first `frames` frame pairs, decoded with PyAV as they're asked for."""
    import av
    with av.open(str(test_path)) as test, av.open(str(ref_path)) as ref:
        pairs = zip(test.decode(video=0), ref.decode(video=0))
        for n, (a, b) in enumerate(pairs):
            if n == frames:
                break
            yield a.to_ndarray(format="rgb24"), b.to_ndarray(format="rgb24")


def decode_into(path, frames, out, convert=None):
    """Decodes a video's frames (all if frames is 0) into the queue `out`, as
    RGB arrays (H x W x 3 uint8, or what convert makes of each), then None."""
    import av
    with av.open(str(path)) as video:
        for n, frame in enumerate(video.decode(video=0)):
            if n == frames and frames:
                break
            rgb = frame.to_ndarray(format="rgb24")
            out.put(rgb if convert is None else convert(rgb))
    out.put(None)


def decode_and_push(cvh, test_path, ref_path, frames, fmt, fps, options, mode, convert=None):
    """Decodes and pushes the frame pairs (all if frames is 0), through one
    Session (opened inside the timing, as a user would):
      "in_turn"      decode a pair, push it, repeat
      "one_thread"   a decoder thread decodes both videos (in turn) into a
                     queue, up to 8 pairs ahead, while this thread pushes
      "two_threads"  a decoder thread per video, each into its own queue;
                     convert (in the decoder threads) turns each frame into
                     another layout or type, as fmt says
    Returns (total ms, JOD)."""
    start = time.perf_counter()
    session = cvh.Session(fmt, fmt, fps=fps, **options)
    if mode == "in_turn":
        for pair in frame_pairs(test_path, ref_path, frames or 10 ** 9):
            session.push(*pair)
    elif mode == "one_thread":
        pairs = queue.Queue(maxsize=8)

        def decoder():
            for pair in frame_pairs(test_path, ref_path, frames or 10 ** 9):
                pairs.put(pair)
            pairs.put(None)

        thread = threading.Thread(target=decoder, daemon=True)
        thread.start()
        while (pair := pairs.get()) is not None:
            session.push(*pair)
        thread.join()
    else:
        queues = (queue.Queue(maxsize=8), queue.Queue(maxsize=8))
        threads = [threading.Thread(target=decode_into, args=(path, frames, q, convert),
                                    daemon=True)
                   for path, q in zip((test_path, ref_path), queues)]
        for thread in threads:
            thread.start()
        while True:
            a, b = queues[0].get(), queues[1].get()
            if a is None or b is None:
                break
            session.push(a, b)
        for thread in threads:
            thread.join()
    jod, _ = session.finish()
    session.close()
    return ms(time.perf_counter() - start), jod


def python_side_only(cvh, frame, fmt, repeats=200):
    """The Python work of one push, without the library call: reading both
    arrays' descriptions and building both C frames."""
    from cvvdp_halide import _arrays
    from cvvdp_halide.metric import _frame_struct
    t = time.perf_counter()
    for _ in range(repeats):
        for _side in range(2):
            view = _arrays.describe(frame, "frame")
            _frame_struct(view, fmt, fmt.dims, 0, "frame")
    return ms(time.perf_counter() - t) / repeats


def program_run(exe, test, ref, args):
    """cvvdp-halide once, as a new process: (wall ms, its JOD, its "metric
    only" ms, its per-frame ms, its reported Time ms)."""
    t = time.perf_counter()
    out = subprocess.run([str(exe), "-t", str(test), "-r", str(ref), "-v", *args],
                         capture_output=True, text=True)
    wall = ms(time.perf_counter() - t)
    if out.returncode != 0:
        sys.exit(f"cvvdp-halide failed: {out.stderr}")
    text = out.stdout + out.stderr
    jod = float(re.search(r"JOD:\s*(\S+)", text).group(1))
    metric = re.search(r"metric only \(push \+ finish\):\s*([\d.]+) ms\s*\(([\d.]+) ms per frame",
                       text)
    reported = re.search(r"Time:\s*([\d.]+)\s*ms", text)
    return (wall, jod, float(metric.group(1)) if metric else None,
            float(metric.group(2)) if metric else None,
            float(reported.group(1)) if reported else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", default="720p", help="road video size (default 720p)")
    parser.add_argument("--frames", type=int, default=0,
                        help="frames for the push timings (default 0: all); the table always "
                             "uses the whole video, as the program does")
    parser.add_argument("--device", default="cuda", help="cuda or cpu (default cuda)")
    parser.add_argument("--metric", default="0.6.0", help="version (default 0.6.0)")
    parser.add_argument("--library", type=Path, default=REPO / "build-win" / "Release" / "cvvdp.dll")
    parser.add_argument("--exe", type=Path, default=REPO / "build-win" / "Release" / "cvvdp-halide.exe")
    parser.add_argument("--runs", type=int, default=5, help="runs of each way (default 5)")
    args = parser.parse_args()

    test_path = REPO / "videos" / f"road-test-{args.size}.mkv"
    ref_path = REPO / "videos" / f"road-ref-{args.size}.mkv"
    os.environ["CVVDP_LIBRARY"] = str(args.library.resolve())
    sys.path.insert(0, str(REPO / "python"))
    results = {"size": args.size, "device": args.device, "metric": args.metric}

    # ---- Start-up ----
    out = subprocess.run([sys.executable, "-c", "import time; t = time.perf_counter(); "
                          "import cvvdp_halide; print((time.perf_counter() - t) * 1000)"],
                         capture_output=True, text=True,
                         env=dict(os.environ, PYTHONPATH=str(REPO / "python")))
    import_ms = float(out.stdout.strip().splitlines()[-1])
    import numpy as np
    import cvvdp_halide as cvh
    t = time.perf_counter()
    cvh.devices()
    devices_ms = ms(time.perf_counter() - t)
    t = time.perf_counter()
    display = cvh.DisplayModel("standard_fhd")
    display_ms = ms(time.perf_counter() - t)
    results["startup"] = {"import": import_ms, "devices": devices_ms, "display_model": display_ms}

    # ---- The frames, decoded once (the decoding is timed too) ----
    test, fps, decode_test_ms = decode_rgb(test_path, args.frames)
    ref, _, decode_ref_ms = decode_rgb(ref_path, args.frames)
    frames = min(len(test), len(ref))
    test, ref = test[:frames], ref[:frames]
    height, width = test[0].shape[:2]
    fmt = cvh.Format("HWC", width, height, cvh.UINT, 8)
    options = dict(display=display, version=args.metric, device=args.device)
    results["decoding"] = {"pyav_rgb_both": decode_test_ms + decode_ref_ms,
                           "per_frame_pair": (decode_test_ms + decode_ref_ms) / frames}

    # ---- Pushes: uint8 H x W x C, the usual case. The first session sets up
    #      the device; the later ones show the steady state. ----
    runs = [time_push(cvh, test, ref, fmt, fps, options) for _ in range(args.runs)]
    fl = 2 * int(np.ceil(0.125 * fps)) + 1  # frames kept before scoring starts
    steady = [p for r in runs[1:] or runs for p in r["push"][fl:]]
    results["session"] = {
        "device": runs[0]["device"], "frames": frames, "fps": fps, "filter_frames": fl,
        "open_first": runs[0]["open"], "open_later": statistics.mean(r["open"] for r in runs[1:])
        if len(runs) > 1 else None,
        "push_kept_frames": summary([p for r in runs[1:] or runs for p in r["push"][:fl - 1]]),
        "push_first_scored": summary([r["push"][fl - 1] for r in runs[1:] or runs]),
        "push_steady": summary(steady),
        "finish": summary([r["finish"] for r in runs]), "jod": runs[-1]["jod"]}
    results["python_side_per_push"] = python_side_only(cvh, test[0], fmt)

    # ---- Other inputs ----
    import torch
    variants = {
        "float32 HWC (numpy)": (cvh.Format("HWC", width, height, cvh.FLOAT, 32),
                                lambda a: (a / np.float32(255)).astype(np.float32)),
        "torch CHW float32 (copied by the library)": (
            cvh.Format("CHW", width, height, cvh.FLOAT, 32),
            lambda a: torch.from_numpy(a).permute(2, 0, 1).float().div(255).contiguous()),
        "flipped view (negative stride)": (fmt, lambda a: a[::-1]),
    }
    if torch.cuda.is_available():
        variants["GPU tensor uint8 HWC (copied to the CPU)"] = (
            fmt, lambda a: torch.from_numpy(a).cuda())
    results["variants"] = {}
    for name, (vfmt, prepare) in variants.items():
        r = time_push(cvh, test, ref, vfmt, fps, options, prepare)
        results["variants"][name] = {"push_steady": summary(r["push"][fl:]), "jod": r["jod"]}

    # ---- Every way to score the pair of files, decoding included ----
    whole_test, _, _ = decode_rgb(test_path, 0)
    whole_ref, _, _ = decode_rgb(ref_path, 0)
    video_frames = min(len(whole_test), len(whole_ref))
    video_fmt = cvh.Format("FHWC", width, height, cvh.UINT, 8)
    in_memory = (np.stack(whole_test[:video_frames]), np.stack(whole_ref[:video_frames]))
    del whole_test, whole_ref
    prog_args = ["--metric", args.metric, "-d", "standard_fhd", "--device", args.device]
    file_options = dict(metric=args.metric, display="standard_fhd", device=args.device)
    os.environ["PATH"] = str(args.exe.resolve().parent) + os.pathsep + os.environ["PATH"]
    cli_session = cvh.CLISession(str(args.exe))
    program_metric = []

    def decode_then_predict():
        t = time.perf_counter()
        tv, _, _ = decode_rgb(test_path, 0)
        rv, _, _ = decode_rgb(ref_path, 0)
        jod, _ = cvh.predict(np.stack(tv), np.stack(rv), video_fmt, video_fmt, fps=fps, **options)
        return ms(time.perf_counter() - t), jod

    def session_way(mode, way_fmt=fmt, convert=None):
        return lambda: decode_and_push(cvh, test_path, ref_path, 0, way_fmt, fps, options, mode,
                                       convert)

    # Layouts the library copies into interleaved order before using them:
    # the same uint8 data as C x H x W, and torch's usual float32 C x H x W
    # (also 4 times the data to upload to a GPU). Converted in the decoder
    # threads, as a user's own code would.
    import torch
    chw_uint8 = cvh.Format("CHW", width, height, cvh.UINT, 8)
    chw_float = cvh.Format("CHW", width, height, cvh.FLOAT, 32)

    def to_chw_uint8(rgb):
        return np.ascontiguousarray(rgb.transpose(2, 0, 1))

    def to_chw_float(rgb):
        return torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).contiguous()

    def timed(call):
        t = time.perf_counter()
        jod = call()
        return ms(time.perf_counter() - t), jod

    def program_new_process():
        wall, jod, metric_only, _, _ = program_run(args.exe, test_path, ref_path, prog_args)
        program_metric.append(metric_only)
        return wall, jod

    def predict_in_memory():
        return timed(lambda: cvh.predict(*in_memory, video_fmt, video_fmt, fps=fps, **options)[0])

    ways = [
        ("decode everything (PyAV), then cvh.predict()", decode_then_predict),
        ("Session: decode a pair, push it (in turn)", session_way("in_turn")),
        ("Session: one decoder thread for both videos", session_way("one_thread")),
        ("Session: a decoder thread per video", session_way("two_threads")),
        ("  ... uint8 C x H x W (copied by the library)",
         session_way("two_threads", chw_uint8, to_chw_uint8)),
        ("  ... torch float32 C x H x W (copied, 4x upload)",
         session_way("two_threads", chw_float, to_chw_float)),
        ("CLISession.predict() (program started once)",
         lambda: timed(lambda: cli_session.predict(str(test_path), str(ref_path), **file_options))),
        ("cvh.predict_files() (shared program)",
         lambda: timed(lambda: cvh.predict_files(str(test_path), str(ref_path), **file_options))),
        ("cvvdp-halide as a new process per pair", program_new_process),
        ("reference: cvh.predict(), frames already in memory", predict_in_memory),
    ]
    # One warm-up each (device set-up, the programs starting, file caches),
    # then the runs, each way in turn.
    for _, call in ways:
        call()
    program_metric.clear()
    times = {name: [] for name, _ in ways}
    jods = {}
    for _ in range(args.runs):
        for name, call in ways:
            total, jods[name] = call()
            times[name].append(total)
    cli_session.close()
    results["ways"] = {"frames": video_frames, "times": times, "jods": jods,
                       "program_metric_only": program_metric}

    print_report(results)
    out_dir = REPO / "test_data" / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"python_overhead_{args.size}_{args.device}_" \
                         f"{datetime.datetime.now():%Y%m%d-%H%M%S}.json"
    out_file.write_text(json.dumps(results, indent=1))
    print(f"\nSaved {out_file}")


def print_report(r):
    s = r["session"]
    n = s["frames"]
    print(f"\n==== {r['size']}, {s['device']}, version {r['metric']}, {n} frames at {s['fps']:g} fps "
          f"(filter: {s['filter_frames']} frames) ====")
    st = r["startup"]
    print(f"\nStart-up        import cvvdp_halide {st['import']:7.1f} ms   cvh.devices() "
          f"{st['devices']:7.1f} ms   DisplayModel {st['display_model']:5.1f} ms")
    later = s["open_later"]
    print(f"Session open    first {s['open_first']:7.1f} ms   later "
          f"{later if later is None else round(later, 1)} ms")
    print(f"\nPush (uint8 HWC, per frame pair; median, min-max)")
    for key, label in (("push_kept_frames", "kept (before the filter is full)"),
                       ("push_first_scored", "first scored (scores the kept ones)"),
                       ("push_steady", "steady state")):
        x = s[key]
        print(f"  {label:<38} {x['median']:8.2f} ms  ({x['min']:.2f}-{x['max']:.2f})")
    print(f"  {'of which the Python side':<38} {r['python_side_per_push']:8.3f} ms")
    print(f"  finish (with stats)                    {s['finish']['median']:8.2f} ms")
    print(f"\nOther inputs, steady push (median)")
    base = s["push_steady"]["median"]
    for name, v in r["variants"].items():
        m = v["push_steady"]["median"]
        print(f"  {name:<44} {m:8.2f} ms  ({m - base:+.2f} vs uint8 HWC)")
    d = r["decoding"]
    print(f"\nDecoding with PyAV to RGB: {d['per_frame_pair']:.2f} ms per frame pair (both videos)")

    w = r["ways"]
    frames = w["frames"]
    rows = [(name, statistics.median(t), t) for name, t in w["times"].items()]
    pm = [x for x in w["program_metric_only"] if x]
    if pm:
        rows.append(("reference: the program's own metric time (-v)", statistics.median(pm), pm))
    baseline = w["times"]["Session: decode a pair, push it (in turn)"]
    base = statistics.median(baseline)
    print(f"\nScoring the pair of video files ({frames} frames), decoding included; median of "
          f"{len(baseline)} runs")
    print(f"  {'way':<52} {'total':>9} {'per frame':>10} {'vs in turn':>11}  {'JOD':>9}  runs (ms)")
    for name, median, t in rows:
        jod = w["jods"].get(name)
        jod_text = f"{jod:9.4f}" if jod is not None else f"{'':9}"
        change = f"{100 * (median - base) / base:+.0f}%"
        print(f"  {name:<52} {median:7.0f} ms {median / frames:7.2f} ms {change:>11}  {jod_text}  "
              f"{' '.join(f'{x:.0f}' for x in t)}")

if __name__ == "__main__":
    main()
