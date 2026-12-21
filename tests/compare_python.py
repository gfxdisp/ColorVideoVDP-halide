"""Check the Python bindings (python/cvvdp_halide) against the official
PyTorch ColorVideoVDP.

Each case is a test/reference pair of arrays in memory. The bindings score it
(cvvdp_halide.predict, and for videos also frame by frame with push()), and
the official scores the same pixels with its predict() on arrays: both
versions against pycvvdp's dev_0_6_0 branch (0.5.8: cvvdp_0_5_8 with its
file's replicate temporal padding, see run_official.py; 0.6.0: cvvdp),
installed in test_data/official/dev_0_6_0 by tests/install_official.py. The
official runs in its own process per version, with the arrays passed as .npy
files in --work-dir.

What's covered: uint8, uint16, float16 and float32 frames; numpy H x W x C and
torch C x H x W (planar: the library copies it into interleaved order) and a
flipped view (negative strides); test and reference in different types and
layouts; float display-encoded values on SDR and PQ displays, and linear
values (cd/m^2) on standard_hdr_linear; OpenEXR files read by the program
(cvvdp-halide, half and float EXR) against the official reading them with
pyexr; a short video, streamed and all at once, also from a GPU tensor; a display
read from a --config-paths folder; and a test and a reference of different
sizes with full_screen_resize (every filter; images, also through the program's
--full-screen-resize, and a video), against the official given arrays resized
as its .yuv reader does, since its predict() can't resize; and displays
from a test display_models.json (via config_paths) with other primaries
(Display P3, Adobe RGB, ProPhoto RGB, BT.2020), with exposure (sRGB, PQ,
linear), and with an "EOTF" key (ignored by both), plus DisplayModel's
colorspace and rgb2xyz, and a 'luminance' display being refused; and
CLISession and predict_files() (files, through the program) against the
official's scores for the same images.

Usage:
    python tests/compare_python.py build-win/Release/cvvdp.dll [--exe build-win/Release/cvvdp-halide.exe]
"""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OFFICIAL_DIR = REPO / "test_data" / "official"
# Our version -> the official's folder in OFFICIAL_DIR.
OFFICIAL = {"0.5.8": "dev_0_6_0", "0.6.0": "dev_0_6_0"}
# Our version -> the release name the library takes.
RELEASE = {"0.5.8": "0.5.8", "0.6.0": "0.6.0"}


# ---- The official, in its own process ---------------------------------------------------

def official_worker(cases_file, version):
    """Runs every case in cases_file (JSON) with the official pycvvdp first
    on sys.path, as `version`, and prints the JODs as JSON."""
    import numpy as np
    import torch
    import pycvvdp
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metrics = {}
    results = {}
    for case in json.loads(Path(cases_file).read_text()):
        display = case["display"]
        config = case.get("config")
        key = (display, config)
        if key not in metrics:
            # gpu_mem (GB): fewer frames at a time, or the 1080p video can run out.
            # A new config_paths list each time: cvvdp_0_5_8 adds its file to it.
            kw = dict(display_name=display, device=device, quiet=True, gpu_mem=2,
                      config_paths=[config] if config else [])
            if version == "0.5.8":
                metrics[key] = pycvvdp.cvvdp_0_5_8(temp_padding="replicate", **kw)
            else:
                metrics[key] = pycvvdp.cvvdp(**kw)
        test = np.load(case["test"])
        ref = np.load(case["ref"])
        with torch.no_grad():
            jod, _ = metrics[key].predict(test, ref, dim_order=case["dims"],
                                              frames_per_second=case["fps"])
        results[case["name"]] = float(jod)
    print(json.dumps({"pycvvdp": pycvvdp.__file__, "results": results}))


def run_official(version, cases, work_dir):
    """The official's JOD for each case (a dict by name)."""
    cases_file = work_dir / f"official_cases_{version}.json"
    cases_file.write_text(json.dumps(cases))
    env = dict(os.environ)
    env["PYTHONPATH"] = str(OFFICIAL_DIR / OFFICIAL[version])
    result = subprocess.run([sys.executable, __file__, "--official-worker", str(cases_file),
                             version],
                            capture_output=True, text=True, env=env)
    if result.returncode != 0:
        sys.exit(f"the official {version} failed:\n{result.stderr}")
    output = json.loads(result.stdout.strip().splitlines()[-1])
    folder = str(OFFICIAL_DIR / OFFICIAL[version])
    if not output["pycvvdp"].startswith(folder):
        sys.exit(f"the official {version} came from {output['pycvvdp']}, not {folder}")
    return output["results"]


# ---- The cases -------------------------------------------------------------------------

def srgb_to_linear(v):
    import numpy as np
    return np.where(v > 0.04045, ((v + 0.055) / 1.055) ** 2.4, v / 12.92)


def make_cases(work_dir):
    """The cases: (name, version, display, fps, test, ref, test dims, ref dims, official arrays
    and dims). Each test/ref is what the bindings get; the official gets the
    HWC (FHWC) numpy arrays saved for it."""
    import numpy as np
    import torch
    from PIL import Image, ImageEnhance

    rng = np.random.default_rng(0)
    parrot_image = Image.open(REPO / "images" / "parrot.jpg").convert("RGB")
    parrot = np.asarray(parrot_image)
    noisy = np.clip(parrot.astype(np.float32) + rng.normal(0, 8, parrot.shape), 0, 255)
    noisy = np.rint(noisy).astype(np.uint8)
    desaturated = np.asarray(ImageEnhance.Color(parrot_image).enhance(0.5))

    cases = []

    def add(name, version, display, test, ref, test_dims, ref_dims, official_test,
            official_ref, official_dims, fps=0, full_screen_resize=None, config=None):
        cases.append(dict(name=name, version=version, display=display, fps=fps, test=test,
                          ref=ref, test_dims=test_dims, ref_dims=ref_dims,
                          official_test=official_test, official_ref=official_ref,
                          official_dims=official_dims, full_screen_resize=full_screen_resize,
                          config=config))

    # Test displays (standard_4k with another colour space, exposure or an
    # EOTF key), in a display_models.json of their own, read by both through
    # config_paths. pycvvdp reads only that file, so it holds every display
    # these cases use.
    display_folder = work_dir / "displays"
    display_folder.mkdir(exist_ok=True)
    standard = json.loads((REPO / "data" / "display_models.json").read_text())["standard_4k"]
    test_displays = {
        "p3": dict(colorspace="Display P3 Apple"),
        "adobe": dict(colorspace="Adobe RGB (1998)"),
        "prophoto": dict(colorspace="ProPhoto RGB"),
        "bt2020_pq": dict(colorspace="BT.2020-PQ", max_luminance=1000),
        "srgb_exposure_2": dict(exposure=2.0),
        "pq_exposure_0.5": dict(colorspace="BT.2020-PQ", max_luminance=1000, exposure=0.5),
        "linear_exposure_3": dict(colorspace="BT.709-linear", exposure=3.0),
        # An EOTF key isn't read (the EOTF comes from the colour space): sRGB.
        "eotf_key": dict(EOTF="PQ"),
        "luminance": dict(colorspace="luminance"),  # no RGB primaries: refused by ours
    }
    (display_folder / "display_models.json").write_text(json.dumps(
        {name: dict(standard, name=name, **fields) for name, fields in test_displays.items()},
        indent=1))

    for version in ("0.5.8", "0.6.0"):
        v = version
        # Integer images, numpy HWC.
        add(f"uint8-HWC-v{v}", v, "standard_4k", noisy, parrot, "HWC", "HWC", noisy, parrot, "HWC")
        add(f"uint16-HWC-v{v}", v, "standard_4k", noisy.astype(np.uint16) * 257,
            parrot.astype(np.uint16) * 257, "HWC", "HWC", noisy.astype(np.uint16) * 257,
            parrot.astype(np.uint16) * 257, "HWC")
        # Float display-encoded (0..1).
        t32 = noisy.astype(np.float32) / 255
        r32 = parrot.astype(np.float32) / 255
        add(f"float32-HWC-v{v}", v, "standard_4k", t32, r32, "HWC", "HWC", t32, r32, "HWC")
        add(f"float16-HWC-v{v}", v, "standard_4k", t32.astype(np.float16), r32.astype(np.float16),
            "HWC", "HWC", t32.astype(np.float16), r32.astype(np.float16), "HWC")
        # torch C x H x W (planar), and a mix: uint8 HWC test vs float32 CHW ref.
        tc = torch.from_numpy(np.ascontiguousarray(t32.transpose(2, 0, 1)))
        rc = torch.from_numpy(np.ascontiguousarray(r32.transpose(2, 0, 1)))
        add(f"torch-CHW-v{v}", v, "standard_4k", tc, rc, "CHW", "CHW", t32, r32, "HWC")
        add(f"mixed-uint8HWC-float32CHW-v{v}", v, "standard_4k", noisy, rc, "HWC", "CHW",
            noisy, r32, "HWC")
        # A flipped view (negative row stride): the official gets the flipped pixels.
        add(f"flipped-view-v{v}", v, "standard_4k", desaturated[::-1], parrot[::-1], "HWC",
            "HWC", np.ascontiguousarray(desaturated[::-1]), np.ascontiguousarray(parrot[::-1]),
            "HWC")
        # HDR: PQ-encoded floats, and linear cd/m^2 floats.
        add(f"float32-PQ-v{v}", v, "standard_hdr_pq", t32 * 0.75, r32 * 0.75, "HWC", "HWC",
            t32 * 0.75, r32 * 0.75, "HWC")
        lt = (srgb_to_linear(t32) * 800 + 0.01).astype(np.float32)
        lr = (srgb_to_linear(r32) * 800 + 0.01).astype(np.float32)
        add(f"float32-linear-v{v}", v, "standard_hdr_linear", lt, lr, "HWC", "HWC", lt, lr, "HWC")

        # A short video (12 frames, 30 fps): each frame's noise differs.
        frames = 12
        crop = parrot[:160, :192]
        video_ref = np.stack([crop] * frames)
        video_test = np.clip(video_ref.astype(np.float32) +
                             rng.normal(0, 6, video_ref.shape), 0, 255)
        video_test = np.rint(video_test).astype(np.uint8)
        add(f"video-uint8-FHWC-v{v}", v, "standard_4k", video_test, video_ref, "FHWC", "FHWC",
            video_test, video_ref, "FHWC", fps=30)
        # Flipped views (negative row strides) of a video, on the GPU if there
        # is one: the library copies them before uploading (Halide can't
        # upload a negative stride).
        add(f"video-flipped-view-v{v}", v, "standard_4k", video_test[:, ::-1], video_ref[:, ::-1],
            "FHWC", "FHWC", np.ascontiguousarray(video_test[:, ::-1]),
            np.ascontiguousarray(video_ref[:, ::-1]), "FHWC", fps=30)
        vt32 = video_test.astype(np.float32) / 255
        vr32 = video_ref.astype(np.float32) / 255
        tensor_t = torch.from_numpy(np.ascontiguousarray(vt32.transpose(0, 3, 1, 2)))
        tensor_r = torch.from_numpy(np.ascontiguousarray(vr32.transpose(0, 3, 1, 2)))
        if torch.cuda.is_available():
            tensor_t = tensor_t.cuda()  # a GPU tensor: copied to the CPU by the bindings
            tensor_r = tensor_r.cuda()
        add(f"video-torch-FCHW-v{v}", v, "standard_4k", tensor_t, tensor_r, "FCHW", "FCHW",
            vt32, vr32, "FHWC", fps=30)

        # Different sizes, scaled to the display's (1920x1080).
        def resized(array, mode):
            x = torch.from_numpy(array.astype(np.float32) / 255).permute(0, 3, 1, 2)
            x = torch.nn.functional.interpolate(x, size=(1080, 1920), mode=mode).clip(0, 1)
            return x.permute(0, 2, 3, 1).contiguous().numpy()

        small = np.asarray(Image.fromarray(noisy).resize((320, 180), Image.BICUBIC))
        for mode in ("nearest", "bilinear", "bicubic", "area"):
            add(f"sizes-{mode}-v{v}", v, "standard_fhd", small, parrot, "HWC", "HWC",
                resized(small[None], mode)[0], resized(parrot[None], mode)[0], "HWC",
                full_screen_resize=mode)
        small_video = np.stack([small, small[:, ::-1]] * 6)
        ref_video = np.stack([parrot, parrot[:, ::-1]] * 6)
        add(f"sizes-video-bilinear-v{v}", v, "standard_fhd", small_video, ref_video, "FHWC",
            "FHWC", resized(small_video, "bilinear"), resized(ref_video, "bilinear"), "FHWC",
            fps=30, full_screen_resize="bilinear")

        # Displays from the test display file.
        for name in test_displays:
            if name == "luminance":
                continue
            if name.startswith("linear"):  # linear values, in cd/m^2
                lt = (srgb_to_linear(t32) * 100 + 0.01).astype(np.float32)
                lr = (srgb_to_linear(r32) * 100 + 0.01).astype(np.float32)
                add(f"display-{name}-v{v}", v, name, lt, lr, "HWC", "HWC", lt, lr, "HWC",
                    config=str(display_folder))
            else:
                add(f"display-{name}-v{v}", v, name, noisy, parrot, "HWC", "HWC", noisy, parrot,
                    "HWC", config=str(display_folder))

    # Save the official's arrays.
    for i, case in enumerate(cases):
        for side in ("test", "ref"):
            path = work_dir / f"case{i}_{side}.npy"
            np.save(path, case[f"official_{side}"])
            case[f"official_{side}_path"] = str(path)
            # Only the linear cases' arrays are used again (the OpenEXR
            # files); the others are freed, as the resized 1080p videos
            # take ~300 MB each.
            if not case["name"].startswith("float32-linear"):
                case[f"official_{side}"] = None
    return cases


def format_for(cvh, array, dims):
    """The bindings' Format for an array (numpy or torch) laid out as dims."""
    shape = dict(zip(dims, array.shape))
    dtype = str(array.dtype).replace("torch.", "")
    sample_type, bits = {"uint8": (cvh.UINT, 8), "uint16": (cvh.UINT, 16),
                         "float16": (cvh.FLOAT, 16), "float32": (cvh.FLOAT, 32)}[dtype]
    return cvh.Format(dims, shape["W"], shape["H"], sample_type, bits)


# ---- The checks --------------------------------------------------------------------------

def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--official-worker":
        official_worker(sys.argv[2], sys.argv[3])
        return 0
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("library", type=Path, help="the cvvdp library (e.g. build-win/Release/cvvdp.dll)")
    parser.add_argument("--exe", type=Path, default=None,
                        help="cvvdp-halide, for the OpenEXR cases (default: next to the library)")
    parser.add_argument("--work-dir", type=Path, default=REPO / "test_data" / "python_cases")
    parser.add_argument("--tolerance", type=float, default=1e-3,
                        help="largest allowed JOD difference from the official (default 0.001)")
    args = parser.parse_args()

    os.environ["CVVDP_LIBRARY"] = str(args.library.resolve())
    sys.path.insert(0, str(REPO / "python"))
    import numpy as np
    import torch
    from PIL import Image
    import cvvdp_halide as cvh

    args.work_dir.mkdir(parents=True, exist_ok=True)
    exe = args.exe or args.library.resolve().parent / "cvvdp-halide.exe"
    if not exe.exists():
        exe = args.library.resolve().parent / "cvvdp-halide"
    failures = 0

    def report(name, ours, official, extra=""):
        nonlocal failures
        diff = ours - official
        ok = abs(diff) <= args.tolerance
        failures += not ok
        print(f"{name:<36} {ours:>9.4f} {official:>9.4f} {diff:>+10.5f}  {'ok' if ok else 'FAIL'}"
              f"{extra}")

    cases = make_cases(args.work_dir)
    official = {}
    for version in ("0.5.8", "0.6.0"):
        official.update(run_official(version, [
            dict(name=c["name"], display=c["display"], fps=c["fps"], test=c["official_test_path"],
                 ref=c["official_ref_path"], dims=c["official_dims"], config=c["config"])
            for c in cases if c["version"] == version], args.work_dir))

    print(f"Library: {args.library}; devices: {' '.join(cvh.devices())}")
    print(f"{'case':<36} {'bindings':>9} {'official':>9} {'diff':>10}")
    for case in cases:
        tf = format_for(cvh, case["test"], case["test_dims"])
        rf = format_for(cvh, case["ref"], case["ref_dims"])
        config_paths = [case["config"]] if case["config"] else None
        jod, stats = cvh.predict(case["test"], case["ref"], tf, rf, fps=case["fps"],
                                display=case["display"], config_paths=config_paths,
                                version=RELEASE[case["version"]],
                                full_screen_resize=case["full_screen_resize"])
        extra = ""
        # stats has the size compared at: the display's, if resized.
        size = (1920, 1080) if case["full_screen_resize"] else (tf.width, tf.height)
        if (stats["width"], stats["height"]) != size:
            failures += 1
            extra = f"  stats: size {stats['width']}x{stats['height']}, not {size[0]}x{size[1]}"
        if case["fps"] > 0:
            # The same video pushed frame by frame must give the same JOD.
            frame_tf = cvh.Format(tf.dims.replace("F", ""), tf.width, tf.height, tf.sample_type,
                                 tf.bit_depth)
            frame_rf = cvh.Format(rf.dims.replace("F", ""), rf.width, rf.height, rf.sample_type,
                                 rf.bit_depth)
            with cvh.Session(frame_tf, frame_rf, fps=case["fps"], display=case["display"],
                            config_paths=config_paths, version=RELEASE[case["version"]],
                            full_screen_resize=case["full_screen_resize"]) as session:
                for f in range(case["test"].shape[0]):
                    session.push(case["test"][f], case["ref"][f])
                streamed, _ = session.finish()
                device = session.device
            same = abs(streamed - jod) < 1e-9
            failures += not same
            extra += f"  (pushed one by one on {device}: {streamed:.6f}{'' if same else ' DIFFERS'})"
        if len(stats["Q_per_ch"][0]) != stats["N_frames"] or len(stats["frame_q"]) != stats["N_frames"]:
            failures += 1
            extra += "  stats: wrong frame count"
        report(case["name"], jod, official[case["name"]], extra)

    # OpenEXR files: the program reads them (half and float), the official
    # reads them with pyexr, as its own image loader does.
    import pyexr
    exr_cases = []
    linear_cases = [c for c in cases if c["name"].startswith("float32-linear")]
    for case in linear_cases:
        for precision_name, precision in (("half", pyexr.HALF), ("float", pyexr.FLOAT)):
            name = f"exr-{precision_name}-{case['name']}"
            paths = []
            for side in ("test", "ref"):
                path = args.work_dir / f"{name}_{side}.exr"
                pyexr.write(str(path), case[f"official_{side}"], precision=precision)
                paths.append(path)
            exr_cases.append((name, case, paths))
    exr_official = {}
    for version in ("0.5.8", "0.6.0"):
        official_cases = []
        for name, case, paths in exr_cases:
            if case["version"] != version:
                continue
            arrays = []
            for path in paths:
                exr = pyexr.open(str(path))
                array = pyexr.read(str(path), precision=exr.precisions[0])
                npy = path.with_suffix(".npy")
                np.save(npy, array)
                arrays.append(str(npy))
            official_cases.append(dict(name=name, display=case["display"], fps=0, test=arrays[0],
                                       ref=arrays[1], dims="HWC"))
        exr_official.update(run_official(version, official_cases, args.work_dir))
    for name, case, paths in exr_cases:
        result = subprocess.run([str(exe), "--test", str(paths[0]), "--ref", str(paths[1]),
                                 "--display", case["display"], "--metric",
                                 RELEASE[case["version"]]], capture_output=True, text=True)
        if result.returncode != 0:
            failures += 1
            print(f"{name:<36} FAIL: {result.stderr.strip()}")
            continue
        jod = float(next(line.split()[1] for line in result.stdout.splitlines()
                         if line.startswith("JOD:")))
        report(name + " (program)", jod, exr_official[name])

    # Images of different sizes through the program. Without a resize both
    # the program and the bindings refuse them.
    for sizes_case in [c for c in cases if c["full_screen_resize"] and c["fps"] == 0]:
        paths = []
        for side in ("test", "ref"):
            path = args.work_dir / f"sizes_{side}.png"
            Image.fromarray(sizes_case[side]).save(path)
            paths.append(str(path))
        command = [str(exe), "--test", paths[0], "--ref", paths[1], "--display",
                   sizes_case["display"], "--metric", RELEASE[sizes_case["version"]]]
        result = subprocess.run([*command, "--full-screen-resize", sizes_case["full_screen_resize"]],
                                capture_output=True, text=True)
        if result.returncode != 0:
            failures += 1
            print(f"{sizes_case['name']:<36} FAIL: {result.stderr.strip()}")
            continue
        jod = float(next(line.split()[1] for line in result.stdout.splitlines()
                         if line.startswith("JOD:")))
        report(sizes_case["name"] + " (program)", jod, official[sizes_case["name"]])
    result = subprocess.run(command, capture_output=True, text=True)
    ok = result.returncode != 0 and "--full-screen-resize" in result.stderr
    failures += not ok
    print(f"program, different sizes without a resize: refused  {'ok' if ok else 'FAIL'}")
    try:
        cvh.predict(sizes_case["test"], sizes_case["ref"], format_for(cvh, sizes_case["test"], "HWC"),
                   format_for(cvh, sizes_case["ref"], "HWC"))
        failures += 1
        print("bindings, different sizes without a resize: no error  FAIL")
    except cvh.CvvdpError as e:
        ok = e.status == "ERROR_ARGUMENT"
        failures += not ok
        print(f"bindings, different sizes without a resize: CvvdpError  {'ok' if ok else 'FAIL'}")

    # Files through the program: CLISession and predict_files(), on the first
    # case's images (as PNGs) for both versions, against the official.
    first = {c["version"]: c for c in cases if c["name"].startswith("uint8-HWC")}
    pngs = []
    for side in ("test", "ref"):
        path = args.work_dir / f"cli_{side}.png"
        Image.fromarray(first["0.5.8"][side]).save(path)
        pngs.append(str(path))
    with cvh.CLISession(str(exe)) as session:
        for version in ("0.5.8", "0.6.0"):
            report(f"CLISession {version}", session.predict(*pngs, metric=version),
                   official[first[version]["name"]])
        try:
            session.predict(pngs[0], str(args.work_dir / "no_such_file.png"))
            failures += 1
            print("CLISession, missing file: no error  FAIL")
        except cvh.CvvdpError as e:
            print(f"CLISession, missing file: CvvdpError ({e})  ok")
        # The session goes on after an error.
        report("CLISession after an error", session.predict(*pngs, metric="0.6.0"),
               official[first["0.6.0"]["name"]])
    # predict_files: the program from the PATH, started once for both calls.
    os.environ["PATH"] = str(exe.parent) + os.pathsep + os.environ["PATH"]
    from cvvdp_halide import cli_metric
    report("predict_files 0.5.8", cvh.predict_files(*pngs), official[first["0.5.8"]["name"]])
    pid = cli_metric._shared._process.pid
    report("predict_files 0.6.0", cvh.predict_files(*pngs, metric="0.6.0"),
           official[first["0.6.0"]["name"]])
    same = cli_metric._shared._process.pid == pid
    failures += not same
    print(f"predict_files reuses one program: {'ok' if same else 'FAIL'}")

    # A display from a --config-paths folder: standard_4k at 1000 cd/m^2,
    # named my_display, must score as DisplayModel("standard_4k") with
    # max_luminance 1000.
    folder = args.work_dir / "config"
    folder.mkdir(exist_ok=True)
    models = json.loads((REPO / "data" / "display_models.json").read_text())
    mine = dict(models["standard_4k"])
    mine["max_luminance"] = 1000
    (folder / "display_models.json").write_text(json.dumps({"my_display": mine}))
    case = cases[0]
    fmt = format_for(cvh, case["test"], "HWC")
    from_file, _ = cvh.predict(case["test"], case["ref"], fmt, fmt, display=cvh.DisplayModel(
        "my_display", config_paths=[folder]))
    changed = cvh.DisplayModel("standard_4k")
    changed.max_luminance = 1000
    from_struct, _ = cvh.predict(case["test"], case["ref"], fmt, fmt, display=changed)
    default, _ = cvh.predict(case["test"], case["ref"], fmt, fmt)
    ok = abs(from_file - from_struct) < 1e-9 and abs(from_file - default) > 1e-3
    failures += not ok
    print(f"config_paths display: {from_file:.6f}, changed struct {from_struct:.6f}, "
          f"standard_4k {default:.6f}  {'ok' if ok else 'FAIL'}")
    ok = "my_display" in cvh.displays([folder]) and "my_display" not in cvh.displays()
    failures += not ok
    print(f"displays() with and without config_paths  {'ok' if ok else 'FAIL'}")

    # Displays from Python: colorspace and rgb2xyz set the primaries.
    folder = [args.work_dir / "displays"]
    p3 = cvh.DisplayModel("p3", config_paths=folder)
    by_matrix = cvh.DisplayModel("standard_4k")
    by_matrix.rgb2xyz = p3.rgb2xyz
    by_name, _ = cvh.predict(case["test"], case["ref"], fmt, fmt, display=p3)
    by_struct, _ = cvh.predict(case["test"], case["ref"], fmt, fmt, display=by_matrix)
    hdr = cvh.DisplayModel("standard_hdr_pq")
    to_bt709 = cvh.DisplayModel("standard_hdr_pq")
    to_bt709.colorspace = cvh.BT709
    ok = (abs(by_name - by_struct) < 1e-9 and p3.colorspace is None and
          cvh.DisplayModel("standard_4k").colorspace == cvh.BT709 and hdr.colorspace == cvh.BT2020 and
          to_bt709.rgb2xyz == cvh.DisplayModel("standard_4k").rgb2xyz and
          cvh.DisplayModel("srgb_exposure_2", config_paths=folder).exposure == 2.0)
    failures += not ok
    print(f"DisplayModel rgb2xyz / colorspace / exposure: P3 by name {by_name:.6f}, by rgb2xyz "
          f"{by_struct:.6f}  {'ok' if ok else 'FAIL'}")
    # A display whose colour space has no RGB primaries ('luminance') is refused.
    try:
        cvh.DisplayModel("luminance", config_paths=folder)
        failures += 1
        print("'luminance' display: no error  FAIL")
    except cvh.CvvdpError as e:
        ok = "RGB2X" in str(e) and e.status == "ERROR_ARGUMENT"
        failures += not ok
        print(f"'luminance' display: CvvdpError  {'ok' if ok else 'FAIL'}")

    # Errors come back as CvvdpError with the library's message.
    try:
        cvh.DisplayModel("no_such_display")
        failures += 1
        print("unknown display: no error  FAIL")
    except cvh.CvvdpError as e:
        ok = "no_such_display" in str(e) and e.status == "ERROR_ARGUMENT"
        failures += not ok
        print(f"unknown display: CvvdpError {e.status}  {'ok' if ok else 'FAIL'}")
    try:
        cvh.predict(case["test"], case["ref"], cvh.Format("HWC", fmt.width, fmt.height, cvh.UINT, 16),
                   fmt)
        failures += 1
        print("wrong sample type: no error  FAIL")
    except TypeError as e:
        print(f"wrong sample type: TypeError ({e})  ok")

    # A grey image repeated without copying (channel stride 0) is refused.
    grey = case["test"][..., :1]
    for name, repeated in (("numpy broadcast", np.broadcast_to(grey, case["test"].shape)),
                           ("torch expand", torch.from_numpy(grey.copy()).expand(-1, -1, 3))):
        try:
            cvh.predict(repeated, case["ref"], fmt, fmt)
            failures += 1
            print(f"{name}: no error  FAIL")
        except ValueError as e:
            ok = "repeats the same memory" in str(e)
            failures += not ok
            print(f"{name}: ValueError  {'ok' if ok else 'FAIL'}")

    print(f"\n{'all passed' if failures == 0 else f'{failures} FAILED'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
