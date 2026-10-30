"""Make the small odd-sized test clips in videos/ from the ferris pair.

Each clip is a centre crop of the first frames of ferris-ref.mp4 and
ferris-nearest-bicubic.mp4, saved losslessly (FFV1, 8-bit 4:4:4, in .mkv)
at the source's 25 fps. 4:4:4 because 4:2:0 needs even sizes, and the point
of these clips is sizes that aren't: the pyramid levels (each ceil(n/2) of
the last) then mix odd and even widths and heights.

    ferris-{ref,nearest-bicubic}-333x197.mkv
        levels 333x197, 167x99, 84x50, 42x25, 21x13, 11x7, 6x4: 7 bands, limited
        by the resolution (standard_4k alone would allow 9).
    ferris-{ref,nearest-bicubic}-37x21.mkv
        levels 37x21, 19x11, 10x6, 5x3: 4 bands.

Usage (rewrites the clips):
    python tests/make_test_videos.py
"""

from pathlib import Path

import av

REPO = Path(__file__).resolve().parent.parent
VIDEOS = REPO / "videos"
SOURCES = ["ferris-ref", "ferris-nearest-bicubic"]
SIZES = [(333, 197), (37, 21)]
FRAMES = 12  # longer than the 9-frame temporal filter at 25 fps


def make_clip(source, width, height):
    path = VIDEOS / f"{source}-{width}x{height}.mkv"
    with av.open(str(VIDEOS / f"{source}.mp4")) as container, av.open(str(path), "w") as out:
        in_stream = container.streams.video[0]
        stream = out.add_stream("ffv1", rate=in_stream.base_rate)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv444p"
        for index, frame in enumerate(container.decode(video=0)):
            if index == FRAMES:
                break
            # The Y, U, V planes at full size, (3, H, W); then the centre crop.
            planes = frame.to_ndarray(format="yuv444p")
            top = (frame.height - height) // 2
            left = (frame.width - width) // 2
            cropped = planes[:, top:top + height, left:left + width].copy()
            for packet in stream.encode(av.VideoFrame.from_ndarray(cropped, format="yuv444p")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    print(f"wrote {path.relative_to(REPO)}")


def main():
    for width, height in SIZES:
        for source in SOURCES:
            make_clip(source, width, height)


if __name__ == "__main__":
    main()
