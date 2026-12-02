"""Benchmark offline solvers on cached QCIF Y4M clips from the Xiph collection."""
import argparse
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SPLITS = {"dev": ["foreman", "coastguard", "carphone"],
          "holdout": ["akiyo", "hall_monitor", "container"]}
WINDOWS = [(12, 1), (84, 3)]
COUNT = 48


def read_clip(path, last):
    with path.open("rb") as stream:
        header = stream.readline().split()
        assert header[0] == b"YUV4MPEG2" and b"W176" in header and b"H144" in header
        width, height = 176, 144
        frames = []
        for _ in range(last + 1):
            assert stream.readline().startswith(b"FRAME")
            size = width * height
            planes = [stream.read(size), stream.read(size // 4), stream.read(size // 4)]
            y = np.frombuffer(planes[0], np.uint8).reshape(height, width).astype(float)
            cb, cr = [np.frombuffer(p, np.uint8).reshape(height//2, width//2)
                      .repeat(2, axis=0).repeat(2, axis=1).astype(float) - 128 for p in planes[1:]]
            y = (y - 16) * (255 / 219)
            rgb = np.stack([y + 1.596 * cr, y - .392 * cb - .813 * cr, y + 2.017 * cb], axis=2)
            frames.append(Image.fromarray(rgb.clip(0, 255).astype(np.uint8)))
    return frames


def make_demo(path, frames, shuffled, result):
    slides = []
    for step in range(len(frames)):
        panel = Image.new("RGB", (552, 194), "#17202a")
        draw = ImageDraw.Draw(panel)
        for col, (title, index) in enumerate(zip(
                ["Shuffled input", "Solver output", "Original footage"],
                [shuffled[step], result[step], step])):
            x = 6 + col * 184
            draw.text((x, 5), title, fill="white")
            panel.paste(frames[index], (x, 25))
            draw.text((x, 173), f"Source frame {index + 1:02d}", fill="white")
        slides.append(panel)
    slides[0].save(path, save_all=True, append_images=slides[1:], duration=110, loop=0)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("solver", type=Path)
    cli.add_argument("split", choices=SPLITS)
    cli.add_argument("--demo", type=Path, help="GIF of the Coastguard stride-3 development window")
    args = cli.parse_args()
    for clip in SPLITS[args.split]:
        footage = read_clip(args.cache / (clip + ".y4m"), max(s+(COUNT-1)*d for s,d in WINDOWS))
        for start, stride in WINDOWS:
            frames = footage[start:start + COUNT * stride:stride]
            names = random.Random(20261124).sample(range(10**8), COUNT)
            truth = []
            with tempfile.TemporaryDirectory() as tmp:
                for frame, number in zip(frames, names):
                    name = f"{number:08d}.png"
                    frame.save(Path(tmp) / name)
                    truth.append(name)
                before = time.perf_counter()
                output = subprocess.check_output([sys.executable, str(args.solver), tmp], text=True).splitlines()
                elapsed = time.perf_counter() - before
            assert sorted(output) == sorted(truth)
            order = [truth.index(name) for name in output]
            jumps = np.diff(order)
            print(clip, stride, sum(abs(jumps) == 1), sum(jumps == 1), f"{elapsed:.3f}", flush=True)
            if args.demo and clip == "coastguard" and stride == 3:
                make_demo(args.demo, frames, sorted(range(COUNT), key=names.__getitem__), order)


if __name__ == "__main__":
    main()

